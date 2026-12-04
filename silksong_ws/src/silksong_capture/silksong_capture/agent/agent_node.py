import csv
import json
import math
from pathlib import Path

import numpy as np
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from .evolution import GeneticAlgorithm
from .episode_protocol import decode_event, encode_ack
from .network import ACTION_BUTTONS, MLPPolicy
from .observations import (
    BINARY_INPUT_HEIGHT,
    BINARY_INPUT_WIDTH,
    FLOWER_FEATURES,
    HORNET_FEATURES,
    MAX_FLOWERS,
    encode_binary_image,
    encode_detections,
)
from .training_state import (
    archive_file,
    load_training_state,
    save_training_state,
)


class EvolutionaryAgent(Node):
    """
    Consume detecciones de visión y emite acciones para un episodio puntuado manualmente.
    """
    def __init__(self):
        """
        Pone la política, el algoritmo genético, y el topic de ROS.
        """
        super().__init__("evolutionary_agent")

        self.declare_parameter("image_width", 320)
        self.declare_parameter("image_height", 180)
        self.declare_parameter("binary_input_width", BINARY_INPUT_WIDTH)
        self.declare_parameter("binary_input_height", BINARY_INPUT_HEIGHT)
        self.declare_parameter("max_flowers", MAX_FLOWERS)
        self.declare_parameter("hidden_size", 16)
        self.declare_parameter("population_size", 10)
        self.declare_parameter("elite_count", 2)
        self.declare_parameter("tournament_size", 3)
        self.declare_parameter("mutation_probability", 0.1)
        self.declare_parameter("mutation_sigma", 0.15)
        self.declare_parameter("random_seed", 1)
        self.declare_parameter("scores_path", "evolution_scores.csv")
        self.declare_parameter("best_policy_path", "best_policy.json")
        self.declare_parameter("checkpoint_path", "training_state.json")
        self.declare_parameter("start_new_population", False)

        self.image_width = int(self.get_parameter("image_width").value)
        self.image_height = int(self.get_parameter("image_height").value)
        self.binary_input_width = int(self.get_parameter("binary_input_width").value)
        self.binary_input_height = int(self.get_parameter("binary_input_height").value)
        self.max_flowers = int(self.get_parameter("max_flowers").value)
        if self.binary_input_width <= 0 or self.binary_input_height <= 0:
            raise ValueError("binary_input_width y binary_input_height deben ser mayores que 0")
        if self.max_flowers <= 0:
            raise ValueError("max_flowers debe ser mayor que 0")
        detection_size = HORNET_FEATURES + FLOWER_FEATURES * self.max_flowers
        self.policy = MLPPolicy(
            input_size=detection_size + self.binary_input_width * self.binary_input_height,
            hidden_size=int(self.get_parameter("hidden_size").value),
        )
        random_seed = int(self.get_parameter("random_seed").value)
        population_size = int(self.get_parameter("population_size").value)
        if population_size < 2:
            raise ValueError("population_size debe ser al menos 2")
        initialization_random = np.random.default_rng(random_seed)
        initial_population = np.stack([
            self.policy.initialize_genome(initialization_random)
            for _ in range(population_size)
        ])
        self.evolution = GeneticAlgorithm(
            gene_count=self.policy.parameter_count,
            population_size=population_size,
            elite_count=int(self.get_parameter("elite_count").value),
            tournament_size=int(self.get_parameter("tournament_size").value),
            mutation_probability=float(self.get_parameter("mutation_probability").value),
            mutation_sigma=float(self.get_parameter("mutation_sigma").value),
            seed=random_seed,
            initial_population=initial_population,
        )
        self.scores_path = Path(str(self.get_parameter("scores_path").value))
        self.best_policy_path = Path(str(self.get_parameter("best_policy_path").value))
        self.checkpoint_path = Path(str(self.get_parameter("checkpoint_path").value))
        self.start_new_population = bool(
            self.get_parameter("start_new_population").value
        )
        self.last_result = None
        self.current_episode_key = None
        self.pending_result = None
        self._restore_or_initialize_training()
        self.episode_active = False
        self.invalid_message_reported = False
        self.binary_image_observation = None
        self.binary_image_missing_reported = False
        self.bridge = CvBridge()

        self.action_publisher = self.create_publisher(String, "/agent/action", 10)
        self.episode_ack_publisher = self.create_publisher(
            String,
            "/agent/episode_ack",
            10,
        )
        self.binary_image_subscription = self.create_subscription(
            Image,
            "/vision/binary",
            self.on_binary_image,
            1,
        )
        self.detections_subscription = self.create_subscription(
            String,
            "/vision/detections",
            self.on_detections,
            1,
        )
        self.episode_event_subscription = self.create_subscription(
            String,
            "/agent/episode_event",
            self.on_episode_event,
            10,
        )
        self.get_logger().info(
            "Listo: /vision/binary + /vision/detections -> MLP -> /agent/action. "
            f"Entrenamiento en generación {self.evolution.generation}, "
            f"individuo {self.evolution.individual_index + 1}; checkpoint: "
            f"{self.checkpoint_path}."
        )

    def _policy_metadata(self):
        return {
            "architecture": "mlp_tanh_v1",
            "input_size": self.policy.input_size,
            "hidden_size": self.policy.hidden_size,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "max_flowers": self.max_flowers,
            "binary_input_width": self.binary_input_width,
            "binary_input_height": self.binary_input_height,
            "actions": list(self.policy.action_names),
        }

    def _checkpoint_payload(self):
        return {
            "policy": self._policy_metadata(),
            "evolution": self.evolution.state_dict(),
            "last_result": self.last_result,
        }

    def _save_training_checkpoint(self):
        save_training_state(
            self.checkpoint_path,
            self._checkpoint_payload(),
        )

    def _restore_or_initialize_training(self):
        if self.start_new_population:
            archived = archive_file(self.checkpoint_path)
            if archived is not None:
                self.get_logger().warning(
                    f"Checkpoint anterior conservado en {archived}; "
                    "se inicia una población nueva."
                )
            archived_policy = archive_file(self.best_policy_path)
            if archived_policy is not None:
                self.get_logger().warning(
                    f"Política anterior conservada en {archived_policy}."
                )
            checkpoint = None
        else:
            checkpoint = load_training_state(self.checkpoint_path)

        if checkpoint is not None:
            if checkpoint.get("policy") != self._policy_metadata():
                raise ValueError(
                    "El checkpoint usa una arquitectura distinta. "
                    "Ajusta sus parámetros o solicita una población nueva; "
                    "el checkpoint existente se conserva."
                )
            self.evolution.load_state_dict(checkpoint.get("evolution"))
            last_result = checkpoint.get("last_result")
            if last_result is not None:
                if (
                    not isinstance(last_result, dict)
                    or not isinstance(last_result.get("run_id"), str)
                    or not last_result.get("run_id")
                    or not self._is_positive_int(last_result.get("episode_id"))
                    or not self._is_nonnegative_int(
                        last_result.get("scored_generation")
                    )
                    or not self._is_nonnegative_int(
                        last_result.get("scored_individual")
                    )
                    or isinstance(last_result.get("fitness"), bool)
                    or not isinstance(last_result.get("fitness"), (int, float))
                    or not math.isfinite(last_result.get("fitness"))
                    or not isinstance(last_result.get("outcome"), str)
                    or not last_result.get("outcome")
                ):
                    raise ValueError("El último resultado del checkpoint no es válido")
            self.last_result = last_result
            self.get_logger().info(
                f"Checkpoint reanudado: generación {self.evolution.generation}, "
                f"individuo {self.evolution.individual_index + 1}."
            )
        else:
            if self.best_policy_path.exists():
                archived_policy = archive_file(self.best_policy_path)
                self.get_logger().warning(
                    "No existe training_state.json; no se puede reconstruir la "
                    "población anterior desde best_policy.json. La política "
                    f"previa se conserva en {archived_policy}; se inicia una "
                    "población nueva."
                )
            self._save_training_checkpoint()

    @staticmethod
    def _is_nonnegative_int(value):
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    @staticmethod
    def _is_positive_int(value):
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    def _publish_episode_ack(self, ack_type, run_id, episode_id, **values):
        message = String()
        message.data = encode_ack(ack_type, run_id, episode_id, **values)
        self.episode_ack_publisher.publish(message)

    def _reject_episode_event(self, event, reason):
        self.get_logger().error(
            f"Evento de episodio {event['run_id']}/{event['episode_id']} "
            f"rechazado: {reason}"
        )
        self._publish_episode_ack(
            "rejected",
            event["run_id"],
            event["episode_id"],
            reason=reason,
        )

    def on_episode_event(self, message):
        try:
            event = decode_event(message.data)
        except ValueError as error:
            self.get_logger().error(f"Evento de episodio ignorado: {error}")
            return

        if event["type"] == "start":
            self._start_episode(event)
        else:
            self._accept_episode_result(event)

    def _start_episode(self, event):
        episode_key = (event["run_id"], event["episode_id"])
        if self.current_episode_key == episode_key and self.episode_active:
            self._ack_started(event)
            return
        if self.episode_active or self.pending_result is not None:
            self._reject_episode_event(event, "hay otro episodio activo o pendiente")
            return
        if self.last_result is not None and (
            self.last_result["run_id"] == event["run_id"]
            and event["episode_id"] <= self.last_result["episode_id"]
        ):
            self._reject_episode_event(event, "el episodio ya fue completado")
            return

        self.current_episode_key = episode_key
        self.episode_active = True
        self.get_logger().info(
            f"Generación {self.evolution.generation}, "
            f"individuo {self.evolution.individual_index + 1}/"
            f"{self.evolution.population_size}; episodio "
            f"{event['episode_id']}."
        )
        self._ack_started(event)

    def _ack_started(self, event):
        self._publish_episode_ack(
            "started",
            event["run_id"],
            event["episode_id"],
            generation=self.evolution.generation,
            individual=self.evolution.individual_index,
        )

    def on_binary_image(self, message):
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="mono8")
            self.binary_image_observation = encode_binary_image(
                image,
                width=self.binary_input_width,
                height=self.binary_input_height,
            )
        except (CvBridgeError, ValueError) as error:
            self.get_logger().error(f"Imagen binaria ignorada: {error}")

    def on_detections(self, message):
        """
        Convierte cada mesje detectado en una acción discreta"""
        if not self.episode_active:
            return

        if self.binary_image_observation is None:
            if not self.binary_image_missing_reported:
                self.get_logger().warning(
                    "Esperando la primera imagen de /vision/binary; accion ignorada."
                )
                self.binary_image_missing_reported = True
            return

        try:
            detection_observation = encode_detections(
                message.data,
                image_width=self.image_width,
                image_height=self.image_height,
                max_flowers=self.max_flowers,
            )
        except ValueError as error:
            if not self.invalid_message_reported:
                self.get_logger().error(f"Deteccion ignorada: {error}")
                self.invalid_message_reported = True
            return

        self.invalid_message_reported = False
        self.binary_image_missing_reported = False
        observation = np.concatenate(
            (detection_observation, self.binary_image_observation)
        )
        action = self.policy.choose_action(self.evolution.current_genome, observation,)

        output = String()
        output.data = json.dumps(
            {
                "action": action,
                "buttons": ACTION_BUTTONS[action],
                "generation": self.evolution.generation,
                "individual": self.evolution.individual_index,
                "run_id": self.current_episode_key[0],
                "episode_id": self.current_episode_key[1],
                "frame_seq": self._frame_sequence(message.data),
            },
            separators=(",", ":"),
        )
        self.action_publisher.publish(output)

    @staticmethod
    def _frame_sequence(payload):
        try:
            sequence = json.loads(payload).get("frame_seq")
        except (json.JSONDecodeError, TypeError, AttributeError):
            return None
        return sequence if isinstance(sequence, int) else None

    def _accept_episode_result(self, event):
        episode_key = (event["run_id"], event["episode_id"])
        if self.last_result is not None and (
            self.last_result["run_id"],
            self.last_result["episode_id"],
        ) == episode_key:
            if (
                self.last_result["fitness"] != float(event["fitness"])
                or self.last_result["outcome"] != event["outcome"]
            ):
                self._reject_episode_event(
                    event,
                    "el resultado duplicado no coincide con el ya guardado",
                )
                return
            self._ack_result(event, self.last_result)
            return

        is_retry = (
            self.pending_result is not None
            and (self.pending_result["run_id"], self.pending_result["episode_id"])
            == episode_key
        )
        if is_retry and (
            self.pending_result["fitness"] != event["fitness"]
            or self.pending_result["outcome"] != event["outcome"]
        ):
            self._reject_episode_event(
                event,
                "el resultado reintentado no coincide con el pendiente",
            )
            return
        if not is_retry and (
            not self.episode_active or self.current_episode_key != episode_key
        ):
            self._reject_episode_event(
                event,
                "resultado sin episodio activo o con identificador distinto",
            )
            return

        if not is_retry:
            self.pending_result = event
            self.episode_active = False

        score = float(event["fitness"])
        generation = self.evolution.generation
        individual = self.evolution.individual_index
        previous_state = self.evolution.state_dict()
        previous_result = self.last_result
        try:
            generation_completed = self.evolution.submit_fitness(score)
        except (RuntimeError, ValueError) as error:
            self._reject_episode_event(
                event,
                f"no se pudo aplicar el fitness: {error}",
            )
            self.pending_result = None
            self.episode_active = False
            return
        self.last_result = {
            "run_id": event["run_id"],
            "episode_id": event["episode_id"],
            "scored_generation": generation,
            "scored_individual": individual,
            "fitness": score,
            "outcome": event["outcome"],
        }
        try:
            self._save_training_checkpoint()
        except (OSError, ValueError) as error:
            self.evolution.load_state_dict(previous_state)
            self.last_result = previous_result
            self.get_logger().error(
                f"No se pudo guardar el checkpoint; el resultado se reintentará: "
                f"{error}"
            )
            return

        self.pending_result = None
        self._append_score(generation, individual, score)
        self._save_best_policy()
        self.get_logger().info(
            f"Fitness {score:.4f} registrado para generacion {generation}, "
            f"individuo {individual + 1}, episodio {event['episode_id']}."
        )
        if generation_completed:
            self.get_logger().info(
                f"Generacion {self.evolution.generation} preparada; "
                "esperando el siguiente episodio."
            )
        else:
            self.get_logger().info(
                "Resultado persistido; esperando el siguiente episodio."
            )
        self._ack_result(event, self.last_result)

    def _ack_result(self, event, result):
        self._publish_episode_ack(
            "result_accepted",
            event["run_id"],
            event["episode_id"],
            scored_generation=result["scored_generation"],
            scored_individual=result["scored_individual"],
            generation=self.evolution.generation,
            individual=self.evolution.individual_index,
        )

    def _append_score(self, generation, individual, score):
        """
        Un capitulo completo de puntuacion se guarda en un csv para su luego analizarlo
        """
        try:
            new_file = not self.scores_path.exists()
            with self.scores_path.open("a", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                if new_file:
                    writer.writerow(("generation", "individual", "fitness"))
                writer.writerow((generation, individual, score))
        except OSError as error:
            self.get_logger().error(f"No se pudo guardar el historial: {error}")

    def _save_best_policy(self):
        """
        permite guardar la mejor politica observada hasta ahora
        """
        if self.evolution.best_genome is None:
            return
        payload = {
            "schema_version": 2,
            "generation": self.evolution.best_generation,
            "individual": self.evolution.best_individual_index,
            "fitness": self.evolution.best_fitness,
            "input_size": self.policy.input_size,
            "hidden_size": self.policy.hidden_size,
            "max_flowers": self.max_flowers,
            "binary_input_width": self.binary_input_width,
            "binary_input_height": self.binary_input_height,
            "actions": list(self.policy.action_names),
            "weights": self.evolution.best_genome.tolist(),
        }
        try:
            self.best_policy_path.write_text(json.dumps(payload, indent=2), encoding="utf-8",)
        except OSError as error:
            self.get_logger().error(f"No se pudo guardar la mejor politica: {error}")


def main(args=None):
    rclpy.init(args=args)
    node = EvolutionaryAgent()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()