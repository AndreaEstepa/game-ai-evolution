import csv
import json
import math
import time
import uuid
from pathlib import Path

import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

from .episode_core import (
    classify_terminal_outcome,
    estimate_camera_shift_with_confidence,
    is_black_frame,
    is_scene_change,
)
from .episode_protocol import decode_ack, encode_event
from .flower_map import FlowerMap
from .reward import EpisodeReward, LandingDetector, RewardConfig


class EpisodeManager(Node):
    """Track one attempt, its reward events, and terminal room transitions."""

    def __init__(self):
        super().__init__("episode_manager")
        self.declare_parameter("timeout_seconds", 30.0)
        self.declare_parameter("black_level", 25.0)
        self.declare_parameter("black_fraction", 0.75)
        self.declare_parameter("black_frames", 3)
        self.declare_parameter("transition_frames", 5)
        self.declare_parameter("reset_warmup_frames", 5)
        self.declare_parameter("scene_change_threshold", 0.25)
        self.declare_parameter("restart_delay", 2.0)
        self.declare_parameter("metrics_path", "episode_metrics.csv")
        self.declare_parameter("flower_map_path", "flower_map.json")
        self.declare_parameter("flower_association_radius", 24.0)
        self.declare_parameter("flower_match_radius", 48.0)
        self.declare_parameter("flower_flow_inlier_radius", 6.0)
        self.declare_parameter("flower_minimum_matches", 2)
        self.declare_parameter("new_flower_reward", 5.0)
        self.declare_parameter("progress_reward", 5.0)
        self.declare_parameter("backtrack_penalty", -2.0)
        self.declare_parameter("death_penalty", -2.0)
        self.declare_parameter("wrong_exit_penalty", -100.0)
        self.declare_parameter("success_reward", 100.0)
        self.declare_parameter("max_progress_reward", 100.0)
        self.declare_parameter("max_progress_reward_cap", 100.0)
        self.declare_parameter("step_penalty", -0.01)
        self.declare_parameter("progress_epsilon", 1e-4)
        self.declare_parameter("landing_horizontal_tolerance", 8.0)
        self.declare_parameter("landing_vertical_tolerance", 6.0)
        self.declare_parameter("minimum_exit_motion", 0.0)

        self.timeout_seconds = float(self.get_parameter("timeout_seconds").value)
        self.black_level = float(self.get_parameter("black_level").value)
        self.black_fraction = float(self.get_parameter("black_fraction").value)
        self.black_frames_needed = int(self.get_parameter("black_frames").value)
        self.transition_frames_needed = int(
            self.get_parameter("transition_frames").value
        )
        self.reset_warmup_frames = max(
            1,
            int(self.get_parameter("reset_warmup_frames").value),
        )
        self.scene_change_threshold = float(
            self.get_parameter("scene_change_threshold").value
        )
        self.restart_delay = float(self.get_parameter("restart_delay").value)
        self.minimum_exit_motion = float(
            self.get_parameter("minimum_exit_motion").value
        )
        self.metrics_path = Path(str(self.get_parameter("metrics_path").value))
        self.flower_map_path = Path(str(self.get_parameter("flower_map_path").value))

        reward_config = RewardConfig(
            new_flower=float(self.get_parameter("new_flower_reward").value),
            progress_improvement=float(self.get_parameter("progress_reward").value),
            backtrack=float(self.get_parameter("backtrack_penalty").value),
            death=float(self.get_parameter("death_penalty").value),
            wrong_exit=float(self.get_parameter("wrong_exit_penalty").value),
            success=float(self.get_parameter("success_reward").value),
            max_progress_reward=float(
                self.get_parameter("max_progress_reward").value
            ),
            max_progress_reward_cap=float(
                self.get_parameter("max_progress_reward_cap").value
            ),
            step_cost=float(self.get_parameter("step_penalty").value),
            progress_epsilon=float(self.get_parameter("progress_epsilon").value),
            horizontal_tolerance=float(
                self.get_parameter("landing_horizontal_tolerance").value
            ),
            vertical_tolerance=float(
                self.get_parameter("landing_vertical_tolerance").value
            ),
        )
        self.reward = EpisodeReward(reward_config)
        self.landing_detector = LandingDetector(
            reward_config.horizontal_tolerance,
            reward_config.vertical_tolerance,
        )
        self.flower_map = FlowerMap(
            association_radius=float(
                self.get_parameter("flower_association_radius").value
            ),
            match_radius=float(self.get_parameter("flower_match_radius").value),
            inlier_radius=float(
                self.get_parameter("flower_flow_inlier_radius").value
            ),
            minimum_matches=int(
                self.get_parameter("flower_minimum_matches").value
            ),
        )
        try:
            if self.flower_map.load(self.flower_map_path):
                self.get_logger().info(
                    f"Mapa de flores cargado: {len(self.flower_map.landmarks)} landmarks."
                )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            self.get_logger().error(
                f"No se pudo cargar el mapa de flores; se inicia uno nuevo: {error}"
            )
            self.flower_map = FlowerMap(
                association_radius=float(
                    self.get_parameter("flower_association_radius").value
                ),
                match_radius=float(self.get_parameter("flower_match_radius").value),
                inlier_radius=float(
                    self.get_parameter("flower_flow_inlier_radius").value
                ),
                minimum_matches=int(
                    self.get_parameter("flower_minimum_matches").value
                ),
            )

        self.bridge = CvBridge()
        self.active = False
        self.first_episode_started = False
        self.start_time = 0.0
        self.run_id = uuid.uuid4().hex
        self.episode_id = 0
        self.generation = 0
        self.individual = 0
        self.pending_event = None
        self.pending_event_retry_enabled = True
        self.pending_result_data = None
        self.black_count = 0
        self.max_progress = 0.0
        self.max_height = 0.0
        self.exit_reached = False
        self.last_detections = None
        self.last_processed_detection_seq = None
        self.previous_world_position = None
        self.start_world_position = None
        self.fallback_camera_shift = None
        self.fallback_camera_confidence = 0.0
        self.start_scene = None
        self.last_screen = None
        self.transition_pending = False
        self.transition_frame_count = 0
        self.transition_candidate = None
        self.transition_exit_type = None
        self.waiting_for_reset_scene = False
        self.reset_visible_frame_count = 0
        self.reset_scene_candidate = None

        self.episode_event_publisher = self.create_publisher(
            String,
            "/agent/episode_event",
            10,
        )
        self.reset_publisher = self.create_publisher(
            Bool,
            "/agent/reset_episode",
            10,
        )
        self.status_publisher = self.create_publisher(
            String,
            "/episode/status",
            10,
        )

        self.screen_subscription = self.create_subscription(
            Image,
            "/vision/screen",
            self.on_screen,
            10,
        )
        self.detections_subscription = self.create_subscription(
            String,
            "/vision/detections",
            self.on_detections,
            10,
        )
        self.action_subscription = self.create_subscription(
            String,
            "/agent/action",
            self.on_action,
            10,
        )
        self.episode_ack_subscription = self.create_subscription(
            String,
            "/agent/episode_ack",
            self.on_episode_ack,
            10,
        )

        self.timer = self.create_timer(0.1, self.check_timeout)
        self.create_timer(0.5, self.start_first_episode)
        self.create_timer(0.5, self.retry_pending_event)
        self.get_logger().info(
            "Supervisor preparado: seguimiento de landmarks, aterrizajes y salidas."
        )

    def start_first_episode(self):
        if not self.first_episode_started:
            self.first_episode_started = True
            self.start_episode()

    def start_episode(self):
        if self.active or self.pending_event is not None:
            self.get_logger().error(
                "No se puede iniciar otro episodio antes de cerrar el actual."
            )
            return
        self.episode_id += 1
        self.active = False
        self.start_time = 0.0
        self.black_count = 0
        self.reward.reset()
        self.landing_detector.reset()
        self.max_progress = 0.0
        self.max_height = 0.0
        self.exit_reached = False
        self.last_detections = None
        self.previous_world_position = None
        self.start_world_position = None
        self.fallback_camera_shift = None
        self.fallback_camera_confidence = 0.0
        self.start_scene = None
        self.last_screen = None
        self.transition_pending = False
        self.transition_frame_count = 0
        self.transition_candidate = None
        self.transition_exit_type = None
        self.waiting_for_reset_scene = True
        self.reset_visible_frame_count = 0
        self.reset_scene_candidate = None
        self.flower_map.reset_episode()
        self.pending_event = {
            "type": "start",
            "run_id": self.run_id,
            "episode_id": self.episode_id,
        }
        self.pending_event_retry_enabled = True
        self._publish_pending_event()

    def retry_pending_event(self):
        if self.pending_event is not None and self.pending_event_retry_enabled:
            self._publish_pending_event()

    def _publish_pending_event(self):
        if self.pending_event is None:
            return
        event = self.pending_event
        values = {
            key: value
            for key, value in event.items()
            if key not in ("type", "run_id", "episode_id")
        }
        message = String()
        message.data = encode_event(
            event["type"],
            event["run_id"],
            event["episode_id"],
            **values,
        )
        self.episode_event_publisher.publish(message)

    def on_episode_ack(self, message):
        try:
            ack = decode_ack(message.data)
        except ValueError as error:
            self.get_logger().error(f"Acuse de episodio ignorado: {error}")
            return
        event = self.pending_event
        if (
            event is None
            or ack["run_id"] != event["run_id"]
            or ack["episode_id"] != event["episode_id"]
        ):
            return

        if ack["type"] == "rejected":
            self.pending_event_retry_enabled = False
            self.publish_status(
                f"protocol_error:{ack.get('reason', 'resultado rechazado')}"
            )
            self.get_logger().error(
                f"Agente rechazó el evento {ack['run_id']}/{ack['episode_id']}: "
                f"{ack.get('reason', 'sin motivo')}. El episodio queda bloqueado."
            )
            return

        if event["type"] == "start" and ack["type"] == "started":
            generation = ack.get("generation")
            individual = ack.get("individual")
            if (
                not isinstance(generation, int)
                or isinstance(generation, bool)
                or generation < 0
                or not isinstance(individual, int)
                or isinstance(individual, bool)
                or individual < 0
            ):
                self.get_logger().error(
                    "Acuse de inicio sin generación o individuo válidos."
                )
                return
            self.pending_event = None
            self.generation = generation
            self.individual = individual
            self.active = True
            self.start_time = time.monotonic()
            self.publish_status("episode_started")
            self.get_logger().info(
                f"Episodio {self.episode_id} iniciado "
                f"(generación {self.generation}, individuo "
                f"{self.individual + 1})."
            )
            return

        if event["type"] == "result" and ack["type"] == "result_accepted":
            scored_generation = ack.get("scored_generation")
            scored_individual = ack.get("scored_individual")
            if (
                not isinstance(scored_generation, int)
                or isinstance(scored_generation, bool)
                or scored_generation < 0
                or not isinstance(scored_individual, int)
                or isinstance(scored_individual, bool)
                or scored_individual < 0
            ):
                self.get_logger().error(
                    "Acuse de resultado sin individuo puntuado válido."
                )
                return
            result = self.pending_result_data
            if result is None:
                self.pending_event_retry_enabled = False
                self.get_logger().error(
                    "Acuse de resultado recibido sin datos pendientes del episodio."
                )
                return
            self.pending_event = None
            self.pending_event_retry_enabled = True
            self.generation = scored_generation
            self.individual = scored_individual
            self._append_metrics(
                result["outcome"],
                result["fitness"],
                result["elapsed"],
            )
            self.pending_result_data = None
            self.publish_status(
                f"{result['outcome']}:fitness={result['fitness']:.2f}:"
                f"time={result['elapsed']:.2f}"
            )
            restart_timer = self.create_timer(
                self.restart_delay,
                lambda: self.restart_episode(restart_timer),
            )
            return

        self.get_logger().error(
            f"Acuse {ack['type']} inesperado para evento {event['type']}."
        )

    def on_action(self, message):
        try:
            action = json.loads(message.data)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(action, dict):
            return
        if (
            action.get("run_id") != self.run_id
            or action.get("episode_id") != self.episode_id
        ):
            return
        try:
            generation = int(action["generation"])
            individual = int(action["individual"])
        except (KeyError, TypeError, ValueError):
            return
        if generation >= 0 and individual >= 0:
            self.generation = generation
            self.individual = individual

    def on_detections(self, message):
        try:
            detections = json.loads(message.data)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(detections, dict):
            return

        frame_seq = detections.get("frame_seq")
        if isinstance(frame_seq, int) and not isinstance(frame_seq, bool):
            if (
                self.last_processed_detection_seq is not None
                and frame_seq <= self.last_processed_detection_seq
            ):
                return
            self.last_processed_detection_seq = frame_seq
        if self.transition_pending or self.black_count > 0:
            return
        if self.active:
            self.last_detections = detections
        if not self.active or self.waiting_for_reset_scene:
            return
        self.reward.step()
        hornet = detections.get("hornet")
        hornet_position = self._hornet_center(hornet)
        flowers = detections.get("flowers", [])
        if not isinstance(flowers, list):
            return

        tracking = self.flower_map.update(
            flowers,
            hornet_position,
            fallback_camera_shift=self.fallback_camera_shift,
            fallback_confidence=self.fallback_camera_confidence,
        )
        world_position = tracking["world_position"]
        if (
            world_position is not None
            and tracking["odometry_confidence"] > 0.0
        ):
            if self.start_world_position is None:
                self.start_world_position = world_position
            self.previous_world_position = world_position

        if tracking["odometry_confidence"] > 0.0 and tracking["progress"] is not None:
            self.max_progress = max(
                self.max_progress,
                float(tracking["progress"]),
            )
            self.max_height = max(
                self.max_height,
                float(tracking["height"] or 0.0),
            )

        landmark_ids = tracking["landmark_ids"]
        mapped_flowers = []
        for index, flower in enumerate(flowers):
            if not isinstance(flower, dict):
                continue
            mapped = dict(flower)
            if index < len(landmark_ids):
                mapped["landmark_id"] = landmark_ids[index]
            mapped_flowers.append(mapped)

        exit_detection = detections.get("exit")
        if isinstance(exit_detection, dict) and exit_detection.get("type") in (
            "left",
            "right",
        ):
            self.exit_reached = True

        landed_id = self.landing_detector.update(hornet, mapped_flowers)
        if landed_id is not None:
            potential = None
            if tracking["odometry_confidence"] > 0.0:
                potential = self.flower_map.potential_for_landmark(landed_id)
                if potential is None:
                    potential = tracking["progress"]
            self.reward.landing(landed_id, potential)

    @staticmethod
    def _hornet_center(hornet):
        if not isinstance(hornet, dict):
            return None
        center = hornet.get("center")
        try:
            if isinstance(center, dict):
                return float(center["x"]), float(center["y"])
            return (
                float(hornet["x"]) + float(hornet["width"]) / 2.0,
                float(hornet["y"]) + float(hornet["height"]) / 2.0,
            )
        except (KeyError, TypeError, ValueError):
            return None

    def on_screen(self, message):
        if not self.active:
            return
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        except CvBridgeError as error:
            self.get_logger().warning(
                f"No se pudo leer la imagen del episodio: {error}"
            )
            return

        is_black = is_black_frame(
            image,
            black_level=self.black_level,
            black_fraction=self.black_fraction,
        )
        if self.waiting_for_reset_scene:
            if is_black:
                self.reset_visible_frame_count = 0
                self.reset_scene_candidate = None
                return
            self.reset_visible_frame_count += 1
            self.reset_scene_candidate = image.copy()
            if self.reset_visible_frame_count >= self.reset_warmup_frames:
                self.waiting_for_reset_scene = False
                self.start_scene = self.reset_scene_candidate
                self.last_screen = self.reset_scene_candidate
            return

        if is_black:
            self.black_count += 1
            if self.black_count >= self.black_frames_needed:
                self.transition_pending = True
                self.transition_frame_count = 0
                self.transition_candidate = None
                self.transition_exit_type = self._current_exit_type()
            return
        self.black_count = 0

        if self.transition_pending:
            self.transition_candidate = image.copy()
            self.transition_frame_count += 1
            if self.transition_frame_count >= self.transition_frames_needed:
                self._resolve_transition(self.transition_candidate)
            return

        if self.start_scene is None:
            self.start_scene = image.copy()
        if self.last_screen is not None:
            (
                self.fallback_camera_shift,
                self.fallback_camera_confidence,
            ) = estimate_camera_shift_with_confidence(self.last_screen, image)
        self.last_screen = image.copy()

    def _current_exit_type(self):
        if not isinstance(self.last_detections, dict):
            return None
        exit_detection = self.last_detections.get("exit")
        if not isinstance(exit_detection, dict):
            return None
        exit_type = exit_detection.get("type")
        return exit_type if exit_type in ("left", "right") else None

    def _resolve_transition(self, candidate_image):
        scene_changed = is_scene_change(
            self.start_scene,
            candidate_image,
            self.scene_change_threshold,
        )
        horizontal_motion = 0.0
        if (
            self.start_world_position is not None
            and self.previous_world_position is not None
        ):
            horizontal_motion = (
                self.previous_world_position[0] - self.start_world_position[0]
            )
        outcome = classify_terminal_outcome(
            scene_changed,
            self.transition_exit_type,
            horizontal_motion,
            self.minimum_exit_motion,
        )
        self.end_episode(outcome)

    def check_timeout(self):
        if not self.active:
            return
        elapsed = time.monotonic() - self.start_time
        if elapsed >= self.timeout_seconds:
            if self.transition_pending:
                self.end_episode("unknown")
            else:
                self.end_episode("timeout")

    def end_episode(self, outcome):
        if not self.active:
            return
        reward_outcome = "timeout" if outcome == "timeout" else outcome
        episode_progress = max(self.max_progress, self.reward.best_progress)
        self.reward.end(reward_outcome, max_progress=episode_progress)
        elapsed = time.monotonic() - self.start_time
        fitness = float(self.reward.reward)
        if not math.isfinite(fitness):
            raise ValueError('El fitness del episodio debe ser finito')
        self.active = False

        self.pending_result_data = {
            "outcome": outcome,
            "fitness": fitness,
            "elapsed": elapsed,
            "max_progress": max(self.max_progress, self.reward.best_progress),
        }
        self.pending_event = {
            "type": "result",
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            "outcome": outcome,
            "fitness": fitness,
        }
        self.pending_event_retry_enabled = True
        self._publish_pending_event()

        reset_message = Bool()
        reset_message.data = True
        self.reset_publisher.publish(reset_message)
        self._save_map()
        self.publish_status(
            f"{outcome}:fitness={fitness:.2f}:time={elapsed:.2f}:pending"
        )
        self.get_logger().info(
            f"Episodio {self.episode_id} terminado: {outcome}, "
            f"fitness={fitness:.2f}; esperando confirmación del agente."
        )

    def _append_metrics(self, outcome, fitness, elapsed):
        fields = (
            "episode_id",
            "generation",
            "individual",
            "outcome",
            "fitness",
            "max_progress",
            "max_height",
            "unique_flowers",
            "landings",
            "deaths",
            "survival_seconds",
            "exit_reached",
            "completed",
            "wrong_exits",
        )
        row = (
            self.episode_id,
            self.generation,
            self.individual,
            outcome,
            fitness,
            self.max_progress,
            self.max_height,
            len(self.reward.visited_ids),
            self.reward.landings,
            self.reward.deaths,
            elapsed,
            int(self.exit_reached),
            int(outcome == "success"),
            self.reward.wrong_exits,
        )
        try:
            new_file = not self.metrics_path.exists()
            with self.metrics_path.open("a", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                if new_file:
                    writer.writerow(fields)
                writer.writerow(row)
        except OSError as error:
            self.get_logger().error(f"No se pudieron guardar las métricas: {error}")

    def _save_map(self):
        try:
            self.flower_map.save(self.flower_map_path)
        except OSError as error:
            self.get_logger().error(f"No se pudo guardar el mapa de flores: {error}")

    def restart_episode(self, timer):
        timer.cancel()
        self.start_episode()

    def publish_status(self, status):
        message = String()
        message.data = status
        self.status_publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = EpisodeManager()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
