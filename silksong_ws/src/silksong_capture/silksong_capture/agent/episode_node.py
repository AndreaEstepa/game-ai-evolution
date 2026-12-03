import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, String

from .episode_core import (
    directional_progress_delta,
    estimate_camera_shift,
    failure_fitness,
    horizontal_world_delta,
    is_forward_room_transition,
    is_black_frame,
    success_fitness,
    timeout_fitness,
)


class EpisodeManager(Node):
    """
    Termina un episodio por fundido negro o por tiempo limite
    """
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
        self.bridge = CvBridge()
        self.active = False
        self.start_time = 0.0
        self.black_count = 0
        self.max_progress = 0.0
        self.progress_total = 0.0
        self.hornet_position = None
        self.previous_hornet_position = None
        self.last_screen = None
        self.start_scene = None
        self.transition_pending = False
        self.transition_frame_count = 0
        self.transition_candidate = None
        self.transition_horizontal_shift = 0.0
        self.recent_horizontal_motion = []
        self.waiting_for_reset_scene = False
        self.reset_visible_frame_count = 0
        self.reset_scene_candidate = None

        self.start_publisher = self.create_publisher(
            Bool,
            "/agent/start_episode",
            10,
        )
        self.fitness_publisher = self.create_publisher(
            Float32,
            "/agent/fitness",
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

        self.timer = self.create_timer(0.1, self.check_timeout)
        self.create_timer(0.5, self.start_first_episode)
        self.get_logger().info(
            "Supervisor preparado. Objetivo: cambio de sala confirmado; "
            f"limite: {self.timeout_seconds:g} segundos."
        )

    def start_first_episode(self):
        if self.active:
            return
        self.start_episode()

    def start_episode(self):
        self.active = True
        self.start_time = time.monotonic()
        self.black_count = 0
        self.max_progress = 0.0
        self.progress_total = 0.0
        self.hornet_position = None
        self.previous_hornet_position = None
        self.last_screen = None
        self.start_scene = None
        self.transition_pending = False
        self.transition_frame_count = 0
        self.transition_candidate = None
        self.transition_horizontal_shift = 0.0
        self.recent_horizontal_motion = []
        self.waiting_for_reset_scene = True
        self.reset_visible_frame_count = 0
        self.reset_scene_candidate = None
        message = Bool()
        message.data = True
        self.start_publisher.publish(message)
        self.publish_status("episode_started")
        self.get_logger().info("Episodio iniciado")

    def on_detections(self, message):
        if not self.active:
            return

        try:
            import json
            detections = json.loads(message.data)
            hornet = detections.get("hornet")
            if hornet is not None:
                center = hornet.get("center")
                if center is not None:
                    self.hornet_position = (
                        float(center["x"]),
                        float(center["y"]),
                    )
                else:
                    self.hornet_position = None
            else:
                self.hornet_position = None
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return

    def on_screen(self, message):
        if not self.active:
            return
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        except Exception as error:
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
                self.previous_hornet_position = self.hornet_position
            return

        if is_black:
            self.black_count += 1
            if self.black_count >= self.black_frames_needed:
                self.transition_pending = True
                self.transition_frame_count = 0
                self.transition_candidate = None
                self.transition_horizontal_shift = -sum(
                    self.recent_horizontal_motion
                )
            return

        self.black_count = 0

        if self.transition_pending:
            self.transition_candidate = image.copy()
            self.transition_frame_count += 1
            if self.transition_frame_count >= self.transition_frames_needed:
                if is_forward_room_transition(
                    self.start_scene,
                    self.transition_candidate,
                    self.transition_horizontal_shift,
                    self.scene_change_threshold,
                ):
                    elapsed = time.monotonic() - self.start_time
                    self.end_episode(
                        "success",
                        success_fitness(elapsed, self.timeout_seconds),
                    )
                else:
                    self.end_episode("death", failure_fitness())
            return

        if self.start_scene is None:
            self.start_scene = image.copy()

        camera_shift = estimate_camera_shift(self.last_screen, image)
        height, width = image.shape[:2]
        horizontal_motion = horizontal_world_delta(
            self.previous_hornet_position,
            self.hornet_position,
            camera_shift,
            width,
        )
        self.recent_horizontal_motion.append(horizontal_motion)
        if len(self.recent_horizontal_motion) > 10:
            self.recent_horizontal_motion.pop(0)
        self.progress_total += directional_progress_delta(
            self.previous_hornet_position,
            self.hornet_position,
            camera_shift,
            width,
            height,
        )
        self.max_progress = max(
            self.max_progress,
            min(1.0, max(0.0, self.progress_total)),
        )
        self.previous_hornet_position = self.hornet_position
        self.last_screen = image.copy()

    def check_timeout(self):
        if not self.active:
            return
        elapsed = time.monotonic() - self.start_time
        if elapsed >= self.timeout_seconds:
            if self.transition_pending:
                self.end_episode("death", failure_fitness())
                return
            fitness = timeout_fitness(
                self.max_progress,
                elapsed,
                self.timeout_seconds,
            )
            self.end_episode("timeout", fitness)

    def end_episode(self, reason, fitness):
        if not self.active:
            return
        elapsed = time.monotonic() - self.start_time
        self.active = False
        fitness_message = Float32()
        fitness_message.data = float(fitness)
        self.fitness_publisher.publish(fitness_message)

        reset_message = Bool()
        reset_message.data = True
        self.reset_publisher.publish(reset_message)
        self.publish_status(
            f"{reason}:fitness={fitness:.2f}:time={elapsed:.2f}"
        )
        self.get_logger().info(
            f"Episodio terminado: {reason}, fitness={fitness:.2f}"
        )

        restart_timer = self.create_timer(
            self.restart_delay,
            lambda: self.restart_episode(restart_timer),
        )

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