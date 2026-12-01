import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import Image


class ImageViewer(Node):
    def __init__(self):
        super().__init__("image_viewer")
        self.declare_parameter("image_topic", "/vision/red_mask")
        self.image_topic = self.get_parameter("image_topic").value
        self.bridge = CvBridge()
        self.window_name = "ROS 2 image viewer"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        self.subscription = self.create_subscription(
            Image,
            self.image_topic,
            self.show_image,
            10,
        )
        self.get_logger().info(
            f"Mostrando imágenes de {self.image_topic}; pulsa Ctrl+C para cerrar."
        )

    def show_image(self, message):
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        except CvBridgeError as error:
            self.get_logger().error(
                f"No se pudo convertir el mensaje de imagen: {error}"
            )
            return

        cv2.imshow(self.window_name, image)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = ImageViewer()

    try:
        rclpy.spin(node)
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
