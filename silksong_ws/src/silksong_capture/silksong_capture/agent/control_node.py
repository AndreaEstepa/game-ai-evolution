import json

import rclpy
from rclpy.parameter import Parameter
from rclpy.node import Node
from std_msgs.msg import Bool, String


KEY_BINDINGS = {
    "left": ("special", "left"),
    "right": ("special", "right"),
    "down": ("special", "down"),
    "jump": ("character", "z"),
    "attack": ("character", "x"),
    "f8": ("special", "f8"),
}


def create_key_mapping(key, key_code):
    """Construye el mapa de teclas usando los tipos de pynput."""
    mapping = {}
    for name, (kind, value) in KEY_BINDINGS.items():
        if kind == "special":
            mapping[name] = getattr(key, value)
        else:
            mapping[name] = key_code.from_char(value)
    return mapping


def update_pressed_keys(controller, key_mapping, active_keys, new_keys):
    """Aplica las diferencias entre las teclas activas y las solicitadas."""
    new_keys = set(new_keys)
    for key_name in active_keys - new_keys:
        controller.release(key_mapping[key_name])
    for key_name in new_keys - active_keys:
        controller.press(key_mapping[key_name])
    return new_keys


def release_pressed_keys(controller, key_mapping, active_keys):
    """Libera todas las teclas activas y devuelve un conjunto vacío."""
    for key_name in active_keys:
        controller.release(key_mapping[key_name])
    return set()


def read_buttons(message_text):
    """
    Convierte el texto JSON recibido en una lista de botonessss
    """
    try:
        message = json.loads(message_text)
    except (json.JSONDecodeError, TypeError):
        return []

    if not isinstance(message, dict):
        return []

    buttons = message.get("buttons", [])
    if not isinstance(buttons, list):
        return []

    result = []
    for button in buttons:
        if isinstance(button, str) and button in KEY_BINDINGS and button not in result:
            result.append(button)
    return result


class GameControl(Node):
    """
    Convierte las acciones de /agent/action en teclas y los envia eal juego
    """
    def __init__(self):
        super().__init__("game_control")

        self.declare_parameter("reset_keys", Parameter.Type.STRING_ARRAY)
        reset_keys_parameter = self.get_parameter_or(
            "reset_keys",
            Parameter("reset_keys", Parameter.Type.STRING_ARRAY, []),
        )
        self.reset_keys = list(reset_keys_parameter.value)

        try:
            from pynput.keyboard import Controller, Key, KeyCode
        except ImportError as error:
            raise RuntimeError(
                "Falta pynput; instálalo para habilitar el control de teclado."
            ) from error

        self.keyboard = Controller()
        self.key_mapping = create_key_mapping(Key, KeyCode)
        self.active_keys = set()
        self.action_subscription = self.create_subscription(
            String,
            "/agent/action",
            self.on_action,
            10,
        )
        self.reset_subscription = self.create_subscription(
            Bool,
            "/agent/reset_episode",
            self.on_reset,
            10,
        )

        self.get_logger().info(
            "Control preparado "
            "Acciones: izquierda, derecha, salto y abajo+ataque; "
            "backend de teclado pynput."
        )

    def press_key(self, key_name):
        key = self.key_mapping.get(key_name)
        if key is None:
            return
        self.keyboard.press(key)
        self.keyboard.release(key)

    def on_action(self, message):
        buttons = read_buttons(message.data)
        self.active_keys = update_pressed_keys(
            self.keyboard,
            self.key_mapping,
            self.active_keys,
            buttons,
        )

    def on_reset(self, message):
        if not message.data:
            return
        self.active_keys = release_pressed_keys(
            self.keyboard,
            self.key_mapping,
            self.active_keys,
        )
        for key_name in self.reset_keys:
            if key_name in self.key_mapping:
                self.press_key(key_name)

    def stop_keys(self):
        self.active_keys = release_pressed_keys(
            self.keyboard,
            self.key_mapping,
            self.active_keys,
        )

def main(args=None):
    rclpy.init(args=args)
    node = GameControl()
    try:
        rclpy.spin(node)
    finally:
        node.stop_keys()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()