import unittest
from types import SimpleNamespace

from silksong_capture.agent.control_node import (
    create_key_mapping,
    read_buttons,
    release_pressed_keys,
    update_pressed_keys,
)


class FakeController:
    def __init__(self):
        self.events = []

    def press(self, key):
        self.events.append(("press", key))

    def release(self, key):
        self.events.append(("release", key))


class ControlNodeTests(unittest.TestCase):
    def test_create_key_mapping_maps_special_and_character_keys(self):
        key = SimpleNamespace(left="LEFT", right="RIGHT", down="DOWN", f8="F8")
        key_code = SimpleNamespace(
            from_char=lambda character: f"CHAR:{character}"
        )

        mapping = create_key_mapping(key, key_code)

        self.assertEqual(
            mapping,
            {
                "left": "LEFT",
                "right": "RIGHT",
                "down": "DOWN",
                "jump": "CHAR:z",
                "attack": "CHAR:x",
                "f8": "F8",
            },
        )

    def test_read_buttons_keeps_supported_unique_buttons(self):
        buttons = read_buttons(
            '{"buttons":["left","jump","left","unknown",null,[]]}'
        )

        self.assertEqual(buttons, ["left", "jump"])

    def test_update_pressed_keys_releases_and_presses_only_changes(self):
        controller = FakeController()
        key_mapping = {"left": "LEFT", "jump": "JUMP", "attack": "ATTACK"}

        active = update_pressed_keys(
            controller,
            key_mapping,
            {"left", "jump"},
            {"jump", "attack"},
        )

        self.assertEqual(active, {"jump", "attack"})
        self.assertCountEqual(
            controller.events,
            [("release", "LEFT"), ("press", "ATTACK")],
        )

    def test_release_pressed_keys_releases_every_active_key(self):
        controller = FakeController()

        active = release_pressed_keys(
            controller,
            {"left": "LEFT", "jump": "JUMP"},
            {"left", "jump"},
        )

        self.assertEqual(active, set())
        self.assertCountEqual(
            controller.events,
            [("release", "LEFT"), ("release", "JUMP")],
        )


if __name__ == "__main__":
    unittest.main()
