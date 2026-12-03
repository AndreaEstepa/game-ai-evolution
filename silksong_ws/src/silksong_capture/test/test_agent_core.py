import json
import unittest

import numpy as np

from silksong_capture.agent.evolution import GeneticAlgorithm
from silksong_capture.agent.network import ACTION_BUTTONS, MLPPolicy
from silksong_capture.agent.observations import (
    BINARY_INPUT_HEIGHT,
    BINARY_INPUT_WIDTH,
    OBSERVATION_SIZE,
    encode_binary_image,
    encode_detections,
)
from silksong_capture.agent.episode_core import (
    directional_progress_delta,
    estimate_camera_shift,
    failure_fitness,
    horizontal_world_delta,
    is_forward_room_transition,
    is_black_frame,
    is_scene_change,
    success_fitness,
    timeout_fitness,
)


class ObservationTests(unittest.TestCase):
    def test_encodes_hornet_and_nearest_flower(self):
        payload = json.dumps(
            {
                "hornet": {
                    "center": {"x": 100, "y": 90},
                    "orientation": "R",
                    "score": 0.9,
                },
                "flowers": [
                    {"center": {"x": 290, "y": 90}, "score": 0.8},
                    {"center": {"x": 120, "y": 108}, "score": 0.7},
                ],
            }
        )

        observation = encode_detections(payload)

        self.assertEqual(observation.shape, (OBSERVATION_SIZE,))
        self.assertEqual(observation[2], 1.0)
        self.assertEqual(observation[3], 1.0)
        self.assertAlmostEqual(observation[5], 20 / 320)
        self.assertAlmostEqual(observation[6], 18 / 180)
        self.assertEqual(observation[8], 1.0)
        self.assertEqual(observation[9], 0.7)

    def test_missing_detections_have_presence_flags_off(self):
        observation = encode_detections('{"hornet":null,"flowers":[]}')

        self.assertEqual(observation.shape, (OBSERVATION_SIZE,))
        self.assertEqual(observation[2], 0.0)
        self.assertEqual(observation[8], 0.0)

    def test_rejects_malformed_detection(self):
        with self.assertRaises(ValueError):
            encode_detections('{"hornet": [], "flowers":[]}')

    def test_encodes_binary_image_as_small_normalized_observation(self):
        image = np.zeros((180, 320), dtype=np.uint8)
        image[:90, :160] = 255

        observation = encode_binary_image(image)

        self.assertEqual(
            observation.shape,
            (BINARY_INPUT_WIDTH * BINARY_INPUT_HEIGHT,),
        )
        grid = observation.reshape(BINARY_INPUT_HEIGHT, BINARY_INPUT_WIDTH)
        self.assertTrue(np.all(grid[:9, :16] == 1.0))
        self.assertTrue(np.all(grid[:9, 16:] == 0.0))
        self.assertTrue(np.all(grid[9:, :] == 0.0))

    def test_rejects_empty_binary_image(self):
        with self.assertRaises(ValueError):
            encode_binary_image(np.zeros((0, 0), dtype=np.uint8))


class NetworkTests(unittest.TestCase):
    def test_network_has_fixed_output_shape(self):
        policy = MLPPolicy(hidden_size=4)
        outputs = policy.forward(
            np.zeros(policy.parameter_count),
            np.zeros(policy.input_size),
        )

        self.assertEqual(outputs.shape, (len(policy.action_names),))
        self.assertEqual(policy.choose_action(
            np.zeros(policy.parameter_count),
            np.zeros(policy.input_size),
        ), "neutral")

    def test_actions_are_limited_to_the_configured_moves(self):
        self.assertEqual(
            ACTION_BUTTONS,
            {
                "neutral": [],
                "left": ["left"],
                "right": ["right"],
                "jump": ["jump"],
                "left_jump": ["left", "jump"],
                "right_jump": ["right", "jump"],
                "down_attack": ["down", "attack"],
            },
        )
        self.assertEqual(
            MLPPolicy().action_names,
            (
                "neutral",
                "left",
                "right",
                "jump",
                "left_jump",
                "right_jump",
                "down_attack",
            ),
        )


class EvolutionTests(unittest.TestCase):
    def test_scoring_population_advances_generation(self):
        evolution = GeneticAlgorithm(
            gene_count=3,
            population_size=4,
            elite_count=1,
            tournament_size=2,
            seed=7,
        )

        for score in (1.0, 2.0, 3.0):
            self.assertFalse(evolution.submit_fitness(score))
        self.assertTrue(evolution.submit_fitness(4.0))

        self.assertEqual(evolution.generation, 1)
        self.assertEqual(evolution.individual_index, 0)
        self.assertEqual(evolution.population.shape, (4, 3))
        self.assertEqual(evolution.best_fitness, 4.0)
        self.assertTrue(all(score is None for score in evolution.fitnesses))

    def test_rejects_non_finite_fitness(self):
        evolution = GeneticAlgorithm(
            gene_count=2,
            population_size=2,
            elite_count=1,
            tournament_size=2,
        )
        with self.assertRaises(ValueError):
            evolution.submit_fitness(float("nan"))


class EpisodeTests(unittest.TestCase):
    def test_black_screen_is_detected(self):
        black = np.zeros((180, 320, 3), dtype=np.uint8)
        self.assertTrue(is_black_frame(black))

    def test_normal_screen_is_not_black(self):
        normal = np.full((180, 320, 3), 220, dtype=np.uint8)
        self.assertFalse(is_black_frame(normal))

    def test_timeout_fitness_uses_progress(self):
        fitness = timeout_fitness(
            max_progress=0.5,
            elapsed_seconds=60,
            timeout_seconds=60,
        )
        self.assertEqual(fitness, 30.0)

    def test_upward_progress_is_weighted_more_than_rightward_progress(self):
        rightward = directional_progress_delta(
            (100, 100),
            (132, 100),
            (0, 0),
            320,
            180,
        )
        upward = directional_progress_delta(
            (100, 100),
            (100, 82),
            (0, 0),
            320,
            180,
        )

        self.assertAlmostEqual(rightward, 1 / 30)
        self.assertAlmostEqual(upward, 1 / 15)

    def test_camera_scroll_counts_as_world_progress(self):
        previous = np.random.default_rng(7).integers(
            0,
            256,
            (180, 320, 3),
            dtype=np.uint8,
        )
        current = np.roll(previous, -24, axis=1)

        shift_x, _ = estimate_camera_shift(previous, current)
        progress = directional_progress_delta(
            (160, 90),
            (160, 90),
            (shift_x, 0),
            320,
            180,
        )

        self.assertLess(shift_x, 0)
        self.assertGreater(progress, 0)

    def test_scene_change_compares_stable_room_appearance(self):
        first_scene = np.zeros((180, 320, 3), dtype=np.uint8)
        same_scene = first_scene.copy()
        different_scene = np.full((180, 320, 3), 255, dtype=np.uint8)

        self.assertFalse(is_scene_change(first_scene, same_scene))
        self.assertTrue(is_scene_change(first_scene, different_scene))

    def test_room_transition_requires_scene_to_move_right_to_left(self):
        first_scene = np.zeros((180, 320, 3), dtype=np.uint8)
        next_scene = np.full((180, 320, 3), 255, dtype=np.uint8)

        self.assertTrue(is_forward_room_transition(
            first_scene,
            next_scene,
            horizontal_shift=-12,
        ))
        self.assertFalse(is_forward_room_transition(
            first_scene,
            next_scene,
            horizontal_shift=12,
        ))
        self.assertFalse(is_forward_room_transition(
            first_scene,
            next_scene,
            horizontal_shift=0,
        ))

    def test_room_transition_direction_uses_world_motion_before_fade(self):
        rightward_motion = horizontal_world_delta(
            (160, 90),
            (160, 90),
            (-12, 0),
            320,
        )
        leftward_motion = horizontal_world_delta(
            (160, 90),
            (160, 90),
            (12, 0),
            320,
        )

        self.assertGreater(rightward_motion, 0)
        self.assertLess(leftward_motion, 0)

    def test_failure_fitness_is_worse_than_timeout_and_success(self):
        self.assertLess(failure_fitness(), timeout_fitness(0.0, 60, 60))
        self.assertLess(
            failure_fitness(),
            success_fitness(30, 60),
        )

    def test_success_fitness_has_completion_bonus(self):
        fitness = success_fitness(
            elapsed_seconds=30,
            timeout_seconds=60,
        )
        self.assertEqual(fitness, 1300.0)


if __name__ == "__main__":
    unittest.main()
