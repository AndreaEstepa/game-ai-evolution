import tempfile
import unittest
from pathlib import Path

from silksong_capture.agent.flower_map import FlowerMap
from silksong_capture.agent.reward import EpisodeReward, LandingDetector, RewardConfig


def flower(x, y=100, score=0.9):
    return {
        "x": x - 5,
        "y": y,
        "width": 10,
        "height": 5,
        "center": {"x": x, "y": y + 2},
        "score": score,
    }


class FlowerMapTests(unittest.TestCase):
    def test_common_flower_motion_estimates_camera_and_world_progress(self):
        tracker = FlowerMap()
        first = tracker.update(
            [flower(50), flower(120)],
            hornet_position=(160, 80),
        )
        second = tracker.update(
            [flower(40), flower(110)],
            hornet_position=(160, 80),
        )

        self.assertEqual(first["landmark_ids"], [0, 1])
        self.assertEqual(second["landmark_ids"], [0, 1])
        self.assertAlmostEqual(second["camera_shift"][0], -10.0)
        self.assertGreater(second["odometry_confidence"], 0.0)
        self.assertAlmostEqual(second["world_position"][0], 170.0)
        self.assertGreater(second["progress"], first["progress"])

    def test_map_round_trip_keeps_landmark_ids(self):
        tracker = FlowerMap()
        tracker.update([flower(50), flower(120)], (160, 80))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.json"
            tracker.save(path)
            restored = FlowerMap()
            self.assertTrue(restored.load(path))
            restored.reset_episode()
            result = restored.update([flower(50), flower(120)], (160, 80))
        self.assertEqual(result["landmark_ids"], [0, 1])

    def test_confident_image_flow_is_a_fallback_with_few_visible_flowers(self):
        tracker = FlowerMap()
        tracker.update([flower(50)], (160, 80))
        result = tracker.update(
            [flower(40)],
            (160, 80),
            fallback_camera_shift=(-10.0, 0.0),
            fallback_confidence=0.8,
        )

        self.assertAlmostEqual(result["camera_shift"][0], -10.0)
        self.assertGreater(result["odometry_confidence"], 0.0)
        self.assertEqual(result["landmark_ids"], [0])

    def test_map_realigns_episode_start_from_known_landmarks(self):
        tracker = FlowerMap()
        tracker.update([flower(50), flower(120)], (160, 80))
        tracker.reset_episode()
        result = tracker.update(
            [flower(40), flower(110)],
            (160, 80),
        )

        self.assertAlmostEqual(tracker.camera_offset[0], 10.0)
        self.assertEqual(result["landmark_ids"], [0, 1])
        self.assertGreater(result["odometry_confidence"], 0.0)


class RewardTests(unittest.TestCase):
    def test_landing_requires_airborne_to_contact_transition(self):
        detector = LandingDetector()
        platform = {
            "x": 90,
            "y": 100,
            "width": 40,
            "height": 8,
            "landmark_id": 12,
        }
        self.assertIsNone(detector.update(
            {"x": 100, "y": 20, "width": 20, "height": 20},
            [platform],
        ))
        self.assertIsNone(detector.update(
            {"x": 100, "y": 80, "width": 20, "height": 20},
            [platform],
        ))
        self.assertEqual(detector.update(
            {"x": 100, "y": 80, "width": 20, "height": 20},
            [platform],
        ), 12)
        self.assertIsNone(detector.update(
            {"x": 100, "y": 80, "width": 20, "height": 20},
            [platform],
        ))

    def test_starting_on_a_platform_is_not_counted_as_a_landing(self):
        detector = LandingDetector()
        platform = {
            "x": 90,
            "y": 100,
            "width": 40,
            "height": 8,
            "landmark_id": 12,
        }
        hornet = {"x": 100, "y": 80, "width": 20, "height": 20}
        self.assertIsNone(detector.update(hornet, [platform]))
        self.assertIsNone(detector.update(hornet, [platform]))
        self.assertEqual(detector.state, LandingDetector.ON_FLOWER)

    def test_rewards_are_one_shot_and_terminal_rewards_do_not_repeat(self):
        reward = EpisodeReward(RewardConfig())
        self.assertEqual(reward.landing(1, 0.1), 10.0)
        self.assertEqual(reward.landing(1, 0.1), 0.0)
        self.assertEqual(reward.landing(2, 0.05), 3.0)
        self.assertEqual(reward.step(), -0.01)
        self.assertEqual(reward.end("success"), 100.0)
        self.assertEqual(reward.end("success"), 0.0)
        self.assertEqual(reward.landings, 3)
        self.assertEqual(len(reward.visited_ids), 2)

    def test_terminal_penalties_are_separate_from_success(self):
        reward = EpisodeReward()
        self.assertEqual(reward.end("wrong_exit"), -100.0)
        self.assertEqual(reward.wrong_exits, 1)

        death = EpisodeReward()
        self.assertEqual(death.end("death"), -2.0)
        self.assertEqual(death.deaths, 1)

    def test_death_keeps_large_positive_reward_for_max_progress(self):
        reward = EpisodeReward()

        self.assertEqual(reward.end("death", max_progress=0.3), 28.0)
        self.assertEqual(reward.reward, 28.0)
        self.assertEqual(reward.end("death", max_progress=0.8), 0.0)

    def test_progress_reward_is_capped_and_does_not_reduce_wrong_exit_penalty(self):
        reward = EpisodeReward()
        self.assertEqual(reward.end("unknown", max_progress=2.0), 98.0)

        wrong_exit = EpisodeReward()
        self.assertEqual(wrong_exit.end("wrong_exit", max_progress=0.8), -100.0)

    def test_progress_reward_can_be_disabled_or_configured(self):
        reward = EpisodeReward(
            RewardConfig(
                death=-1.0,
                max_progress_reward=50.0,
                max_progress_reward_cap=20.0,
            )
        )
        self.assertEqual(reward.end("death", max_progress=0.2), 9.0)

    def test_novel_landing_without_reliable_odometry_has_no_progress_bonus(self):
        reward = EpisodeReward()
        self.assertEqual(reward.landing(5), 5.0)
        self.assertEqual(reward.best_progress, 0.0)


if __name__ == "__main__":
    unittest.main()
