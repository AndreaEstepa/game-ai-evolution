import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from silksong_capture.agent.evolution import GeneticAlgorithm
from silksong_capture.agent.episode_protocol import (
    decode_ack,
    decode_event,
    encode_ack,
    encode_event,
)
from silksong_capture.agent.training_state import (
    archive_file,
    load_training_state,
    save_training_state,
)


class EpisodeProtocolTests(unittest.TestCase):
    def test_round_trips_start_and_result_events(self):
        start = decode_event(encode_event("start", "run-a", 1))
        result = decode_event(
            encode_event(
                "result",
                "run-a",
                1,
                outcome="timeout",
                fitness=-10.0,
            )
        )

        self.assertEqual(start["type"], "start")
        self.assertEqual(start["episode_id"], 1)
        self.assertEqual(result["outcome"], "timeout")
        self.assertEqual(result["fitness"], -10.0)
        self.assertEqual(
            (start["run_id"], start["episode_id"]),
            (result["run_id"], result["episode_id"]),
        )

    def test_rejects_non_finite_results_and_boolean_episode_ids(self):
        with self.assertRaises(ValueError):
            encode_event("result", "run-a", 1, outcome="timeout", fitness=float("nan"))
        with self.assertRaises(ValueError):
            encode_event("start", "run-a", True)

    def test_round_trips_acknowledgements(self):
        ack = decode_ack(
            encode_ack(
                "result_accepted",
                "run-a",
                3,
                scored_generation=2,
                scored_individual=4,
                generation=2,
                individual=5,
            )
        )

        self.assertEqual(ack["type"], "result_accepted")
        self.assertEqual(ack["scored_generation"], 2)

    def test_rejection_requires_a_reason(self):
        payload = json.dumps(
            {"type": "rejected", "run_id": "run-a", "episode_id": 1}
        )
        with self.assertRaises(ValueError):
            decode_ack(payload)


class EvolutionCheckpointTests(unittest.TestCase):
    def make_evolution(self, seed):
        return GeneticAlgorithm(
            gene_count=5,
            population_size=4,
            elite_count=1,
            tournament_size=2,
            mutation_probability=0.5,
            mutation_sigma=0.2,
            seed=seed,
        )

    def test_partial_population_and_rng_resume_exactly(self):
        original = self.make_evolution(7)
        original.submit_fitness(1.0)
        original.submit_fitness(2.0)

        resumed = self.make_evolution(99)
        resumed.load_state_dict(original.state_dict())
        self.assertEqual(resumed.generation, 0)
        self.assertEqual(resumed.individual_index, 2)
        self.assertEqual(resumed.fitnesses, [1.0, 2.0, None, None])

        for score in (3.0, 4.0):
            original.submit_fitness(score)
            resumed.submit_fitness(score)

        self.assertEqual(resumed.generation, original.generation)
        self.assertEqual(resumed.best_fitness, original.best_fitness)
        self.assertTrue(np.array_equal(resumed.population, original.population))

    def test_rejects_checkpoint_with_different_genome_size(self):
        state = self.make_evolution(7).state_dict()
        incompatible = GeneticAlgorithm(gene_count=6, population_size=4, elite_count=1)
        with self.assertRaises(ValueError):
            incompatible.load_state_dict(state)

    def test_checkpoint_rejects_score_for_active_individual(self):
        evolution = self.make_evolution(7)
        state = evolution.state_dict()
        state["fitnesses"][0] = 1.0
        with self.assertRaises(ValueError):
            evolution.load_state_dict(state)

    def test_checkpoint_round_trip_and_archive_preserve_previous_run(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "training_state.json"
            save_training_state(checkpoint, {"run": 1})
            save_training_state(checkpoint, {"run": 2})

            archived = archive_file(checkpoint)

            self.assertIsNotNone(archived)
            self.assertEqual(load_training_state(archived)["run"], 2)
            self.assertEqual(load_training_state(checkpoint)["run"], 2)


if __name__ == "__main__":
    unittest.main()
