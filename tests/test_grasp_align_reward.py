"""Check time-aligned refresh inside paired reinforcement rollouts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from test_multilayer_reinforce import TrainingFixture, generator
from test_synthetic_rollout import FakeScene
from weight_space_decoder import multilayer_reinforce as reinforce
from weight_space_decoder.adapters import AdapterSchema, LayerSpec


class AlignedRefreshTests(unittest.TestCase):
    def test_alignment_requires_ten_action_wrist_refresh(self):
        with self.assertRaisesRegex(ValueError, "Aligned refresh requires a 10-action"):
            reinforce.run(None, None, None, None, None, steps=1, aligned_refresh=True)
        self.assertEqual(reinforce.observation_options(50, 0.0, False, False), {})

    def test_both_reward_samples_use_the_elapsed_slots_of_refreshed_plans(self):
        def observe(runner, task, states, wrist, noise):
            prediction = torch.zeros(len(states), noise.size(1), 50, 6)
            prediction[..., 0] = torch.arange(50) / 100 + 0.2
            return None, prediction

        schema = AdapterSchema("fixture", "rev", (LayerSpec("layer", 2, 2, 1),))
        factors = {"layer": (torch.ones(1, 2), torch.ones(2, 1))}
        with (
            TemporaryDirectory() as temp,
            patch.object(reinforce, "SyntheticScene", FakeScene),
            patch.object(reinforce, "decode", return_value=factors),
            patch("weight_space_decoder.synthetic_rollout.observe", side_effect=observe) as predict,
        ):
            evidence = reinforce.rollout_pair(
                object(), Mock(), {"destination": "hold", "command": "Lift it."}, [61, 62],
                torch.zeros(2, 1), schema, [], Path(temp), actions_per_observation=10,
                plan_retention=0.75, retain_gripper=True, aligned_refresh=True,
            )
        self.assertEqual(predict.call_count, 30)
        for sign in ("plus", "minus"):
            self.assertEqual([trial["seed"] for trial in evidence[sign]["trials"]], [61, 62])
            for trial in evidence[sign]["trials"]:
                arm = np.asarray(trial["targets_rad"])[:, 0]
                self.assertAlmostEqual(arm[20], 0.40)
                self.assertAlmostEqual(arm[29], 0.49)
                self.assertAlmostEqual(arm[50], 0.20)
                self.assertAlmostEqual(arm[70], 0.40)
                self.assertEqual(trial["reward"], 1.0)


class AlignedRefreshProvenanceTests(TrainingFixture):
    def setUp(self):
        super().setUp()
        generator.train(
            self.accepted, self.capabilities, self.vectors, self.parent.parent, [2], 3, "cpu", 17
        )

    def simulate(self, runner, task, scenes, *, frames, **options):
        self.assertEqual(options, {"actions_per_observation": 10, "aligned_refresh": True})
        return super().simulate(runner, task, scenes, frames=frames)

    def test_resume_protects_refreshed_action_alignment(self):
        self.train(1, actions_per_observation=10, aligned_refresh=True)
        checkpoint = torch.load(self.output, map_location="cpu", weights_only=True)
        provenance = checkpoint["rl_provenance"]
        self.assertIs(provenance["aligned_refresh"], True)
        trail = self.output.with_suffix(".rollouts") / "step-000001.json"
        self.assertEqual(json.loads(trail.read_text())["provenance"], provenance)
        with self.assertRaisesRegex(ValueError, "different training inputs or settings"):
            self.train(2, actions_per_observation=10, aligned_refresh=False)


if __name__ == "__main__":
    unittest.main()
