"""Exercise retained arm and jaw plans through paired reinforcement trials."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_multilayer_reinforce import TrainingFixture, generator
from weight_space_decoder import multilayer_reinforce as reinforce
from weight_space_decoder.adapters import AdapterSchema, LayerSpec


class RetentionTimingTests(unittest.TestCase):
    def test_invalid_retention_is_rejected_before_policy_or_file_access(self):
        for interval, retention, jaw in ((50, 0.75, True), (5, 0, True), (10, -0.1, False), (10, 1.1, False)):
            with self.subTest(interval=interval, retention=retention, jaw=jaw):
                with self.assertRaisesRegex(ValueError, "[Pp]lan retention"):
                    reinforce.run(
                        None, None, None, None, None, steps=1, actions_per_observation=interval,
                        plan_retention=retention, retain_gripper=jaw,
                    )

    def test_both_signs_execute_original_jaw_and_blend_fresh_arm_at_ten_actions(self):
        class Scene:
            def __init__(self, seed):
                self.reset_episode(seed)

            def reset_episode(self, seed):
                self.seed = seed
                self.frame = 0
                self.state = np.zeros(6)
                self.object_xyz = np.zeros(3)

            def wrist_image(self):
                return np.full((2, 2, 3), self.frame, dtype=np.uint8)

            def step(self, action):
                self.state = action
                self.frame += 1

            def metrics(self):
                return {"frames": self.frame, "success": True}

        class Swap:
            def load(self, path):
                pass

            def restore(self):
                pass

        def observe(runner, command, states, wrist, noise):
            frame = wrist[0, 0, 0, 0].item()
            predictions = torch.zeros(len(states), noise.size(1), 50, 6)
            predictions[..., 0] = 0.4 if frame % 50 == 0 else 0.8
            predictions[..., 5] = 0.1 if frame % 50 == 0 else 0.5
            return None, predictions

        schema = AdapterSchema("fixture", "revision", (LayerSpec("layer", 2, 2, 1),))
        with (
            TemporaryDirectory() as temp,
            patch.object(reinforce, "SyntheticScene", side_effect=lambda task, seed: nullcontext(Scene(seed))),
            patch("weight_space_decoder.synthetic_rollout.observe", side_effect=observe) as predict,
            patch.object(reinforce, "decode", return_value={"layer": (torch.ones(1, 2), torch.ones(2, 1))}),
        ):
            evidence = reinforce.rollout_pair(
                object(), Swap(), {"destination": "hold", "command": "Hold it."}, [100, 101],
                torch.zeros(2, 1), schema, [], Path(temp), actions_per_observation=10,
                plan_retention=0.75, retain_gripper=True,
            )
        self.assertEqual(predict.call_count, 30)
        for sign in ("plus", "minus"):
            self.assertEqual([trial["seed"] for trial in evidence[sign]["trials"]], [100, 101])
            for trial in evidence[sign]["trials"]:
                self.assertEqual(trial["reward"], 1)
                actions = np.asarray(trial["targets_rad"])
                np.testing.assert_allclose(actions[[0, 50, 100], 0], 0.4)
                np.testing.assert_allclose(actions[[10, 40, 60, 140], 0], 0.5)
                np.testing.assert_allclose(actions[:, 5], 0.1)


class RetentionProvenanceTests(TrainingFixture):
    def setUp(self):
        super().setUp()
        generator.train(self.accepted, self.capabilities, self.vectors, self.parent.parent, [2], 3, "cpu", 17)

    def simulate(self, runner, task, scenes, *, frames, **options):
        self.assertEqual(options, {
            "actions_per_observation": 10, "plan_retention": 0.75, "retain_gripper": True,
        })
        return super().simulate(runner, task, scenes, frames=frames)

    def test_checkpoint_and_receipt_bind_execution_settings(self):
        self.train(1, actions_per_observation=10, plan_retention=0.75, retain_gripper=True)
        state = torch.load(self.output, map_location="cpu", weights_only=True)
        provenance = state["rl_provenance"]
        self.assertEqual(provenance["actions_per_observation"], 10)
        self.assertEqual(provenance["plan_retention"], 0.75)
        self.assertIs(provenance["retain_gripper"], True)
        path = self.output.with_suffix(".rollouts") / "step-000001.json"
        self.assertEqual(json.loads(path.read_text())["provenance"], provenance)
        with self.assertRaisesRegex(ValueError, "different training inputs or settings"):
            self.train(2, actions_per_observation=10, plan_retention=0.5, retain_gripper=True)


if __name__ == "__main__":
    unittest.main()
