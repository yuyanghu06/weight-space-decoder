import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import synthetic_rollout as rollout


class Scene:
    def __init__(self, seed):
        self.seed = seed
        self.frame = 0
        self.state = np.zeros(6)
        self.object_xyz = np.zeros(3)

    def wrist_image(self):
        return np.full((2, 2, 3), self.frame, dtype=np.uint8)

    def step(self, actions):
        self.state = actions.copy()
        self.frame += 1

    def metrics(self):
        return {"frames": self.frame}


class GraspRefreshTests(unittest.TestCase):
    def record(self, actions_per_observation=None, *, frames=150, **options):
        calls = {}

        def observe(_, command, states, wrists, noise):
            self.assertEqual(command, "Move the object.")
            frame = wrists[0, 0, 0, 0].item()
            self.assertEqual(wrists[:, 0, 0, 0].tolist(), [frame, frame])
            self.assertNotIn(frame, calls)
            torch.testing.assert_close(noise[0], noise[1])
            calls[frame] = (states.clone(), noise.clone())
            predictions = torch.zeros(2, len(rollout.DRAW_SEEDS), 50, 6)
            predictions[:, :, :, 0] = (frame + 1) / 100
            predictions[:, :, 10:, 1] = 10
            predictions[:, :, :, 2] = torch.arange(50) / 100
            predictions[:, :, :, 5] = frame / 200 + torch.arange(50) / 500
            return None, predictions

        if actions_per_observation is not None:
            options["actions_per_observation"] = actions_per_observation
        with patch.object(rollout, "observe", side_effect=observe):
            records = rollout.play(None, {"command": "Move the object."}, [Scene(101), Scene(102)],
                                   frames=frames, **options)
        return calls, records

    def test_ten_actions_refresh_camera_and_joints_without_changing_shared_draws(self):
        original, original_records = self.record()
        refresh, refresh_records = self.record(10)
        _, explicit_default = self.record(50)
        self.assertEqual(original_records, explicit_default)
        self.assertEqual(list(original), [0, 50, 100])
        self.assertEqual(list(refresh), list(range(0, 150, 10)))
        self.assertEqual([record["seed"] for record in refresh_records], [101, 102])
        self.assertEqual(refresh_records[0]["initial_rad"], original_records[0]["initial_rad"])
        for frame in original:
            self.assertTrue(torch.equal(original[frame][1], refresh[frame][1]))
        for frame in range(10, 150, 10):
            torch.testing.assert_close(refresh[frame][0][:, 0], torch.full((2,), (frame - 9) / 100))
        self.assertFalse(torch.equal(refresh[10][1], refresh[20][1]))
        self.assertEqual(original_records[0]["clipped_joint_values"], 3 * 40)
        for item in refresh_records:
            self.assertEqual((item["clipped_joint_values"], item["metrics"]["frames"]), (0, 150))
            self.assertEqual([len(item[key]) for key in ("targets_rad", "states_rad", "object_xyz")], [150] * 3)

    def test_partial_final_observation_and_reproducible_extra_draws(self):
        first, records = self.record(10, frames=23)
        second, _ = self.record(5, frames=23)
        self.assertEqual(list(first), [0, 10, 20])
        for frame, (_, noise) in first.items():
            self.assertTrue(torch.equal(noise, second[frame][1]))
        self.assertEqual(records[0]["metrics"]["frames"], 23)
        self.assertEqual(len(records[0]["targets_rad"]), 23)
        self.assertAlmostEqual(records[0]["targets_rad"][-1][0], .21)

    def test_rejects_invalid_refresh_interval_before_asking_policy(self):
        for interval in (0, 51, 3.5, True):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, "Actions per observation"):
                rollout.play(None, {}, [], actions_per_observation=interval)

    def test_retention_extremes_match_original_and_refreshed_rollouts(self):
        old_calls, old = self.record(50)
        retained_calls, retained = self.record(10, plan_retention=1, retain_gripper=True)
        self.assertEqual(old, retained)
        self.assertEqual(list(old_calls), list(retained_calls))
        _, refreshed = self.record(10)
        _, zero = self.record(10, plan_retention=0, retain_gripper=False)
        self.assertEqual(refreshed, zero)

    def test_blend_uses_matching_anchor_time_and_only_the_fresh_prefix(self):
        _, blended = self.record(10, frames=67, plan_retention=.25)
        _, retained_jaw = self.record(10, frames=67, plan_retention=.25, retain_gripper=True)
        _, jaw_only = self.record(10, frames=67, retain_gripper=True)
        mixed = np.asarray(blended[0]["targets_rad"])
        jaws = np.asarray(retained_jaw[0]["targets_rad"])
        self.assertEqual(len(mixed), 67)
        for frame in (12, 62):
            with self.subTest(frame=frame):
                base = frame // 50 * 50
                self.assertAlmostEqual(mixed[frame, 0], .25 * (base + 1) / 100 + .75 * (base + 11) / 100,
                                       delta=1e-7)
                self.assertAlmostEqual(mixed[frame, 2], .25 * .12 + .75 * .02)
                self.assertAlmostEqual(jaws[frame, 5], base / 200 + .024)
                self.assertAlmostEqual(jaw_only[0]["targets_rad"][frame][0], (base + 11) / 100, delta=1e-7)
                self.assertAlmostEqual(jaw_only[0]["targets_rad"][frame][5], base / 200 + .024)
        np.testing.assert_array_equal(mixed[:, :-1], jaws[:, :-1])
        self.assertAlmostEqual(mixed[50, 2], 0)

    def test_rejects_retention_outside_the_ten_action_experiment(self):
        for option in ({"plan_retention": -.1}, {"plan_retention": float("nan")},
                       {"plan_retention": 1.1}):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "between 0 and 1"):
                self.record(10, **option)
        with self.assertRaisesRegex(ValueError, "requires a 10-action"):
            self.record(50, retain_gripper=True)


if __name__ == "__main__":
    unittest.main()
