from contextlib import nullcontext
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import grasp_blend, synthetic_rollout as rollout


class Scene:
    def __init__(self, seed=19):
        self.reset_episode(seed)

    def reset_episode(self, seed):
        self.seed = seed
        self.frame = 0
        self.state = np.zeros(6)
        self.object_xyz = np.zeros(3)

    def wrist_image(self):
        return np.full((2, 2, 3), self.frame, dtype=np.uint8)

    def step(self, action):
        self.frame += 1
        self.state = action.copy()

    def metrics(self):
        return {"frames": self.frame, "success": False, "goal_xy_m": [0, 0]}


class AlignedRefreshTests(unittest.TestCase):
    def record(self, **options):
        def observe(runner, command, states, wrist, noise):
            frame = wrist[0, 0, 0, 0].item()
            rows = torch.arange(50)
            prediction = torch.zeros(1, len(rollout.DRAW_SEEDS), 50, 6)
            prediction[..., 0] = frame / 200 + rows / 100
            prediction[..., 5] = frame / 1000 + rows / 500
            return None, prediction

        with patch.object(rollout, "observe", side_effect=observe):
            return rollout.play(None, {"command": "Lift."}, [Scene()], frames=67, **options)[0]

    def test_selects_elapsed_slice_of_fresh_prediction_and_wraps_at_next_anchor(self):
        fresh = self.record(actions_per_observation=10)
        aligned = self.record(actions_per_observation=10, aligned_refresh=True)
        self.assertEqual(aligned["metrics"]["frames"], 67)
        self.assertEqual(aligned["targets_rad"][:10], fresh["targets_rad"][:10])
        self.assertAlmostEqual(fresh["targets_rad"][20][0], .10, delta=1e-7)
        self.assertAlmostEqual(aligned["targets_rad"][20][0], .30, delta=1e-7)
        self.assertAlmostEqual(aligned["targets_rad"][29][0], .39, delta=1e-7)
        self.assertAlmostEqual(aligned["targets_rad"][50][0], .25, delta=1e-7)
        self.assertAlmostEqual(aligned["targets_rad"][66][0], .46, delta=1e-7)

    def test_blends_matching_rows_and_preserves_anchor_gripper(self):
        aligned = self.record(actions_per_observation=10, aligned_refresh=True,
                              plan_retention=.25, retain_gripper=True)
        self.assertAlmostEqual(aligned["targets_rad"][22][0], .25 * .22 + .75 * .32, delta=1e-7)
        self.assertAlmostEqual(aligned["targets_rad"][22][5], .044, delta=1e-7)
        old = self.record(actions_per_observation=50)
        original = self.record(actions_per_observation=10, aligned_refresh=True,
                               plan_retention=1, retain_gripper=True)
        self.assertEqual(old, original)
        with self.assertRaisesRegex(ValueError, "Aligned refresh requires a 10-action"):
            self.record(actions_per_observation=5, aligned_refresh=True)

    def test_paired_runner_passes_aligned_option(self):
        def play(runner, task, scenes, **options):
            self.assertIs(options["aligned_refresh"], True)
            self.assertEqual(options["actions_per_observation"], 10)
            return [dict(seed=scene.seed, initial_rad=[0] * 6, states_rad=[[0] * 6] * 150,
                         targets_rad=[[0] * 6] * 150, object_xyz=[[0] * 3] * 150,
                         metrics=dict(frames=150, success=False, goal_xy_m=[0, 0]),
                         clipped_joint_values=0) for scene in scenes]

        with (patch.object(grasp_blend, "GraspFocusScene", side_effect=lambda t, s: nullcontext(Scene(s))),
              patch.object(grasp_blend, "play", side_effect=play)):
            rows = grasp_blend.compare(None, {"id": "tile"}, [1, 2], [0, .5], True, aligned_refresh=True)
        self.assertEqual([row["trials"] for row in rows], [2, 2])


if __name__ == "__main__":
    unittest.main()
