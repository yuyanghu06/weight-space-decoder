"""Test the optional grasp loss and reward without running a learned policy."""

from contextlib import nullcontext
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import multilayer_reinforce as rl
from weight_space_decoder.adapters import AdapterSchema, LayerSpec
from weight_space_decoder.grasp_objective import GraspFocusScene, grasp_mse, grasp_reward
from weight_space_decoder.multilayer_reward import reward
from weight_space_decoder.so101 import ASSETS
from weight_space_decoder.synthetic_scene import SyntheticScene
from weight_space_decoder.synthetic_tasks import tasks


def missed(**changes):
    return dict({
        "frames": 150, "success": False, "object_xyz_m": [0.0, 0.0, 0.0],
        "start_xyz_m": [0.0, 0.0, 0.0], "goal_xy_m": [0.1, 0.1],
        "both_jaws_contact": False, "grasped_lift_3cm": False,
        "peak_lift_m": 0.0, "hold_seconds": 0.0, "settled_seconds": 0.0,
        "reach_alignment_m": None, "close_alignment_m": None,
    }, **changes)


class GraspObjectiveTests(unittest.TestCase):
    def test_no_focus_matches_unweighted_loss_and_ignores_unplayed_actions(self):
        predicted = torch.arange(300, dtype=torch.float32).reshape(1, 50, 6)
        expected = torch.ones((1, 50, 6))
        self.assertTrue(torch.equal(
            grasp_mse(predicted, expected, [0]), (predicted - expected).square().mean()
        ))
        self.assertTrue(torch.equal(
            grasp_mse(predicted, expected[:, :10], [0], actions_per_observation=10),
            (predicted[:, :10] - expected[:, :10]).square().mean(),
        ))

    def test_focus_weights_close_and_recovery_labels_at_their_actual_frames(self):
        predicted = torch.ones((5, 10, 6), requires_grad=True)
        expected = torch.zeros_like(predicted)
        grasp_mse(
            predicted, expected, [3, 4, 19, 22, 23], focus=2,
            actions_per_observation=10, recovery=[False, False, True, True, True],
        ).backward()
        grad = predicted.grad
        # 32 to 43 is the ordinary closure. 72 to 83 is the recovery closure.
        for row in (0, 3):
            self.assertAlmostEqual((grad[row, 2, 5] / grad[row, 1, 5]).item(), 4.0)
            self.assertAlmostEqual((grad[row, 2, 0] / grad[row, 1, 5]).item(), 2.0)
        for row in (1, 4):
            self.assertAlmostEqual((grad[row, 3, 5] / grad[row, 4, 5]).item(), 4.0)
            self.assertAlmostEqual((grad[row, 3, 0] / grad[row, 4, 0]).item(), 2.0)
        # The intentionally wrong recovery approach is not amplified.
        torch.testing.assert_close(grad[2, :, 0], grad[2, :, 5])
        self.assertTrue((grad[1, 4:, :] > 0).all())

    def test_reach_close_lift_and_completion_receive_increasing_rewards(self):
        for destination in ("hold", "box"):
            with self.subTest(destination=destination):
                task = {"destination": destination}
                ratings = [
                    grasp_reward(task, missed()),
                    grasp_reward(task, missed(reach_alignment_m=0.015)),
                    grasp_reward(task, missed(reach_alignment_m=0.015, close_alignment_m=0.005)),
                    grasp_reward(task, missed(
                        reach_alignment_m=0.015, close_alignment_m=0.005,
                        both_jaws_contact=True, grasped_lift_3cm=True, peak_lift_m=0.04,
                    )),
                ]
                self.assertEqual(ratings[0], -1.0)
                self.assertTrue(all(-1.0 <= value <= -0.1 for value in ratings))
                self.assertTrue(all(a < b for a, b in zip(ratings, ratings[1:])))
                self.assertEqual(grasp_reward(task, missed(success=True)), 1.0)
                self.assertEqual(reward(task, missed()), -1.0)

    def test_focused_reinforcement_requests_fresh_images_and_saves_negative_failures(self):
        schema = AdapterSchema("fixture", "revision", (LayerSpec("layer", 2, 2, 1),))

        class Scene:
            def __init__(self, seed):
                self.seed = seed

            def reset_episode(self, seed):
                self.seed = seed

        class Swap:
            def load(self, path):
                pass

            def restore(self):
                pass

        def play(runner, task, scenes, *, frames, actions_per_observation):
            self.assertEqual((frames, actions_per_observation), (150, 10))
            return [
                dict(
                    seed=scene.seed, metrics=missed(reach_alignment_m=0.01, close_alignment_m=0.005),
                    clipped_joint_values=0, states_rad=[[0] * 6] * frames,
                    targets_rad=[[0] * 6] * frames, object_xyz=[[0] * 3] * frames,
                )
                for scene in scenes
            ]

        with (
            TemporaryDirectory() as tmp,
            patch.object(rl, "GraspFocusScene", side_effect=lambda task, seed: nullcontext(Scene(seed))),
            patch.object(rl, "play", side_effect=play) as simulate,
            patch.object(rl, "decode", return_value={"layer": (torch.ones(1, 2), torch.ones(2, 1))}),
        ):
            results = rl.rollout_pair(
                object(), Swap(), {"destination": "hold"}, [31, 32],
                torch.zeros(2, 1), schema, [], Path(tmp),
                grasp_focus=True, actions_per_observation=10,
            )
        self.assertEqual(simulate.call_count, 2)
        for sign in ("plus", "minus"):
            self.assertEqual([row["seed"] for row in results[sign]["trials"]], [31, 32])
            self.assertTrue(all(-1 < row["reward"] < 0 for row in results[sign]["trials"]))

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs local MuJoCo and pinned SO-101 assets",
    )
    def test_tracking_adds_measurements_without_changing_physics(self):
        task = tasks()[0]
        with SyntheticScene(task, 1) as original, GraspFocusScene(task, 1) as measured:
            for action in original.expert_targets():
                original.step(action)
                measured.step(action)
            before = original.metrics()
            after = measured.metrics()
            self.assertEqual(before, {name: after[name] for name in before})
            self.assertLess(after["reach_alignment_m"], 0.01)
            self.assertLess(after["close_alignment_m"], 0.01)
            measured.reset_episode(1)
            self.assertIsNone(measured.metrics()["close_alignment_m"])


if __name__ == "__main__":
    unittest.main()
