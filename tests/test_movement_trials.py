"""Check paired movement rollouts, real observations and signed progress rewards."""

from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import generated_movement, movement_trials
from weight_space_decoder.generated_movement import flatten, shapes
from weight_space_decoder.movement_trials import HIGH, LOW, _score, evaluate_group, trial
from weight_space_decoder.so101 import ASSETS, HOME
from weight_space_decoder.synthetic_scene import SyntheticScene


class MovementRewardTests(unittest.TestCase):
    def test_feedback_reads_step_88_clips_both_plans_and_holds_the_corrected_pose(self):
        tensors = {k: torch.zeros(s) for k, s in shapes(True).items()}
        tensors["feedback.bias"].fill_(.2)
        flat = flatten(tensors)
        path = np.zeros((150, 6))
        path[12, 2] = path[107, 3] = 5.
        path[110, 0] = HIGH[0] - .1
        bounded = np.clip(path, LOW, HIGH)
        commands = []
        measured = np.full(6, .12)
        first = np.zeros((256, 256, 3), dtype=np.uint8)
        second = np.full_like(first, 88)
        with (
            patch.object(movement_trials, "SyntheticScene") as scene,
            patch.object(movement_trials, "plan", return_value=path),
            patch.object(generated_movement, "adjust", wraps=generated_movement.adjust) as adjust,
        ):
            sim = scene.return_value.__enter__.return_value
            sim.kind, sim.touched, sim.state = "hold", False, np.zeros(6)
            sim.metrics.return_value = self.stationary
            sim.wrist_image.side_effect = [first, second, first]

            def step(angles):
                commands.append(angles.copy())
                if len(commands) == 88:
                    sim.state = measured

            sim.step.side_effect = step
            result = trial({}, 17, flat, frames=450)
            adjust.assert_called_once()
            weights, before, state, image = adjust.call_args.args
            torch.testing.assert_close(weights, flat)
            np.testing.assert_array_equal(before, bounded)
            self.assertIs(state, measured)
            self.assertIs(image, second)
            self.assertEqual(sim.wrist_image.call_count, 2)
            self.assertEqual(result["clipped"], 3)
            self.assertEqual(len(commands), 450)
            np.testing.assert_array_equal(commands[:88], bounded[:88])
            self.assertAlmostEqual(commands[100][0], .2)
            self.assertEqual(commands[110][0], HIGH[0])
            self.assertAlmostEqual(commands[149][0], .2)
            np.testing.assert_array_equal(commands[150:], np.repeat([commands[149]], 300, axis=0))
            trial({}, 17, flat, frames=88)
            self.assertEqual(sim.wrist_image.call_count, 3)
            adjust.assert_called_once()

    def setUp(self):
        self.stationary = dict(
            start_xyz_m=[.25, 0, .014], object_xyz_m=[.25, 0, .014], goal_xy_m=[.25, .1],
            both_jaws_contact=False, peak_lift_m=0., grasped_lift_3cm=False,
            settled_seconds=0., hold_seconds=0., success=False,
        )

    def test_strict_penalty_and_continuous_placement_progress(self):
        contact = dict(self.stationary, both_jaws_contact=True)
        lift = dict(contact, peak_lift_m=.03, grasped_lift_3cm=True)
        partial = dict(lift, object_xyz_m=[.25, .089, .017])
        closer = dict(partial, object_xyz_m=[.25, .09, .017])
        near = dict(closer, settled_seconds=.29)
        rewards = [_score(self.stationary, False, False)[1]]
        for metrics in (self.stationary, contact, lift, partial, closer, near):
            reward = _score(metrics, False, True)[1]
            self.assertLess(rewards[-1], reward)
            self.assertLess(reward, 0)
            rewards.append(reward)
        distance, reward = _score(dict(near, settled_seconds=.3, success=True), False, True)
        self.assertAlmostEqual(distance, .01)
        self.assertGreater(reward, 0)

    def test_hold_uses_original_position_and_requires_sustained_lift(self):
        dropped = dict(self.stationary, both_jaws_contact=True, peak_lift_m=.06, grasped_lift_3cm=True)
        lifted = dict(dropped, object_xyz_m=[.25, .01, .055])
        held = dict(lifted, hold_seconds=.99)
        distance, reward = _score(held, True, True)
        self.assertAlmostEqual(distance, .01)
        self.assertLess(_score(dropped, True, True)[1], _score(lifted, True, True)[1])
        self.assertLess(_score(lifted, True, True)[1], reward)
        self.assertLess(reward, 0)
        self.assertGreater(_score(dict(held, hold_seconds=1, success=True), True, True)[1], 0)


@unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(), "Requires the pinned MuJoCo arm")
class MovementTrialTests(unittest.TestCase):
    def test_mixed_widths_share_start_and_take_independent_feedback_views(self):
        task = dict(color="pink", object="ball", destination="hold", start_pan=.04, pan=0., table="plain")
        weights = {k: torch.ones(s) if k.endswith("scale") else torch.zeros(s) for k, s in shapes().items()}
        weights["pickup.y_mean"][:] = torch.tensor(HOME)
        weights["transfer.mean"][:] = torch.tensor(HOME).repeat(88)
        original = flatten(weights)
        weights.update({"feedback.weight": torch.zeros(775), "feedback.bias": torch.tensor([.2])})
        feedback = flatten(weights)
        frames = []
        render = SyntheticScene.wrist_image

        def record(sim):
            frames.append(sim.frames)
            return render(sim)

        with patch.object(SyntheticScene, "wrist_image", record):
            first, second, third, fourth = evaluate_group(task, 71, [original, feedback, original, feedback])
        self.assertEqual(frames, [0, 88, 88])
        self.assertEqual(first, third)
        self.assertEqual(second, fourth)
        self.assertEqual(first["start_xyz_m"], second["start_xyz_m"])
        self.assertEqual(first["goal_xy_m"], second["goal_xy_m"])
        self.assertEqual(second, trial(task, 71, feedback))

    def test_one_view_per_group_independent_physics_and_limits(self):
        task = dict(color="red", object="cube", destination="box", destination_color="gray",
                    start_pan=.03, pan=-.72, table="checker")
        tensors = {k: torch.ones(s) if k.endswith("scale") else torch.zeros(s) for k, s in shapes().items()}
        tensors["pickup.y_mean"][:] = torch.tensor(HOME)
        tensors["transfer.mean"][:] = torch.tensor(HOME).repeat(88)
        stationary = flatten(tensors)
        tensors["pickup.y_mean"][0, 0] = 2.
        tensors["transfer.mean"][-1] = 2.
        moving = flatten(tensors)
        batch = torch.stack([stationary, moving, stationary])
        with patch.object(SyntheticScene, "wrist_image", autospec=True, side_effect=SyntheticScene.wrist_image) as render:
            first, second, third = evaluate_group(task, 89, batch)
            render.assert_called_once()
        self.assertEqual(first, third)
        self.assertEqual(first, trial(task, 89, stationary))
        self.assertEqual(first["frames"], 150)
        self.assertFalse(first["success"])
        self.assertLess(first["reward"], 0.)
        self.assertEqual(first["clipped"], 0)
        self.assertEqual(second["clipped"], 2)
        self.assertEqual(second["start_xyz_m"], first["start_xyz_m"])
        self.assertEqual(second["goal_xy_m"], first["goal_xy_m"])
        self.assertEqual(trial(task, 89, moving, frames=10)["clipped"], 1)
        self.assertEqual(trial(task, 89, moving, frames=152)["clipped"], 4)
        json.dumps([first, second, third], allow_nan=False)
