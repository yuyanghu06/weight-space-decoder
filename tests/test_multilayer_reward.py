"""Check strict and graded rewards against measured tabletop physics."""

import importlib.util
import unittest

import numpy as np

from weight_space_decoder.multilayer_reward import reward
from weight_space_decoder.so101 import ASSETS
from weight_space_decoder.synthetic_scene import SyntheticScene


LAYOUTS = (
    ("place-in-container", "cube", "bowl"),
    ("place-on-target", "block", "target"),
    ("color-to-box", "cube", "box"),
    ("food-and-drink", "bread", "plate"),
    ("tool-use", "screwdriver", "mat"),
    ("grasp", "toy", "hold"),
)


def task(group, shape, destination):
    return {
        "group": group,
        "color": "red",
        "object": shape,
        "destination": destination,
        "destination_color": "blue",
        "table": "checker",
        "start_pan": 0.03,
        "pan": 0.75 if destination != "hold" else 0,
    }


class RewardTests(unittest.TestCase):
    def test_placements_reward_progress_only_if_object_moves(self):
        layout = task("place-in-container", "cube", "bowl")
        failed = {
            "frames": 150,
            "success": False,
            "start_xyz_m": [0.25, 0.0, 0.014],
            "object_xyz_m": [0.25, 0.0, 0.014],
            "goal_xy_m": [0.25, 0.10],
            "peak_lift_m": 0.0,
            "both_jaws_contact": False,
            "grasped_lift_3cm": False,
            "settled_seconds": 0.0,
        }
        pushed = dict(failed, object_xyz_m=[0.25, 0.09, 0.014])
        carried = dict(pushed, peak_lift_m=0.04, both_jaws_contact=True, grasped_lift_3cm=True)
        impact = dict(failed, object_xyz_m=[0.25, 0.10, 0.017], peak_lift_m=0.05)
        lift = dict(failed, peak_lift_m=0.03, both_jaws_contact=True, grasped_lift_3cm=True)
        almost = dict(carried, object_xyz_m=[0.25, 0.10, 0.017], settled_seconds=0.29)
        self.assertEqual(reward(layout, failed), -1.0)
        self.assertLess(reward(layout, failed), reward(layout, pushed))
        self.assertLess(reward(layout, pushed), reward(layout, carried))
        self.assertGreater(reward(layout, impact), reward(layout, failed))
        self.assertEqual(reward(layout, impact), reward(layout, dict(impact, peak_lift_m=0.0)))
        self.assertLess(reward(layout, impact), reward(layout, lift))
        self.assertLess(reward(layout, carried), reward(layout, almost))
        self.assertLessEqual(reward(layout, almost), -0.1)
        self.assertEqual(reward(layout, dict(almost, success=True)), 1.0)

    def test_hold_uses_pickup_position_and_time(self):
        layout = task("grasp", "toy", "hold")
        base = {
            "frames": 150,
            "success": False,
            "start_xyz_m": [0.25, 0.0, 0.013],
            "object_xyz_m": [0.25, 0.0, 0.013],
            "peak_lift_m": 0.05,
            "both_jaws_contact": True,
            "hold_seconds": 0.0,
        }
        afar = dict(base, object_xyz_m=[0.35, 0.05, 0.06], hold_seconds=0.5)
        nearby = dict(afar, object_xyz_m=[0.25, 0.0, 0.06])
        bounce = dict(base, both_jaws_contact=False, object_xyz_m=[0.25, 0.0, 0.06])
        self.assertEqual(reward(layout, bounce), -1.0)
        self.assertLess(reward(layout, base), reward(layout, afar))
        self.assertLess(reward(layout, afar), reward(layout, nearby))
        self.assertLessEqual(reward(layout, nearby), -0.1)
        with self.assertRaisesRegex(ValueError, "150 simulation actions"):
            reward(layout, dict(nearby, frames=149))

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs the pinned MuJoCo arm",
    )
    def test_real_success_and_failure_for_every_family(self):
        for group, shape, destination in LAYOUTS:
            with self.subTest(group=group):
                layout = task(group, shape, destination)
                with SyntheticScene(layout, seed=1) as scene:
                    actions = list(scene.expert_targets())
                    stationary = np.array(scene.state)
                    for _ in actions:
                        scene.step(stationary)
                    failed = scene.metrics()
                    self.assertFalse(failed["success"])
                    self.assertGreaterEqual(reward(layout, failed), -1.0)
                    self.assertLessEqual(reward(layout, failed), -0.1)
                    scene.reset_episode(1)
                    # Let the object lift, then stop transport or open the jaws.
                    lift_step = 62
                    unfinished = actions[lift_step - 1].copy()
                    if destination == "hold":
                        unfinished[5] = 0.56
                    for action in actions[:lift_step] + [unfinished] * (len(actions) - lift_step):
                        scene.step(action)
                    partial = scene.metrics()
                    self.assertFalse(partial["success"])
                    self.assertLess(reward(layout, failed), reward(layout, partial))
                    self.assertLessEqual(reward(layout, partial), -0.1)
                    scene.reset_episode(1)
                    for action in actions:
                        scene.step(action)
                    succeeded = scene.metrics()
                    self.assertTrue(succeeded["success"])
                    self.assertEqual(reward(layout, succeeded), 1.0)


if __name__ == "__main__":
    unittest.main()
