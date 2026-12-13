"""Check the stack comparison without loading any model or rendering an image."""

from collections import Counter
from importlib.util import find_spec
import unittest

import numpy as np

from weight_space_decoder.probe_stack import pairs
from weight_space_decoder.skill_stack import Scene, tasks
from weight_space_decoder.so101 import ASSETS


def geometry(t):
    return tuple(t[k] for k in ("object", "start_pan", "start_radius", "pan", "goal_radius", "base_height"))


class StackProbeTests(unittest.TestCase):
    def test_reproducible_balanced_sample_and_new_layouts(self):
        sample = pairs()
        self.assertEqual(sample, pairs())
        self.assertEqual(len(sample), 30)
        self.assertEqual(Counter(t["object"] for t, _ in sample), {"cube": 15, "block": 15})
        self.assertEqual(Counter(t["base_height"] for t, _ in sample), {.026: 15, .038: 15})
        catalog = tasks()
        layouts = {geometry(t) for t in catalog}
        all_tasks = [task for pair in sample for task in pair]
        self.assertEqual(len({geometry(t) for t in all_tasks}), 60)
        for key in ("id", "command", "capability_description"):
            self.assertEqual(len({t[key] for t in all_tasks}), 60)
        for seen, unseen in sample:
            self.assertIn(seen, catalog)
            self.assertNotIn(geometry(unseen), layouts)
            self.assertEqual({k for k in seen if seen[k] != unseen[k]},
                             {"id", "command", "capability_description", "goal_radius"})
            self.assertEqual({seen["goal_radius"], unseen["goal_radius"]}, {.194, .223})
            for key in ("command", "capability_description"):
                self.assertIn(seen[key].removesuffix("."), unseen[key])
                depth = "close to the arm" if unseen["goal_radius"] == .194 else "farther out from the arm"
                self.assertIn(depth, unseen[key])
                self.assertNotRegex(unseen[key], r"\d|radian|angle|joint|stack-")

    @unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
                         "Requires local MuJoCo and SO-101 assets")
    def test_all_stacks_are_reachable_with_matching_starts(self):
        actions = set()
        for index, pair in enumerate(pairs()):
            seed = 582_000_000 + 1000 * index
            plans, goals = [], []
            for task in pair:
                with Scene(task, seed) as scene:
                    goals.append(scene.goal_xy)
                    plan = scene.expert_targets().astype(np.float32)
                    plans.append(plan)
                    actions.add(plan.tobytes())
                    for step in plan:
                        scene.step(step)
                    self.assertIsNone(scene.renderer)
                    self.assertTrue(scene.metrics()["success"], task["id"])
            self.assertAlmostEqual(np.linalg.norm(goals[0] - goals[1]), .029)
            np.testing.assert_array_equal(plans[0][:62], plans[1][:62])
            self.assertFalse(np.array_equal(plans[0][62:], plans[1][62:]))
        self.assertEqual(len(actions), 60)
