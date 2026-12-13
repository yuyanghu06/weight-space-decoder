"""Verify the paired sorting probe without loading a trained model."""

from importlib.util import find_spec
import json
import unittest

import numpy as np

from weight_space_decoder.probe_sort import pairs
from weight_space_decoder.skill_sort import Scene, tasks
from weight_space_decoder.so101 import ASSETS


class SortProbeTests(unittest.TestCase):
    def test_reproducible_balanced_pairs_and_unique_layouts(self):
        catalog = tasks()
        records = pairs()
        self.assertEqual(records, pairs())
        self.assertEqual(len(records), 30)
        seen, unseen = zip(*records, strict=True)
        self.assertTrue(all(task in catalog for task in seen))
        self.assertEqual(len({t["id"] for t in seen}), 30)
        keys = ("start_pan", "goal_pan", "start_radius", "goal_radius")
        self.assertEqual(len({tuple(t[k] for k in keys) for t in unseen}), 30)
        known_colors = {frozenset(t["colors"]) for t in catalog}
        vocabulary = set.union(*(set(colors) for colors in known_colors))
        for task in unseen:
            self.assertEqual(json.loads(json.dumps(task, allow_nan=False)), task)
            self.assertEqual(len(set(task["colors"])), 2)
            self.assertTrue(set(task["colors"]) <= vocabulary)
            self.assertNotIn(frozenset(task["colors"]), known_colors)
        for key in ("start_pan", "goal_pan"):
            self.assertEqual(sum(t[key] > 0 for t in unseen), 15)
        for key in (*keys, "id", "command", "capability_description"):
            values = {t[key] for t in unseen}
            self.assertTrue(values.isdisjoint(t[key] for t in catalog))
            if key not in keys:
                self.assertEqual(len(values), 30)

    def test_text_preserves_color_order_sides_depth_and_spacing(self):
        for old, task in pairs():
            a, b = task["colors"]
            s, o = ("left", "right") if task["start_pan"] < 0 else ("right", "left")
            g, h = ("left", "right") if task["goal_pan"] < 0 else ("right", "left")
            spacing = "close together" if abs(task["start_pan"]) < .20 else "spaced apart"
            span = "closer to the middle" if abs(task["goal_pan"]) < .90 else "wide apart"
            source = "near" if task["start_radius"] < .209 else "far"
            goal = "near" if task["goal_radius"] < .201 else "far"
            description = task["capability_description"]
            self.assertIn(f"starting with the {a} cube on the {s}.", description)
            self.assertIn(f"The cubes are {spacing} on the {source} arc.", description)
            self.assertIn(f"pads sit {span} on the {goal} arc, with {a} on the {g} and {b} on the {h}.", description)
            self.assertEqual(task["command"], f"Move the {a} cube from the {s} to the {a} pad on the {g}, "
                             f"then the {b} cube from the {o} to the {b} pad on the {h}.")
            self.assertNotIn(task["id"], description)
            self.assertGreater(old["start_pan"] * task["start_pan"], 0)
            self.assertGreater(old["goal_pan"] * task["goal_pan"], 0)

    @unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(), "Requires MuJoCo arm")
    def test_expert_can_complete_every_unseen_layout(self):
        motions = set()
        for i, (_, task) in enumerate(pairs()):
            with self.subTest(index=i), Scene(task, 581_000_000 + 1000 * i) as scene:
                self.assertIsNone(scene.renderer)
                trajectory = scene.expert_targets()
                self.assertEqual(trajectory.shape, (300, 6))
                self.assertTrue(np.isfinite(trajectory).all())
                motions.add(trajectory.tobytes())
                for target in trajectory:
                    scene.step(target)
                result = scene.metrics()
                self.assertTrue(result["success"])
                self.assertTrue(result["lifted_in_order"])
                self.assertTrue(all(obj["success"] for obj in result["objects"]))
                self.assertIsNone(scene.renderer)
        self.assertEqual(len(motions), 30)
