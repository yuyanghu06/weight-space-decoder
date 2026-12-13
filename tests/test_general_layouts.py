"""Check independent randomized layouts, their labels and the physical reference motions."""

import json
import unittest
from importlib.util import find_spec
from itertools import combinations, permutations
from math import cos, dist, radians, sin

import numpy as np

from weight_space_decoder.general_layouts import GROUPS, scene, seed_for, task_for
from weight_space_decoder.so101 import ASSETS, LIMITS
from weight_space_decoder.synthetic_scene import COLORS

SPLITS = ("train", "guard", "test")
ORIGINAL = {
    "hold": ("grasp", {"hold"}),
    "bowl": ("place-in-container", {"bowl"}),
    "target": ("place-on-target", {"target"}),
    "box": ("color-to-box", {"box"}),
    "food": ("food-and-drink", {"plate"}),
    "screwdriver": ("tool-use", {"box", "mat"}),
}


class GeneralLayoutTests(unittest.TestCase):
    def test_splits_cover_each_family_without_reusing_seeds_or_positions(self):
        self.assertEqual(
            GROUPS,
            (
                "ball",
                "sort",
                "sort_three",
                "push",
                "pull",
                "stack",
                "rotate",
                "drawer",
                "tool",
                *ORIGINAL,
            ),
        )
        ids, seeds, positions = set(), set(), set()
        for group in GROUPS:
            for split in SPLITS:
                tables, destinations = set(), set()
                for i in range(128):
                    task = task_for(group, split, i)
                    self.assertEqual(
                        json.loads(json.dumps(task, allow_nan=False)),
                        task_for(group, split, i),
                    )
                    self.assertEqual((task["family"], task["split"]), (group, split))
                    self.assertEqual(task["task_id"], task["id"])
                    self.assertNotIn("scene_id", task)
                    if group in ORIGINAL:
                        self.assertNotIn("behavior", task)
                        self.assertEqual(task["group"], ORIGINAL[group][0])
                        destinations.add(task["destination"])
                    else:
                        self.assertEqual(task["behavior"], group)
                    seed = seed_for(group, split, i)
                    self.assertGreaterEqual(seed, 1_100_000_000)
                    tables.add(task["table"])
                    ids.add(task["id"])
                    seeds.add(seed)
                    pose = {
                        k: task[k]
                        for k in (
                            "start_xy",
                            "start_pan",
                            "start_radius",
                            "pan",
                            "radius",
                            "goal_pan",
                            "goal_radius",
                        )
                        if k in task
                    }
                    self.assertTrue(pose)
                    positions.add(json.dumps(pose))
                self.assertEqual(tables, {"plain", "checker"})
                if group in ORIGINAL:
                    self.assertEqual(destinations, ORIGINAL[group][1])
        for values in ids, seeds, positions:
            self.assertEqual(len(values), len(GROUPS) * len(SPLITS) * 128)

    def test_independent_color_matches_and_pad_clearance(self):
        for group, count in (("sort", 2), ("sort_three", 3)):
            orders = set()
            for i in range(512):
                task = task_for(group, "test", i)
                self.assertEqual(len(set(task["colors"])), count)
                if count == 2:
                    start, goal = task["start_pan"], task["goal_pan"]
                    starts = [0.08 + start, 0.08 - start]
                    pans = [goal, -goal]
                    radii = [task["goal_radius"], task["goal_radius"] + 0.009]
                else:
                    starts = task["start_pan"]
                    pans, radii = task["goal_pan"], task["goal_radius"]
                # For each cube from left to right, record its pad's rank.
                orders.add(
                    tuple(
                        sorted(pans).index(pans[j])
                        for j in sorted(range(count), key=starts.__getitem__)
                    )
                )
                pads = [
                    (r * cos(a), -r * sin(a)) for a, r in zip(pans, radii, strict=True)
                ]
                for a, b in combinations(pads, 2):
                    self.assertGreater(max(abs(a[0] - b[0]), abs(a[1] - b[1])), 0.092)
            self.assertEqual(orders, set(permutations(range(count))))

    def test_continuous_pushes_and_independent_support_depth(self):
        for group in ("push", "ball"):
            pushes = [task_for(group, "guard", i) for i in range(128)]
            self.assertEqual(len({task["angle"] for task in pushes}), 128)
            for task in pushes:
                self.assertTrue(29 <= abs(task["angle"]) <= 114)
                if group == "ball":
                    self.assertEqual(
                        task["side"], "left" if task["angle"] > 0 else "right"
                    )
                    self.assertEqual(task["target_color"], task["destination_color"])
                    self.assertAlmostEqual(
                        dist(task["goal_xy"], task["start_xy"]), task["travel"]
                    )
                    theta = radians(task["angle"])
                    x, y = task["start_xy"]
                    self.assertEqual(
                        task["goal_xy"],
                        [
                            x + task["travel"] * cos(theta),
                            y + task["travel"] * sin(theta),
                        ],
                    )
        stacks = [task_for("stack", "train", i) for i in range(128)]
        self.assertEqual(
            {(t["base_height"], t["goal_radius"] > 0.205) for t in stacks},
            {(0.026, False), (0.026, True), (0.038, False), (0.038, True)},
        )

    @unittest.skipUnless(
        find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
        "Needs MuJoCo and the pinned SO-101 model",
    )
    def test_reference_motions_reach_each_layout_and_complete_a_sample(self):
        lo, hi = np.asarray(LIMITS).T
        for group in GROUPS:
            for i, split in enumerate(SPLITS):
                task = task_for(group, split, i)
                with (
                    self.subTest(group=group, split=split),
                    scene(task, seed_for(group, split, i)) as sim,
                ):
                    path = np.array(list(sim.expert_targets()))
                    self.assertEqual(
                        path.shape, (150 * len(task.get("colors", [None])), 6)
                    )
                    self.assertTrue(((lo <= path) & (path <= hi)).all())
                    for j, color in enumerate(task.get("colors", [])):
                        for name in (f"cube_{j}", f"pad_{j}"):
                            geom = sim.model.body(name).geomadr[0]
                            np.testing.assert_allclose(
                                sim.model.geom_rgba[geom, :3], COLORS[color]
                            )
                    if split == "guard":
                        self.assertFalse(sim.metrics()["success"])
                        for angles in path:
                            sim.step(angles)
                        self.assertTrue(sim.metrics()["success"])
