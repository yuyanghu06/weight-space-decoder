"""Check the overhead camera and the physical conditions for a successful sort."""

import json
import unittest
from importlib.util import find_spec

import numpy as np

from weight_space_decoder import skill_sort
from weight_space_decoder.so101 import ASSETS, HOME
from weight_space_decoder.sorting_layouts import layout
from weight_space_decoder.sorting_motor import _demonstration
from weight_space_decoder.sorting_physics import FLOOR, RIM, Scene


def _move(sim, solver, item, box):
    # Use known coordinates only for a scripted positive or negative control.
    commands = _demonstration(solver, np.array(item["xy"]), np.array(box["xy"]), sim.state)
    for command in commands:
        sim.step(command)


@unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
                     "Needs MuJoCo and the pinned SO-101 model")
class SortingPhysicsTests(unittest.TestCase):
    def test_three_reverse_order_placements_and_removing_a_placed_object(self):
        task = layout("pilot", 0)
        with Scene(task) as sim, skill_sort.Scene(skill_sort.tasks()[0], 17) as solver:
            initial = sim.metrics()
            self.assertEqual(initial["total"], 3)
            self.assertFalse(initial["success"])
            for count, item in enumerate(reversed(task["items"]), 1):
                box = next(b for b in task["boxes"] if b["rgb"] == item["rgb"])
                _move(sim, solver, item, box)
                result = sim.metrics()
                self.assertEqual(result["placed"], count)
                self.assertEqual(result["lifted"], count)
                self.assertEqual(result["wrong"], 0)
                self.assertIs(result["success"], count == 3)

            json.dumps(result, allow_nan=False)
            self.assertEqual(sim.frames, 450)
            self.assertAlmostEqual(sim.data.time, 15.)
            self.assertLess(result["distance"], .01)
            for row in result["objects"]:
                self.assertTrue(row["both_jaws_contact"])
                self.assertGreater(row["peak_lift_m"], .03)
                self.assertGreaterEqual(row["settled_seconds"], .30)
                self.assertEqual(row["target_bin"], row["settled_bin"])

            # Floor contact is required even when the center is still over the bin.
            sim.data.joint("free_0").qpos[2] += .08
            sim.step(HOME)
            self.assertFalse(sim.metrics()["success"])
            self.assertEqual(sim.metrics()["placed"], 2)
            sim.reset()
            self.assertEqual(sim.metrics(), initial)

    def test_wrong_bins_fail_after_two_real_lifts(self):
        task = layout("pilot", 1)
        with Scene(task) as sim, skill_sort.Scene(skill_sort.tasks()[0], 17) as solver:
            for item in task["items"]:
                box = next(b for b in task["boxes"] if b["rgb"] != item["rgb"])
                _move(sim, solver, item, box)
            result = sim.metrics()
            self.assertEqual(result["lifted"], 2)
            self.assertEqual(result["wrong"], 2)
            self.assertEqual(result["placed"], 0)
            self.assertFalse(result["success"])

    def test_items_dropped_in_correct_bins_without_grasp_do_not_count(self):
        task = layout("pilot", 1)
        with Scene(task) as sim:
            for i, item in enumerate(task["items"]):
                box = next(b for b in task["boxes"] if b["rgb"] == item["rgb"])
                sim.data.joint(f"free_{i}").qpos[:3] = [*box["xy"], .065]
            for _ in range(45):
                sim.step(HOME)
            result = sim.metrics()
            for row in result["objects"]:
                self.assertGreater(row["peak_lift_m"], .03)
                self.assertGreaterEqual(row["settled_seconds"], .30)
                self.assertEqual(row["target_bin"], row["settled_bin"])
            self.assertEqual(result["lifted"], 0)
            self.assertEqual(result["placed"], 0)
            self.assertFalse(result["success"])

    def test_floor_and_four_solid_walls(self):
        task = layout("pilot", 1)
        with Scene(task) as sim:
            for i, box in enumerate(task["boxes"]):
                body = sim.model.body(f"bin_{i}")
                geoms = np.flatnonzero(sim.model.geom_bodyid == body.id)
                self.assertEqual(len(geoms), 5)
                self.assertTrue(np.all(sim.model.geom_contype[geoms]))
                floor = sim.model.geom(f"floor_{i}")
                self.assertAlmostEqual(floor.size[2] * 2, FLOOR)
                walls = geoms[geoms != floor.id]
                sizes = sim.model.geom_size[walls]
                np.testing.assert_allclose(sizes[:, 2] * 2, box["wall"])
                np.testing.assert_allclose(sizes[:, :2].min(axis=1) * 2, RIM)
                positions = sim.model.geom_pos[walls, :2]
                np.testing.assert_allclose(abs(positions).max(axis=1) - RIM / 2, box["inner"])

    def test_calibrated_overhead_camera_across_layouts(self):
        for index in (0, 8):
            task = layout("pilot", index)
            with self.subTest(index=index), Scene(task) as sim:
                image = sim.image()
                self.assertEqual(image.shape, (384, 384, 3))
                self.assertEqual(image.dtype, np.uint8)
                for item in task["items"]:
                    x, y = item["xy"]
                    u = round(191.5 + (x - .16) * 384 / .56)
                    v = round(191.5 - y * 384 / .56)
                    expected = np.array(item["rgb"]) * task["light"] * .8 * 255
                    np.testing.assert_allclose(image[v, u], expected, atol=1)
                # Arm motion must not obscure an item or alter the table pixels.
                sim.data.qpos[0] = 1.
                sim.mj.mj_forward(sim.model, sim.data)
                np.testing.assert_array_equal(sim.image(), image)
