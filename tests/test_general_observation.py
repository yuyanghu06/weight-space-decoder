"""Check live geometry without giving the sensor a task, goal list or score."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from weight_space_decoder import (
    probe_three,
    skill_ball,
    skill_drawer,
    skill_pull,
    skill_push,
    skill_rotate,
    skill_sort,
    skill_stack,
    skill_tool,
    synthetic_tasks,
)
from weight_space_decoder.general_observation import observe
from weight_space_decoder.so101 import ASSETS
from weight_space_decoder.synthetic_scene import COLORS, SyntheticScene


@unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
                     "Needs MuJoCo and the pinned SO-101 model")
class GeneralObservationTests(unittest.TestCase):
    def read(self, sim, counts=(1, 1)):
        result = observe(SimpleNamespace(model=sim.model, data=sim.data))
        for rows, count in zip(result, counts, strict=True):
            self.assertEqual(rows.shape, (count, 10))
            self.assertEqual(rows.dtype, np.float64)
            self.assertTrue(np.isfinite(rows).all())
            self.assertTrue((rows[:, 3:6] > 0).all())
            self.assertTrue(((rows[:, 7:] >= 0) & (rows[:, 7:] <= 1)).all())
        return result

    def test_six_original_families_measure_grasp_center_and_destination_floor(self):
        tasks = {task["group"]: task for task in synthetic_tasks.tasks()}
        self.assertEqual(len(tasks), 6)
        for task in tasks.values():
            with self.subTest(group=task["group"]), SyntheticScene(task, 7) as sim:
                hold = task["destination"] == "hold"
                items, targets = self.read(sim, (1, 0 if hold else 1))
                np.testing.assert_allclose(items[0, :3], sim.object_xyz)
                np.testing.assert_allclose(items[0, 7:], COLORS[task["color"]])
                if not hold:
                    np.testing.assert_allclose(targets[0, :2], sim.goal_xy)
                    self.assertAlmostEqual(targets[0, 2] + targets[0, 5], sim.floor)
                    np.testing.assert_allclose(targets[0, 7:], COLORS[task["destination_color"]])

        bread = next(t for t in synthetic_tasks.tasks() if t["object"] == "bread")
        with SyntheticScene(bread, 21) as sim:
            items, targets = self.read(sim)
            self.assertAlmostEqual(items[0, 2], .011)
            np.testing.assert_allclose(targets[0, 3:6], [.057, .057, .001])

    def test_push_ball_and_pull_use_the_piece_and_paint(self):
        for module, index, size, target in [
            (skill_push, 0, [.016, .016, .008], "paint"),
            (skill_push, 32, [.019, .019, .008], "paint"),
            (skill_ball, 12, [.015, .015, .015], "paint"),
            (skill_pull, 32, [.015, .015, .012], "mark"),
        ]:
            task = module.tasks()[index]
            with self.subTest(task=task["id"]), module.Scene(task, 33) as sim:
                items, targets = self.read(sim)
                np.testing.assert_allclose(items[0, 3:6], size)
                angle = np.deg2rad(task["angle"]) if target == "paint" else -task["pan"]
                self.assertAlmostEqual(items[0, 6], angle)
                np.testing.assert_allclose(targets[0, :3], sim.data.geom(target).xpos)

    def test_stack_follows_both_movable_pieces(self):
        with skill_stack.Scene(skill_stack.tasks()[0], 15) as sim:
            items, targets = self.read(sim)
            sim.data.joint("piece_joint").qpos[2] += .05
            sim.data.joint("support_joint").qpos[0] -= .03
            sim.mj.mj_forward(sim.model, sim.data)
            moved, shifted = self.read(sim)
            self.assertAlmostEqual(moved[0, 2] - items[0, 2], .05)
            self.assertAlmostEqual(shifted[0, 0] - targets[0, 0], -.03)
            self.assertAlmostEqual(shifted[0, 2] + shifted[0, 5], sim.height)

    def test_pad_lists_are_independent_and_include_placed_cubes(self):
        for module, n in [(skill_sort, 2), (probe_three, 3)]:
            with self.subTest(n=n), module.Scene(module.tasks()[0], 42) as sim:
                pads = sorted((sim.data.body(f"pad_{i}").xpos[0], i) for i in range(n))
                # Put the last pad's cube on the first pad. Leave the rest tied
                # on x, so the detector must use y without relying on their IDs.
                for j, (_, i) in enumerate(reversed(pads)):
                    cube = sim.data.joint(f"free_{i}").qpos
                    cube[:2] = sim.data.body(f"pad_{pads[0][1]}").xpos[:2] if j == 0 else [.25, -.05 * j]
                sim.mj.mj_forward(sim.model, sim.data)
                items, targets = self.read(sim, (n, n))
                for rows in items, targets:
                    self.assertEqual(rows[:, :2].tolist(), sorted(rows[:, :2].tolist()))
                np.testing.assert_allclose(items[0, :2], targets[0, :2])
                np.testing.assert_allclose(items[0, 7:], targets[-1, 7:])
                self.assertFalse(np.array_equal(items[0, 7:], targets[0, 7:]))

    def test_dial_marker_is_stationary_while_handle_turns(self):
        with skill_rotate.Scene(skill_rotate.tasks()[3], 18) as sim:
            handle, mark = self.read(sim)
            np.testing.assert_allclose(mark[0, 7:], [1., .7, .03])
            self.assertAlmostEqual(mark[0, 6] - handle[0, 6], np.deg2rad(sim.task["degrees"]))
            sim.data.joint("dial_turn").qpos[0] += .2
            sim.mj.mj_forward(sim.model, sim.data)
            turned, unchanged = self.read(sim)
            self.assertAlmostEqual(turned[0, 6] - handle[0, 6], .2)
            np.testing.assert_allclose(unchanged, mark)

    def test_drawer_and_button_measure_separate_moving_parts(self):
        with skill_drawer.Scene(skill_drawer.tasks()[-1], 4) as sim:
            handle, rear = self.read(sim)
            np.testing.assert_allclose(handle[0, :3], sim.data.geom("handle").xpos)
            self.assertAlmostEqual(np.linalg.norm(handle[0, :2] - rear[0, :2]), .085 + sim.task["travel"])
            sim.data.joint("slide").qpos[0] = .025
            sim.mj.mj_forward(sim.model, sim.data)
            moved, fixed = self.read(sim)
            self.assertAlmostEqual(np.linalg.norm(moved[0, :2] - handle[0, :2]), .025)
            np.testing.assert_allclose(fixed, rear)
        with skill_tool.Scene(skill_tool.tasks()[0], 81) as sim:
            tool, button = self.read(sim)
            np.testing.assert_allclose(tool[0, :3], sim.data.geom("handle").xpos)
            self.assertAlmostEqual(button[0, 2] + button[0, 5], sim.task["height"])
            sim.data.joint("press").qpos[0] = .007
            sim.mj.mj_forward(sim.model, sim.data)
            tool_again, pressed = self.read(sim)
            np.testing.assert_allclose(tool_again, tool)
            self.assertAlmostEqual(button[0, 2] - pressed[0, 2], .007)
