"""Check free ball motion and scoring in the offline SO-101 simulator."""

import json
import unittest
from copy import copy
from importlib.util import find_spec

import numpy as np

from weight_space_decoder.skill_ball import Scene, tasks
from weight_space_decoder.so101 import ASSETS


class BallCatalogTests(unittest.TestCase):
    def test_layouts_change_the_actual_start_or_goal(self):
        rows = tasks()
        self.assertEqual(len(rows), 64)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        for key in ("id", "command", "capability_description"):
            self.assertEqual(len({row[key] for row in rows}), len(rows))
        self.assertEqual(len({(*row["start_xy"], *row["goal_xy"]) for row in rows}), len(rows))
        for task in rows:
            self.assertEqual((task["behavior"], task["object"], task["destination"]),
                             ("ball", "ball", "square"))
            self.assertTrue(task["scored"])
            for key in ("command", "capability_description"):
                self.assertIn(f"{task['color']} ball", task[key])
                self.assertIn(f"{task['destination_color']} square", task[key])


@unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
                     "Requires local MuJoCo and SO-101 assets")
class BallPhysicsTests(unittest.TestCase):
    def test_each_layout_rolls_into_the_painted_square(self):
        for i, task in enumerate(tasks()):
            # Includes the forward-right green ball near the arm's reach limit.
            seed = 713_000_000 + 1000 * i + i % 5
            with self.subTest(task=task["id"]), Scene(task, seed) as scene:
                ball, target = scene.model.geom("slider"), scene.model.geom("paint")
                self.assertEqual(ball.type[0], scene.mj.mjtGeom.mjGEOM_SPHERE)
                self.assertFalse(target.contype[0] or target.conaffinity[0])
                np.testing.assert_allclose(scene.start, task["start_xy"], atol=.0025)
                np.testing.assert_allclose(scene.goal, task["goal_xy"], atol=.0045)
                for command in scene.expert_targets():
                    scene.step(command)
                result = scene.metrics()
                self.assertTrue(result["success"], result)
                self.assertTrue(result["jaw_contact"])
                self.assertFalse(result["both_jaws_contact"])
                self.assertGreater(result["rolled_toward_goal_m"], .045)
                self.assertGreaterEqual(result["settled_seconds"], .4)
                delta = scene.data.body("block").xpos[:2] - scene.data.body("slot").xpos[:2]
                self.assertTrue((abs(delta) + ball.size[0] <= target.size[:2]).all())

    def test_450_steps_match_independent_physics_and_reset_clears_the_score(self):
        with Scene(tasks()[0], 17) as scene:
            model, data = copy(scene.model), copy(scene.data)
            start, orientation = data.body("block").xpos.copy(), data.body("block").xquat.copy()
            actions = scene.expert_targets()
            for command in np.pad(actions, ((0, 450 - len(actions)), (0, 0)), mode="edge"):
                data.ctrl[:] = command
                scene.mj.mj_step(model, data, nstep=20)
                scene.mj.mj_forward(model, data)
                scene.step(command)
                np.testing.assert_allclose(scene.data.qpos, data.qpos, rtol=0, atol=1e-12)
                if scene.settled < .4 * scene.fps:
                    self.assertFalse(scene.metrics()["success"])
            self.assertTrue(scene.metrics()["success"])
            self.assertEqual(scene.frames, 450)
            self.assertGreater(np.linalg.norm(data.body("block").xpos - start), .045)
            self.assertLess(abs(data.body("block").xquat @ orientation), .95)

            scene.reset_episode(18)
            self.assertFalse(np.array_equal(start, scene.data.body("block").xpos))
            scene.reset_episode(17)
            np.testing.assert_array_equal(start, scene.data.body("block").xpos)
            for _ in range(scene.horizon):
                scene.step(scene.initial_rad)
            result = scene.metrics()
            self.assertFalse(result["success"])
            self.assertFalse(result["jaw_contact"])
            self.assertAlmostEqual(result["rolled_toward_goal_m"], 0.)
