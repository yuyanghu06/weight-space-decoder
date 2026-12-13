"""Check the seven SO-101 task families using physical controls, without rendering."""

from copy import copy
from importlib.util import find_spec
import json
import unittest
from xml.etree import ElementTree

import numpy as np

from weight_space_decoder.skill_scene import BEHAVIORS, family
from weight_space_decoder.so101 import ASSETS, JOINTS, LIMITS


def _physics_available():
    xml = ASSETS / "so101.xml"
    if find_spec("mujoco") is None or not xml.is_file():
        return False
    return all((ASSETS / "assets" / mesh.attrib["file"]).is_file()
               for mesh in ElementTree.parse(xml).findall("./asset/mesh"))


class SkillCatalogTests(unittest.TestCase):
    def test_distinct_tasks_change_more_than_color_or_wording(self):
        self.assertCountEqual(BEHAVIORS, ("stack", "sort", "push", "pull", "rotate", "drawer", "tool"))
        ids, texts = set(), set()
        for name in BEHAVIORS:
            with self.subTest(behavior=name):
                tasks = family(name).tasks()
                self.assertEqual(len(tasks), 64)
                self.assertEqual(json.loads(json.dumps(tasks, allow_nan=False)), tasks)
                layouts = set()
                for task in tasks:
                    text = task["capability_description"]
                    self.assertEqual(task["behavior"], name)
                    self.assertRegex(task["id"], r"^[a-z0-9_-]+$")
                    self.assertNotIn(task["id"], ids)
                    self.assertNotIn(text, texts)
                    self.assertTrue(task["command"].strip())
                    self.assertTrue(text.startswith("A model that can "))
                    self.assertNotIn(task["id"], text)
                    self.assertNotRegex(text.lower(), r"shoulder_pan|elbow_flex|wrist_roll|radians?")
                    ids.add(task["id"])
                    texts.add(text)
                    layout = {k: v for k, v in task.items() if "color" not in k
                              and k not in {"id", "command", "capability_description", "table"}}
                    layouts.add(json.dumps(layout, sort_keys=True))
                self.assertEqual(len(layouts), 64)


@unittest.skipUnless(_physics_available(), "Needs MuJoCo and the pinned SO-101 meshes")
class SkillPhysicsTests(unittest.TestCase):
    def _assert_outcome(self, name, task, model, data):
        """Read the final pose from the independent replay, without using its score."""
        if name == "stack":
            piece, support = data.body("piece").xpos, data.body("support").xpos
            self.assertGreater(piece[2], support[2] + task["base_height"] / 2)
            self.assertLess(np.linalg.norm(piece[:2] - support[:2]), .012)
        elif name == "sort":
            for i in range(2):
                cube, pad = data.body(f"cube_{i}").xpos, data.body(f"pad_{i}").xpos
                self.assertLess(np.linalg.norm(cube[:2] - pad[:2]), .032)
        elif name == "push":
            offset = data.geom("slider").xpos[:2] - data.geom("paint").xpos[:2]
            self.assertTrue((abs(offset) < model.geom("paint").size[:2]).all())
        elif name == "pull":
            offset = data.geom("payload").xpos[:2] - data.geom("mark").xpos[:2]
            self.assertLess(np.linalg.norm(offset), .012)
        elif name == "rotate":
            angle = np.rad2deg(data.joint("dial_turn").qpos[0])
            self.assertAlmostEqual(angle, task["degrees"], delta=4.)
        elif name == "drawer":
            self.assertGreaterEqual(data.joint("slide").qpos[0], .8 * task["travel"])
        elif name == "tool":
            tip, button = model.geom("tip").id, model.geom("cap").id
            self.assertIn({tip, button}, [set(pair) for pair in data.contact.geom])
            self.assertGreaterEqual(data.joint("press").qpos[0], .005)

    def test_expert_succeeds_by_ordinary_six_joint_physics(self):
        for name in BEHAVIORS:
            module = family(name)
            with self.subTest(behavior=name), module.Scene(module.tasks()[0], 17) as scene:
                self.assertEqual(tuple(scene.model.actuator(i).name for i in range(scene.model.nu)), JOINTS)
                self.assertEqual(scene.fps, 30)
                self.assertFalse(scene.metrics()["success"])
                # Snapshot the scene before planning. Run the same commands on an
                # independent MuJoCo copy with no expert or scoring callbacks.
                model, data = copy(scene.model), copy(scene.data)
                actions = scene.expert_targets()
                self.assertEqual(actions.shape, (300 if name == "sort" else 150, 6))
                low, high = np.array(LIMITS).T
                self.assertTrue(np.all((actions >= low - 1e-6) & (actions <= high + 1e-6)))
                np.testing.assert_array_equal(scene.data.qpos, data.qpos)
                for i, command in enumerate(actions, 1):
                    data.ctrl[:] = command
                    scene.mj.mj_step(model, data, nstep=20)
                    scene.mj.mj_forward(model, data)
                    scene.step(command)
                    np.testing.assert_allclose(scene.data.qpos, data.qpos, rtol=0, atol=1e-12)
                    if name == "sort" and i == 150:
                        # Placing just one of the two cubes is incomplete.
                        partial = scene.metrics()
                        self.assertTrue(partial["objects"][0]["success"])
                        self.assertFalse(partial["success"])
                self.assertEqual(scene.frames, len(actions))
                self.assertAlmostEqual(scene.data.time, len(actions) / scene.fps)
                result = scene.metrics()
                json.dumps(result, allow_nan=False)
                self.assertIs(result["success"], True, result)
                self._assert_outcome(name, scene.task, model, data)
                self.assertIsNone(scene.renderer)

    def test_reset_reproduces_a_saved_plan_and_clears_success_for_idle_arm(self):
        for name in BEHAVIORS:
            module = family(name)
            with self.subTest(behavior=name), module.Scene(module.tasks()[0], 17) as scene:
                initial = scene.data.qpos.copy()
                # Compare scene geometry independently of the arm's randomized posture.
                model = scene.model
                props = model.body_rootid[model.geom_bodyid] != model.body("base").id
                positions = scene.data.geom_xpos[props].copy()
                actions = scene.expert_targets()
                for command in actions:
                    scene.step(command)
                original = scene.metrics()
                self.assertTrue(original["success"], original)

                scene.reset_episode(18)
                self.assertFalse(np.array_equal(scene.state, initial[:6]))
                self.assertFalse(np.array_equal(scene.data.geom_xpos[props], positions))
                scene.reset_episode(17)
                self.assertEqual(scene.frames, 0)
                self.assertFalse(scene.metrics()["success"])
                np.testing.assert_array_equal(scene.data.qpos, initial)
                np.testing.assert_array_equal(scene.data.geom_xpos[props], positions)
                for command in actions:  # Replay without calling the expert again.
                    scene.step(command)
                self.assertEqual(scene.metrics(), original)

                scene.reset_episode(17)
                for _ in range(scene.horizon):
                    scene.step(initial[:6])
                self.assertFalse(scene.metrics()["success"])

    def test_grasp_required_for_stack_sort_pull_rotation_and_tool(self):
        for name in ("stack", "sort", "pull", "rotate", "tool"):
            module = family(name)
            with self.subTest(behavior=name), module.Scene(module.tasks()[0], 17) as scene:
                for command in scene.expert_targets():
                    scene.step([*command[:5], .6])
                self.assertFalse(scene.metrics()["success"])

    def test_sorting_in_reverse_order_fails_even_when_both_cubes_reach_their_pads(self):
        sort = family("sort")
        with sort.Scene(sort.tasks()[0], 17) as scene:
            # Each half starts and finishes at the same arm pose.
            first, second = np.split(scene.expert_targets(), 2)
            for command in np.concatenate((second, first)):
                scene.step(command)
            result = scene.metrics()
            self.assertTrue(all(item["success"] for item in result["objects"]))
            self.assertFalse(result["success"])
