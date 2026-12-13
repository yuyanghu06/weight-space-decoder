"""Match the movement weights to desktop layouts without changing legacy replays."""

from copy import deepcopy
from importlib.util import find_spec
import json
import unittest

from weight_space_decoder.desktop_environments import ROOT, movement_scene, simulation
from weight_space_decoder.so101 import ASSETS


class MovementSceneTests(unittest.TestCase):
    def setUp(self):
        self.scene = dict(
            id="cube-box", skill="direct", description="A box on the right.",
            matched_description="Put the cube in the right box.", similarity=.93,
            task=dict(
                object="cube", color="purple", destination="box", destination_color="brown",
                table="checker", pan=.81, start_pan=-.02, scene_id="cube-box", inner=.045,
                floor=.003, command="Put the purple cube in the box on the right.", scored=True,
            ),
        )

    def test_red_cube_reference_tasks_use_synthetic_geometry(self):
        for skill, prompt, expected, dest in [
            ("hold", "Pick up the red cube.", 0, "hold"),
            ("place", "Put the red cube in the tray.", 1, "tray"),
            ("place", "Put it in the LEFT tray.", -1, "tray"),
        ]:
            with self.subTest(prompt=prompt):
                scene = dict(id=f"sim-{skill}", skill=skill, task=None)
                selected, direction = movement_scene(scene, prompt)
                self.assertEqual(selected["skill"], "direct")
                self.assertEqual(direction, expected)
                task = selected["task"]
                self.assertEqual((task["color"], task["object"]), ("red", "cube"))
                self.assertEqual(task["destination"], dest)
                self.assertEqual(task["pan"], expected * .72)
                self.assertTrue(task["command"])
                self.assertTrue(task["scored"])
                self.assertNotIn("scene_id", task)
                self.assertIsNone(scene["task"])

    def test_direction_changes_keep_the_original_distance_and_cached_shape(self):
        original = deepcopy(self.scene)
        matched, direction = movement_scene(self.scene, "Move the cube from the right to the left.")
        self.assertEqual(direction, -1)
        task = matched["task"]
        self.assertEqual(task["pan"], -.81)
        self.assertIn("left", task["command"])
        self.assertIn("left", matched["description"])
        self.assertEqual(task["original_command"], original["task"]["command"])
        for field in ("start_pan", "scene_id", "inner", "floor"):
            self.assertEqual(task[field], original["task"][field])
        self.assertEqual(matched["matched_description"], original["matched_description"])
        self.assertEqual(self.scene, original)

    def test_unspecified_direction_preserves_scene_and_scoring(self):
        self.scene["task"]["scored"] = False
        self.scene["task"]["pan"] = -.81
        self.scene["task"]["command"] = "Move the cube into the left box."
        scene, direction = movement_scene(self.scene, "Put the cube into a box.")
        self.assertEqual(direction, -1)
        self.assertEqual(scene, self.scene)
        right, direction = movement_scene(self.scene, "Put the cube into the right box.")
        self.assertEqual(direction, 1)
        self.assertFalse(right["task"]["scored"])

    def test_hold_request_removes_the_placement_target(self):
        scene, direction = movement_scene(self.scene, "Lift the purple cube and hold it.")
        self.assertEqual(direction, 0)
        self.assertNotIn("scene_id", scene["task"])
        self.assertEqual(scene["task"]["destination"], "hold")
        self.assertEqual(scene["task"]["pan"], 0)
        self.assertEqual(self.scene["task"]["destination"], "box")

    @unittest.skipUnless((ROOT / "catalog.json").is_file(), "Requires the installed desktop layout catalog")
    def test_original_commands_preserve_all_catalog_layouts(self):
        catalog = json.loads((ROOT / "catalog.json").read_text())
        self.assertEqual(len(catalog), 273)
        for original in catalog:
            with self.subTest(scene=original["id"]):
                scene, direction = movement_scene(original, original["commands"][0])
                self.assertEqual(scene["skill"], "direct")
                task = scene["task"]
                if original["task"] is not None:
                    self.assertEqual(task, original["task"])
                self.assertEqual(direction == 0, task["destination"] == "hold")
                self.assertEqual(direction * task["pan"], abs(task["pan"]))
                for prompt, expected in (("Move left", -1), ("Hold it", 0), ("Move right", 1)):
                    changed, side = movement_scene(original, prompt)
                    self.assertEqual(side, expected)
                    self.assertEqual(changed["task"]["scored"], task["scored"])
                    self.assertEqual(changed["task"]["start_pan"], task["start_pan"])
                    self.assertEqual(changed["task"]["destination"] == "hold", side == 0)
                    self.assertEqual(changed["task"]["pan"], expected * (abs(task["pan"]) or .72))

    @unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").exists(), "Requires MuJoCo and arm meshes")
    def test_red_tray_is_physically_on_the_requested_side(self):
        original = dict(id="sim-place", skill="place", task=None)
        for side, sign in (("left", -1), ("right", 1)):
            chosen, direction = movement_scene(original, f"Place the cube in the {side} tray.")
            self.assertEqual(direction, sign)
            with simulation(chosen["task"], 123) as sim:
                self.assertLess(sign * sim.model.body("slot").pos[1], 0)
                self.assertEqual(sim.kind, "container")
