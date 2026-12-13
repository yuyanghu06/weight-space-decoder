"""Adapt legacy simulation layouts while preserving the retrieved scene."""

from copy import deepcopy
from importlib.util import find_spec
import json
import unittest

from weight_space_decoder.desktop_environments import ROOT, movement_scene, simulation
from weight_space_decoder.so101 import ASSETS


class MovementSceneTests(unittest.TestCase):
    def test_red_cube_reference_tasks_use_synthetic_geometry(self):
        for skill, dest, pan in [("hold", "hold", 0.), ("place", "tray", .72)]:
            with self.subTest(skill=skill):
                scene = dict(id=f"sim-{skill}", skill=skill, task=None,
                             commands=["Pick up the red cube."], matched_description="A red cube.",
                             similarity=.96)
                selected = movement_scene(scene)
                self.assertEqual(selected["skill"], "direct")
                self.assertEqual(selected["matched_description"], scene["matched_description"])
                self.assertEqual(selected["similarity"], scene["similarity"])
                task = selected["task"]
                self.assertEqual((task["color"], task["object"]), ("red", "cube"))
                self.assertEqual(task["destination"], dest)
                self.assertEqual(task["pan"], pan)
                self.assertEqual(task["command"], scene["commands"][0])
                self.assertTrue(task["scored"])
                self.assertNotIn("scene_id", task)
                self.assertIsNone(scene["task"])

    def test_descriptions_do_not_override_geometry_commands_or_scoring(self):
        row = dict(
            id="cube-box", skill="direct", description="A box on the right.",
            matched_description="Hold the cube on the left.", similarity=.93,
            task=dict(
                object="cube", color="purple", destination="box", destination_color="brown",
                table="checker", pan=.81, start_pan=-.02, scene_id="cube-box", inner=.045,
                floor=.003, command="Put the purple cube in the box.", scored=False,
            ),
        )
        original = deepcopy(row)
        self.assertEqual(movement_scene(row), original)
        self.assertEqual(row, original)

    @unittest.skipUnless((ROOT / "catalog.json").is_file(), "Requires the installed desktop layout catalog")
    def test_all_catalog_layouts_preserve_commands_and_scoring(self):
        catalog = json.loads((ROOT / "catalog.json").read_text())
        self.assertEqual(len(catalog), 273)
        for original in catalog:
            with self.subTest(scene=original["id"]):
                selected = movement_scene(original)
                self.assertEqual(selected["skill"], "direct")
                if original["task"] is not None:
                    self.assertEqual(selected, original)
                else:
                    self.assertEqual(selected["task"]["command"], original["commands"][0])
                    self.assertTrue(selected["task"]["scored"])

    @unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").exists(), "Requires MuJoCo and arm meshes")
    def test_red_cube_layouts_run_with_and_without_the_tray(self):
        for skill, kind in [("place", "container"), ("hold", "hold")]:
            selected = movement_scene(dict(id=f"sim-{skill}", skill=skill, task=None))
            with simulation(selected["task"], 123) as sim:
                self.assertEqual(sim.kind, kind)
                if kind == "container":
                    self.assertLess(sim.model.body("slot").pos[1], 0)
                sim.step(sim.state)
                self.assertEqual(sim.metrics()["frames"], 1)
