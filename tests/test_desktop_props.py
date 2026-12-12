import importlib.util
import unittest
import xml.etree.ElementTree as ET

from weight_space_decoder.desktop_props import decorate
from weight_space_decoder.so101 import ASSETS, JOINTS
from weight_space_decoder.synthetic_scene import _model_xml


def scene(preset, shape, color, goal):
    task = {
        "preset": preset, "object": shape, "color": color, "destination": goal,
        "destination_color": "gray", "table": "plain",
    }
    xml, _, _ = _model_xml(task, (.25, 0, .014), (.20, -.12), 0.)
    return xml, task


class DesktopPropsTests(unittest.TestCase):
    def test_unknown_preset_leaves_xml_byte_for_byte(self):
        self.assertEqual(decorate("<mujoco/>", {"preset": "new-synthetic-task"}), "<mujoco/>")

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Install MuJoCo and fetch the pinned model to verify the original policy previews",
    )
    def test_decorated_models_keep_the_robot_and_add_viewer_shapes(self):
        import mujoco
        import numpy as np

        cases = (
            ("purple-cube-in-box", "cube", "purple", "box"),
            ("blue-lego-in-cup", "block", "blue", "cup"),
            ("plush-cube-on-bowl", "cube", "yellow", "bowl"),
            ("scoop-brown-snack", "block", "brown", "box"),
            ("press-button", "cube", "red", "hold"),
            ("press-with-aluminum", "stick", "gray", "mat"),
            ("drawer-if-empty", "block", "blue", "box"),
            ("drawer-and-screwdriver", "screwdriver", "blue", "box"),
            ("screwdriver-placement", "screwdriver", "blue", "box"),
            ("grab-pooh", "toy", "yellow", "hold"),
            ("sort-pills", "ball", "red", "box"),
            ("toy-car-stations", "block", "blue", "target"),
            ("teabag-cup", "block", "brown", "cup"),
            ("bananas-plate", "banana", "yellow", "plate"),
            ("bread-and-bananas", "banana", "yellow", "plate"),
            ("bread-bananas-teabag", "banana", "yellow", "plate"),
            ("refill-water", "cup", "white", "hold"),
            ("yellow-beige-box", "block", "yellow", "box"),
        )
        for preset, shape, color, goal in cases:
            with self.subTest(preset=preset):
                xml, task = scene(preset, shape, color, goal)
                decorated = decorate(xml, task)
                model = mujoco.MjModel.from_xml_string(decorated)
                original = mujoco.MjModel.from_xml_string(xml)
                self.assertEqual(tuple(model.joint(i).name for i in range(6)), JOINTS)
                self.assertEqual((model.nq, model.nv, model.nu), (original.nq, original.nv, original.nu))
                np.testing.assert_array_equal(model.qpos0, original.qpos0)
                self.assertAlmostEqual(model.body("block").mass.item(), original.body("block").mass.item())
                props = [
                    (body, geom)
                    for body in ET.fromstring(decorated).find("worldbody").findall("body")
                    for geom in body.findall("geom")
                    if geom.get("name", "").startswith("prop_")
                ]
                if preset != "yellow-beige-box":
                    self.assertTrue(props)
                for body, geom in props:
                    self.assertIn(body.get("name"), {"block", "slot"})
                    self.assertIn(geom.get("type"), {"box", "cylinder", "sphere", "ellipsoid", "capsule"})
                    index = model.geom(geom.get("name")).id
                    self.assertEqual(model.geom_contype[index], 0)
                    self.assertEqual(model.geom_conaffinity[index], 0)
                data = mujoco.MjData(model)
                mujoco.mj_step(model, data)
                self.assertTrue(np.isfinite(data.qpos).all())


if __name__ == "__main__":
    unittest.main()
