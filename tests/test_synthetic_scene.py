import importlib.util
import unittest

import numpy as np

from weight_space_decoder.so101 import ASSETS
from weight_space_decoder.synthetic_scene import SyntheticScene, generate_episode


def task(shape, destination, pan):
    return {
        "color": "red", "object": shape, "destination": destination,
        "destination_color": "blue", "table": "checker", "pan": pan, "start_pan": .03,
    }


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
    "Install MuJoCo and fetch the pinned model to run physics tests",
)
class SyntheticSceneTests(unittest.TestCase):
    def test_records_measured_states_and_reproduces_seed(self):
        spec = task("cube", "box", -.72)
        first, metrics = generate_episode(spec, 1, render=False)
        second, _ = generate_episode(spec, 1, render=False)
        shifted, _ = generate_episode(spec, 2, render=False)
        self.assertTrue(metrics["success"])
        self.assertEqual(first["states_rad"].shape, (150, 6))
        self.assertEqual(first["targets_rad"].shape, (150, 6))
        self.assertEqual(first["object_xyz"].shape, (150, 3))
        np.testing.assert_array_equal(first["object_xyz"], second["object_xyz"])
        self.assertFalse(np.array_equal(first["object_xyz"][0], shifted["object_xyz"][0]))
        self.assertFalse(np.array_equal(first["states_rad"][30], first["targets_rad"][29]))

    def test_hold_requires_sustained_contact(self):
        with SyntheticScene(task("toy", "hold", 0), 1) as scene:
            for action in scene.expert_targets():
                scene.step(action)
            self.assertTrue(scene.metrics()["success"])
            scene.step([*action[:5], .6])
            for _ in range(15):
                scene.step([*action[:5], .6])
            self.assertFalse(scene.metrics()["success"])

    def test_unchanged_open_jaw_cannot_earn_placement(self):
        with SyntheticScene(task("screwdriver", "mat", .75), 1) as scene:
            actions = list(scene.expert_targets())
            for action in actions:
                scene.step([*action[:5], .56])
            self.assertFalse(scene.metrics()["success"])
            scene.reset_episode(1)
            for action in actions:
                scene.step(action)
            self.assertTrue(scene.metrics()["success"])


if __name__ == "__main__":
    unittest.main()
