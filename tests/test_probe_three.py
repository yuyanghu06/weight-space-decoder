"""Three-cube probes require three physical lifts, in order, in a single continuous scene."""

from importlib.util import find_spec
import json
import unittest

import numpy as np

from weight_space_decoder.probe_three import Scene, tasks
from weight_space_decoder.so101 import ASSETS


class ThreeTasksTests(unittest.TestCase):
    def test_six_distinct_orders_and_color_descriptions(self):
        examples = tasks()
        self.assertEqual(len(examples), 6)
        self.assertEqual(len({row["id"] for row in examples}), 6)
        self.assertEqual(len({tuple(row["start_pan"]) for row in examples}), 6)
        for row in examples:
            self.assertEqual(len(set(row["colors"])), 3)
            for field in ("command", "capability_description"):
                text = row[field]
                positions = [text.index(f"{color} cube") for color in row["colors"]]
                self.assertEqual(positions, sorted(positions))
                for color in row["colors"]:
                    self.assertIn(f"{color} pad", text)


@unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(), "Needs MuJoCo arm assets")
class ThreeSceneTests(unittest.TestCase):
    def test_continuous_reference_reaches_all_three_pads(self):
        for i, task in enumerate(tasks()):
            with self.subTest(task=task["id"]), Scene(task, 585_000_000 + 1000 * i) as scene:
                actions = scene.expert_targets()
                self.assertEqual(actions.shape, (450, 6))
                self.assertFalse(scene.metrics()["success"])
                for count, segment in enumerate(np.split(actions, 3), 1):
                    for target in segment:
                        scene.step(target)
                    result = scene.metrics()
                    self.assertEqual(result["frames"], count * 150)
                    self.assertEqual([o["success"] for o in result["objects"]],
                                     [j < count for j in range(3)])
                    self.assertEqual(result["lifted_in_order"], count == 3)
                    self.assertEqual(result["success"], count == 3)
                for obj in result["objects"]:
                    self.assertTrue(obj["both_jaws_contact"])
                    self.assertTrue(obj["grasped_lift_3cm"])
                    self.assertGreaterEqual(obj["settled_seconds"], .3)
                json.dumps(result, allow_nan=False)

    def test_third_cube_moved_before_second_fails_even_when_all_three_settle(self):
        with Scene(tasks()[0], 585_000_000) as scene:
            first, second, third = np.split(scene.expert_targets(), 3)
            for target in np.concatenate((first, third, second)):
                scene.step(target)
            result = scene.metrics()
            self.assertTrue(all(o["success"] for o in result["objects"]))
            self.assertFalse(result["lifted_in_order"])
            self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
