"""Check that recovery recordings expose a measured off-axis view and correction."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from weight_space_decoder.grasp_recovery import (
    CLOSE_FRAME,
    RECOVERY_FRAME,
    RecoveryScene,
    run_dense_episode,
    run_recovery_episode,
)
from weight_space_decoder.so101 import ASSETS
from weight_space_decoder.synthetic_collect import collect
from weight_space_decoder.synthetic_scene import SyntheticScene


def task(item="cube", destination="bowl", split="train"):
    return {
        "id": f"{item}-{destination}",
        "object": item,
        "color": "red",
        "destination": destination,
        "destination_color": "blue",
        "table": "checker",
        "start_pan": 0.03,
        "pan": 0.75 if destination != "hold" else 0.0,
        "split": split,
    }


class GraspRecoveryTests(unittest.TestCase):
    def test_optional_modes_reject_held_out_tasks_and_original_enrichment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for options in ({"recovery": True}, {"recovery_stride": 10}):
                with self.subTest(options=options):
                    with self.assertRaisesRegex(ValueError, "separate training"):
                        collect([task(split="val")], root / "out", scratch=root / "scratch", **options)
                    with self.assertRaisesRegex(ValueError, "separate training"):
                        collect([task()], root / "out", scratch=root / "scratch", original=root, **options)
            self.assertFalse((root / "scratch").exists())

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs the pinned MuJoCo arm",
    )
    def test_real_realign_then_complete_placement_and_hold(self):
        for item, destination in (("cube", "bowl"), ("toy", "hold")):
            layout = task(item, destination)
            with RecoveryScene(layout, 2_000_001) as sim:
                for seed in (2_000_001, 2_000_002):
                    with self.subTest(destination=destination, seed=seed):
                        sim.reset_episode(seed)
                        data, metrics = run_recovery_episode(sim, render=False)
                        self.assertTrue(metrics["success"])
                        self.assertTrue(metrics["grasped_lift_3cm"])
                        self.assertEqual(data["targets_rad"].shape, (150, 6))
                        self.assertEqual(data["recovery_frame"], RECOVERY_FRAME)
                        self.assertEqual(data["recovery_close_frame"], CLOSE_FRAME)
                        offset = data["recovery_error_xy_m"]
                        self.assertGreater(np.linalg.norm(offset), 0.012)
                        self.assertLess(np.linalg.norm(offset), 0.021)
                        self.assertLess(np.linalg.norm(data["preclose_error_xy_m"]), 0.003)
                        self.assertAlmostEqual(data["targets_rad"][49, 5], 0.56)
                        self.assertAlmostEqual(data["targets_rad"][CLOSE_FRAME - 1, 5], 0.56)
                        self.assertLess(data["targets_rad"][CLOSE_FRAME, 5], 0.56)
                        self.assertEqual(np.sign(offset[1]), -1 if seed % 2 else 1)

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs the pinned MuJoCo arm",
    )
    def test_dense_views_match_action_frames_in_both_modes(self):
        for scene_class in (SyntheticScene, RecoveryScene):
            with self.subTest(scene=scene_class.__name__):
                with scene_class(task(), 2_000_001) as sim:
                    # Encode the simulator's current frame in the rendered image.
                    def image():
                        return np.full((4, 4, 3), sim.frames, dtype=np.uint8)

                    with patch.object(sim, "wrist_image", side_effect=image):
                        data, metrics = run_dense_episode(sim, stride=10)
                self.assertTrue(metrics["success"])
                self.assertEqual(metrics["frames"], 150)
                np.testing.assert_array_equal(data["wrist_dense_frames"], np.arange(0, 150, 10))
                np.testing.assert_array_equal(data["wrist_dense"][:, 0, 0, 0], np.arange(0, 150, 10))
                np.testing.assert_array_equal(data["wrist"], data["wrist_dense"][[0, 5, 10]])


if __name__ == "__main__":
    unittest.main()
