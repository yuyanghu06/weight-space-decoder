import importlib.util
import json
import unittest

import numpy as np

from weight_space_decoder.so101 import ASSETS, HOME, JOINTS, SO101Sim, demonstration, replay


class RadianFormatTests(unittest.TestCase):
    def test_rejects_misordered_or_missing_targets(self):
        with self.assertRaisesRegex(ValueError, "joint_names"):
            replay({"joint_names": JOINTS[::-1]})
        with self.assertRaisesRegex(ValueError, "empty"):
            replay({"joint_names": JOINTS, "targets_rad": []})


@unittest.skipUnless(
    importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
    "Install MuJoCo and run python -m weight_space_decoder.so101 fetch for physics tests",
)
class PhysicsTests(unittest.TestCase):
    def test_replay_grasp_lift_and_release(self):
        record = json.loads(json.dumps(demonstration()))
        self.assertEqual(len(record["targets_rad"]), 150)
        self.assertEqual(record["states_rad"][0], record["initial_rad"])
        self.assertNotEqual(record["states_rad"][40], record["targets_rad"][39])
        measured = replay(record)
        self.assertTrue(measured["grasped_lift_3cm"])
        self.assertEqual(measured["hold_seconds"], 0.)
        self.assertTrue(measured["success"])
        self.assertAlmostEqual(measured["seconds"], 5.)
        self.assertAlmostEqual(measured["peak_lift_m"], record["metrics"]["peak_lift_m"])
        # Destroy the grasp while retaining the same arm motion and saved metrics.
        for q in record["targets_rad"]:
            q[5] = .6
        self.assertFalse(replay(record)["success"])

    def test_lifting_alone_does_not_score_as_placing(self):
        record = demonstration(lift_only=True, scene="purple")
        self.assertEqual(len(record["targets_rad"]), 50)
        self.assertTrue(record["metrics"]["grasped_lift_3cm"])
        self.assertFalse(record["metrics"]["success"])

    def test_hold_measures_only_the_current_two_jaw_lift(self):
        record = demonstration()
        with SO101Sim() as sim:
            for target in record["targets_rad"][:64]:
                sim.step(target)
            for _ in range(86):
                sim.step(target)
            self.assertGreater(sim.hold_seconds, 2.8)
            self.assertEqual(sim.metrics()["hold_seconds"], sim.hold_seconds)
            for _ in range(15):
                sim.step([*target[:5], .6])
            self.assertTrue(sim.metrics()["grasped_lift_3cm"])
            self.assertEqual(sim.hold_seconds, 0.)
            sim.reset()
            self.assertFalse(sim.metrics()["grasped_lift_3cm"])
            self.assertEqual(sim.hold_seconds, 0.)

    def test_rejects_invalid_joint_targets(self):
        with SO101Sim() as sim:
            for values in ([0] * 5, [np.nan] * 6, [90] * 6):
                with self.assertRaises(ValueError):
                    sim.step(values)
            self.assertEqual(sim.metrics()["frames"], 0)

    def test_reset_real_motion_and_timing(self):
        with SO101Sim(fps=29) as sim:
            initial = sim.state
            for _ in range(29):
                sim.step((.4, *HOME[1:]))
            self.assertAlmostEqual(sim.state[0], .4, places=2)
            self.assertAlmostEqual(sim.metrics()["seconds"], 1)
            self.assertFalse(sim.metrics()["success"])
            sim.reset(cube_xy_m=(.252, -.006))
            np.testing.assert_array_equal(sim.state, initial)
            self.assertEqual(sim.metrics()["cube_xyz_m"][:2], [.252, -.006])
            self.assertEqual(sim.metrics()["frames"], 0)


if __name__ == "__main__":
    unittest.main()
