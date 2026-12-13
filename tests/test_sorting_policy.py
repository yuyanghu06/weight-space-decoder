"""Exercise learned color selection, camera-only decisions and exact saved replay."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from weight_space_decoder import sorting_policy as policy
from weight_space_decoder.so101 import ASSETS, HOME
from weight_space_decoder.sorting_layouts import layout
from weight_space_decoder.sorting_motor import DIM, fit
from weight_space_decoder.sorting_physics import Scene


class CameraOnly:
    """Expose no layout, object count, coordinates, contacts or intermediate scores."""

    def __init__(self):
        self.state = np.asarray(HOME)
        self.steps = 0
        self.scores = []

    def image(self):
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def step(self, action):
        self.steps += 1
        self.state = action.copy()

    def metrics(self):
        self.scores.append(self.steps)
        return {"frames": self.steps}


class SortingPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = policy.fit_selector()

    def setUp(self):
        self.weights = {
            "selector": self.selector,
            "calibration": np.zeros(4, np.float32),
            "motor": np.zeros((DIM, 900), np.float32),
        }
        self.items = np.array(
            [[0.23, 0.06, 1.0, 0.05, 0.05], [0.23, -0.06, 0.05, 1.0, 0.05]]
        )
        self.boxes = np.array(
            [[0.07, 0.19, 0.05, 1.0, 0.05], [0.13, 0.19, 1.0, 0.05, 0.05]]
        )

    def test_save_load_enforces_kind_names_dtypes_shapes_and_finiteness(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sort.safetensors"
            policy.save(path, self.weights)
            loaded = policy.load(path)
            for name, value in self.weights.items():
                np.testing.assert_array_equal(value, loaded[name])
            save_file(self.weights, path, metadata={"kind": "other"})
            with self.assertRaises(ValueError):
                policy.load(path)
            for changes in (
                {"extra": self.selector.copy()},
                {"selector": self.selector[:-1]},
                {"motor": np.zeros((DIM, 900))},
                {"calibration": np.full(4, np.nan, np.float32)},
            ):
                weights = self.weights | changes
                with self.assertRaises(ValueError):
                    policy.save(path, weights)
                save_file(weights, path, metadata={"kind": policy.KIND})
                with self.assertRaises(ValueError):
                    policy.load(path)

    def test_choose_shorter_matching_pair_and_apply_both_camera_offsets(self):
        self.weights["calibration"][:] = [0.001, 0.002, -0.001, -0.002]
        with patch.object(policy, "detect", return_value=(self.items, self.boxes)):
            item, box = policy._select(None, self.weights)
            np.testing.assert_allclose(item, [0.231, 0.062])
            np.testing.assert_allclose(box, [0.129, 0.188])
            self.weights["selector"] = np.zeros_like(self.selector)
            self.assertIsNone(policy._select(None, self.weights))
        self.weights["selector"] = self.selector
        with patch.object(
            policy, "detect", return_value=(self.items[:1], self.boxes[:1])
        ):
            self.assertIsNone(policy._select(None, self.weights))

    def test_empty_table_holds_current_state_then_reads_score_once(self):
        sim, record = CameraOnly(), {}
        self.assertEqual(policy.rollout(sim, self.weights, record), {"frames": 30})
        self.assertEqual(sim.scores, [30])
        self.assertEqual(record["planned_steps"], 0)
        self.assertEqual(record["camera_frames"], [0])
        self.assertEqual(record["targets_rad"], [list(HOME)] * 30)

    def test_persistent_detection_stops_after_six_attempts(self):
        sim, record = CameraOnly(), {}
        self.weights["motor"][0] = 10.0
        with patch.object(
            policy, "detect", return_value=(self.items, self.boxes)
        ) as detect:
            policy.rollout(sim, self.weights, record)
        self.assertEqual(detect.call_count, 6)
        self.assertEqual(record["camera_frames"], list(range(0, 900, 150)))
        self.assertEqual(record["planned_steps"], 900)
        self.assertEqual(record["clipped_joint_values"], 6 * 900)
        self.assertEqual(sim.scores, [930])

    def test_negative_failures_and_success_bonuses(self):
        failure = {
            "success": False,
            "placed": 0,
            "total": 3,
            "wrong": 0,
            "lifted": 0,
            "distance": 0.20,
            "frames": 480,
        }
        partial = dict(failure, placed=2, lifted=3, distance=0.03)
        self.assertLess(policy.reward(failure), policy.reward(partial))
        self.assertLess(policy.reward(partial), 0.0)
        self.assertLess(policy.reward(dict(partial, wrong=1)), policy.reward(partial))
        self.assertLess(
            policy.reward(dict(partial, distance=0.08)), policy.reward(partial)
        )
        done = dict(partial, placed=3, success=True, distance=0.002)
        self.assertGreater(policy.reward(done), 1.0)
        self.assertGreater(policy.reward(done), policy.reward(dict(done, frames=630)))
        self.assertGreater(
            policy.reward(done), policy.reward(dict(done, distance=0.01))
        )

    @unittest.skipUnless(
        find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
        "Needs MuJoCo and the pinned SO-101 model",
    )
    def test_camera_sort_and_replay_actions_without_a_policy(self):
        self.weights["motor"] = fit(samples=128)
        task = layout("pilot", 0)
        record = {}
        with Scene(task) as sim:
            result = policy.rollout(sim, self.weights, record)
            self.assertTrue(result["success"], result)
            self.assertEqual(record["camera_frames"], [0, 150, 300, 450])
            self.assertEqual(record["planned_steps"], 450)
            self.assertEqual(len(record["targets_rad"]), 480)
            sim.reset()
            for state, action in zip(
                record["states_rad"], record["targets_rad"], strict=True
            ):
                np.testing.assert_array_equal(sim.state, state)
                sim.step(action)
            self.assertEqual(sim.metrics(), result)
