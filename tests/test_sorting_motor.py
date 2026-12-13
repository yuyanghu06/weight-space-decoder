"""Check the movement weights separately from visual detection and color matching."""

import unittest
from importlib.util import find_spec

import numpy as np

from weight_space_decoder.skill_sort import Scene as Teacher
from weight_space_decoder.skill_sort import tasks
from weight_space_decoder.so101 import ASSETS, HOME, LIMITS
from weight_space_decoder.sorting_layouts import layout
from weight_space_decoder.sorting_motor import (
    DIM,
    _demonstration,
    features,
    fit,
    predict,
)
from weight_space_decoder.sorting_physics import Scene
from weight_space_decoder.synthetic_scene import _table_xy


class MotorTests(unittest.TestCase):
    def test_entire_movement_comes_from_supplied_weights_and_respects_joint_limits(self):
        inputs = ([.23, -.04], [.08, .20], HOME)
        x = features(*inputs)
        self.assertEqual(x.shape, (DIM,))
        self.assertEqual(x[0], 1.)
        weights = np.zeros((DIM, 900), dtype=np.float32)
        np.testing.assert_array_equal(predict(weights, *inputs), np.zeros((150, 6)))
        weights[0] = np.linspace(-4., 4., 900)
        expected = np.clip(weights[0].reshape(150, 6), *np.array(LIMITS).T)
        np.testing.assert_allclose(predict(weights, *inputs), expected, atol=1e-6)


@unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(),
                     "Needs MuJoCo and the pinned SO-101 meshes")
class LearnedMotorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = fit()

    def test_held_out_commands_match_the_offline_teacher(self):
        self.assertEqual(self.weights.dtype, np.float32)
        self.assertEqual(self.weights.shape, (DIM, 900))
        rng = np.random.default_rng(399217)
        with Teacher(tasks()[1], 174) as sim:
            for _ in range(32):
                item = _table_xy(rng.uniform(-.58, .58), rng.uniform(.191, .221))
                box = _table_xy(rng.choice((-1, 1)) * rng.uniform(.90, 1.63), rng.uniform(.19, .22))
                state = HOME + rng.uniform(-.02, .02, 6)
                expected = _demonstration(sim, item, box, state)
                actions = predict(self.weights, item, box, state)
                np.testing.assert_allclose(actions, expected, atol=.002)
                np.testing.assert_allclose(actions[-1], HOME, atol=1e-6)

    def test_continuous_placement_in_walled_bins(self):
        # Supply exact coordinates here to isolate motor error from camera error.
        # Keep the world running across all picks, including the return home.
        for index in (2, 6):
            task = layout("pilot", index)
            with self.subTest(index=index), Scene(task) as sim:
                for item, target in zip(task["items"], sim.targets, strict=True):
                    box = task["boxes"][target]
                    for action in predict(self.weights, item["xy"], box["xy"], sim.state):
                        sim.step(action)
                result = sim.metrics()
                self.assertEqual(result["frames"], 150 * len(task["items"]))
                self.assertTrue(result["success"], result)
                for obj in result["objects"]:
                    self.assertTrue(obj["grasped_lift_3cm"])
                    self.assertLess(obj["final_distance_m"], .01)
