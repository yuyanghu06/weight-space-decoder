"""Small synthetic checks of the geometry inputs and shared movement regression."""

import unittest

import numpy as np

from weight_space_decoder.general_motor import DIM, features, fit
from weight_space_decoder.so101 import HOME


class GeneralMotorTests(unittest.TestCase):
    def setUp(self):
        self.item = np.array(
            [0.22, 0.02, 0.014, 0.014, 0.016, 0.014, 0.0, 1.0, 0.2, 0.1]
        )
        self.target = np.array(
            [0.18, -0.15, 0.001, 0.04, 0.04, 0.001, 0.0, 0.2, 0.8, 0.1]
        )

    def test_pair_geometry_and_starting_angles_determine_the_row(self):
        original = features(self.item, self.target, HOME)
        self.assertEqual(original.shape, (DIM,))
        self.assertEqual(original.dtype, np.float64)
        self.assertEqual(original[0], 1.0)
        self.item[7:] = self.target[7:]
        np.testing.assert_array_equal(features(self.item, self.target, HOME), original)
        for row in (self.item, self.target):
            for col in range(7):
                with self.subTest(column=col):
                    saved = row[col]
                    row[col] += 0.001
                    self.assertFalse(
                        np.array_equal(features(self.item, self.target, HOME), original)
                    )
                    row[col] = saved
        moved = features(self.item, self.target, HOME + np.full(6, 0.01))
        self.assertEqual(np.count_nonzero(original != moved), 6)

    def test_signed_push_direction_and_dial_rotation(self):
        for sign in (-1, 1):
            heading = sign * 1.8
            self.target[:2] = self.item[:2] + 0.08 * np.array(
                [np.cos(heading), np.sin(heading)]
            )
            self.item[6] = sign * (np.pi - 0.1)
            self.target[6] = -sign * (np.pi - 0.1)
            row = features(self.item, self.target, HOME)
            self.assertAlmostEqual(row[47], heading)
            self.assertAlmostEqual(row[43], sign * 0.2)

    def test_hold_and_constant_columns_allow_an_exact_offset(self):
        # Only one joint varies, leaving the other inputs constant or absent.
        states = np.tile(HOME, (5, 1))
        states[:, 0] = np.linspace(-0.02, 0.02, 5)
        x = np.stack([features(self.item, None, state) for state in states])
        offset = np.linspace(-0.8, 0.8, 900)
        y = offset + states[:, :1]
        matrix = fit(x, y)
        self.assertEqual(matrix.shape, (DIM, 900))
        self.assertEqual(matrix.dtype, np.float32)
        self.assertTrue(np.isfinite(matrix).all())
        probe = np.asarray(HOME)
        probe[0] = 0.005
        prediction = features(self.item, None, probe) @ matrix
        np.testing.assert_allclose(prediction, offset + 0.005, atol=1e-6)
