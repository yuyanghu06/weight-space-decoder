"""Check when a direction becomes available and what the two image corrections see."""

import unittest

import numpy as np
import torch

from weight_space_decoder.grasp_aim import correction, fit
from weight_space_decoder.grasp_table import saturation_filter
from weight_space_decoder.grasp_transfer_evaluate import PickupOnly


class MovementTests(unittest.TestCase):
    def test_pickup_and_turn_use_only_the_first_two_observations(self):
        states = torch.zeros(2, 6)
        images = torch.zeros(2, 256, 256, 3, dtype=torch.uint8)
        expected = torch.randn(2, 62, 6, generator=torch.Generator().manual_seed(11))
        draws = torch.randn(2, 8, 50, 6, generator=torch.Generator().manual_seed(37))
        curve = PickupOnly(lambda inputs: expected)
        first = curve(0, states, images, draws)
        second = curve(50, states, images, draws)
        torch.testing.assert_close(first[:, 0], expected[:, :50].double())
        torch.testing.assert_close(second[:, 0, :12], expected[:, 50:].double())
        untouched = draws.mean(1).double()[:, 39:]
        torch.testing.assert_close(second[:, 0, 39:], untouched)
        torch.testing.assert_close(curve.pan, untouched[:, :, 0].mean(1))
        self.assertIs(curve(100, states, images, draws), draws)

    def test_saturation_filter_preserves_input_and_respects_gripper_boundary(self):
        image = np.full((256, 256, 3), (200, 160, 145), dtype=np.uint8)
        image[0, 0] = [30, 42, 240]
        image[0, 1] = [100, 39, 39]
        image[0, 2] = [100, 40, 40]
        image[0, 3] = [24, 0, 0]
        original = image.copy()
        result = saturation_filter(image)
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(result[0, :2], original[0, :2])
        self.assertFalse(result[0, 2:].any())
        self.assertFalse(result[1:172].any())
        np.testing.assert_array_equal(result[172:], original[172:])

    def test_late_camera_correction_fits_in_radians_and_limits_large_changes(self):
        rows = [dict(inputs=np.array([x, 1.]), target=.1 * x) for x in (-2., -1., 1., 2.)]
        model, residual = fit(rows, 1.)
        self.assertLess(residual, 1e-10)
        self.assertAlmostEqual(correction(model, np.array([1., 1.])), .08)
        self.assertEqual(correction(model, np.array([-20., 1.])), -.30)
        self.assertEqual(correction(model, np.array([20., 1.])), .30)
