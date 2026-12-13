"""Alignment must preserve every movement, including its final 88 commands."""

import unittest

import torch

from weight_space_decoder.expanded_align import align
from weight_space_decoder.generated_movement import flat_size, predict, unpack


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(971)
        self.w = torch.randn(3, flat_size(), generator=rng) * .06
        d = unpack(self.w)
        d["pickup.x_scale"].abs_().add_(.2)
        d["pickup.y_scale"].abs_().mul_(.1).add_(.001)
        d["transfer.scale"].abs_().add_(.01)
        d["transfer.coefficients"].mul_(.1)
        self.y = torch.randn(3, 50, 150, 6, generator=rng)
        self.x = torch.randn(3, 11, 18, generator=rng)

    def test_normalizers_and_predictions(self):
        scales = unpack(self.w)["pickup.x_scale"]
        scales[:, 7] = 1e20
        scales[:, 8] = torch.tensor([1e20, 21., 35.])
        original = self.w.clone()
        aligned = align(self.w, self.y)
        self.assertTrue(torch.equal(original, self.w))
        d = unpack(aligned)
        self.assertTrue(aligned.isfinite().all())
        self.assertTrue((d["pickup.x_scale"][:, 7] == 1.).all())
        self.assertEqual(d["pickup.x_scale"][0, 8], 21.)
        active = scales < 1e19
        self.assertTrue(torch.equal(d["pickup.x_scale"][active], scales[active]))
        for key in ("pickup.linear.weight", "pickup.residual.0.weight"):
            self.assertFalse(d[key].mT[~active].any())
        self.assertTrue((d["pickup.y_scale"] == .01).all())
        self.assertTrue((d["transfer.scale"] == .01).all())
        anchor = torch.cat((d["pickup.y_mean"][:, 32, :4], d["pickup.y_mean"][:, 61]), 1)
        self.assertTrue(torch.equal(d["transfer.center"], anchor))
        torch.testing.assert_close(predict(aligned, self.x), predict(original, self.x),
                                   rtol=1e-5, atol=1e-6)

    def test_permuted_and_flipped_components_align_to_same_weights(self):
        # Reverse the axes and negate alternate ones. Changing both the basis
        # and the score heads leaves the physical pickup exactly equivalent.
        self.w[1].copy_(self.w[0])
        for key, value in unpack(self.w).items():
            if key == "pickup.basis" or key.startswith(("pickup.linear.", "pickup.residual.6.")):
                value[1].copy_(value[0].flip(0))
                value[1, ::2].neg_()
        aligned = align(self.w, self.y)
        torch.testing.assert_close(aligned[0], aligned[1], rtol=1e-5, atol=1e-6)

    def test_rejects_mismatched_demonstrations(self):
        with self.assertRaises(ValueError):
            align(self.w, self.y[:2])
