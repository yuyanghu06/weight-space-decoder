import unittest

import torch

from weight_space_decoder.grasp_camera_evaluate import Aim, blend_weights


class CameraAimTests(unittest.TestCase):
    def setUp(self):
        self.states = torch.zeros(2, 6)
        self.images = torch.zeros(2, 256, 256, 3, dtype=torch.uint8)
        self.draws = torch.zeros(2, 8, 50, 6)
        self.goal = torch.tensor([[.12, .2, .3, .4], [-.05, .14, .21, .16]])

    def test_placement_and_hold_timing(self):
        weights = blend_weights(False)
        self.assertEqual(weights.shape, (150, 4))
        self.assertTrue(torch.all(weights[0] == 0))
        self.assertTrue(torch.all(weights[31:44] == 1))
        self.assertTrue(torch.all(weights[61:, 1:] == 0))
        self.assertTrue(torch.all(weights[88:] == 0))
        self.assertTrue(torch.all(blend_weights(True)[17:, 0] == 1))

    def test_wrist_only_changes_pan(self):
        estimate = torch.tensor([21.12, -21.12])
        adjust = Aim(lambda x: estimate, "wrist", False)
        shifted = adjust(0, self.states, self.images, self.draws).mean(1)
        torch.testing.assert_close(shifted[:, 32, 0], -torch.asin(estimate.double() / 211.2))
        self.assertTrue(torch.all(shifted[:, :, 1:] == 0))
        later = adjust(100, self.states, self.images, self.draws + .03)
        torch.testing.assert_close(later, (self.draws + .03).double())

    def test_reach_changes_four_angles_only_and_observes_again(self):
        calls = []

        def predict(inputs):
            calls.append(inputs.shape)
            return self.goal

        for mode in ("reach", "refresh"):
            with self.subTest(mode=mode):
                calls.clear()
                adjust = Aim(predict, mode, False)
                start = adjust(0, self.states, self.images, self.draws).mean(1)
                torch.testing.assert_close(start[:, 32, :4], self.goal.double())
                self.assertTrue(torch.all(start[:, :, 4:] == 0))
                new_draws = self.draws + .11
                later = adjust(50, self.states, self.images, new_draws).mean(1)
                raw = new_draws.mean(1).double()
                if mode == "refresh":
                    torch.testing.assert_close(later[:, 0, :4], start[:, -1, :4])
                    torch.testing.assert_close(later[:, 11:], raw[:, 11:])
                else:
                    torch.testing.assert_close(later[:, 0, 0], raw[:, 0, 0] + self.goal[:, 0])
                    torch.testing.assert_close(later[:, 38:], raw[:, 38:])
                torch.testing.assert_close(later[:, :, 4:], raw[:, :, 4:])
                torch.testing.assert_close(adjust(100, self.states, self.images, new_draws).mean(1), raw)
                self.assertEqual(calls, [(2, 18)])
