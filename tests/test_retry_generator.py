"""Isolate the sequential update, data split, and saved movement behavior."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from weight_space_decoder.expanded_generator import load_generator, save_generator
from weight_space_decoder.generated_movement import flat_size, predict, unpack
from weight_space_decoder.hybrid_text import WIDTH
from weight_space_decoder.retry_generator import (
    RetryGenerator, adjust_pickup, check_split, directions, fit_pickup, fit_task, shift_means,
)


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(38)
        self.model = RetryGenerator(features=64, hidden=24, width=16, decoder=16, camera=True).eval()
        self.model.decoder.units.fill_(.01)
        self.model.feedback_units.fill_(.01)

    def test_shift_is_camera_independent_and_preserves_transfer(self):
        flat = torch.randn(2, flat_size(True)) * .01
        for name, value in unpack(flat).items():
            if name.endswith("scale"):
                value.fill_(1.)
        x = torch.randn(2, 10, 18)
        delta = torch.randn(2, 150, 6)
        expected = predict(flat, x) + delta[:, None]
        torch.testing.assert_close(predict(shift_means(flat, delta), x), expected)

    def test_rejects_swapped_or_repeated_starts(self):
        seeds = torch.tensor([[100, 101, 102, 103, 104, 105, 106, 107, 600, 601]])
        check_split(seeds, 100)
        with self.assertRaises(ValueError):
            check_split(seeds.flip(1), 100)
        seeds[0, 1] = 100
        with self.assertRaises(ValueError):
            check_split(seeds, 100)

    def test_tuning_can_only_scale_the_eight_example_fit(self):
        error = torch.ones(2, 10, 150, 6)
        error[:, 8:, :62] = .51
        error[:, 8:, 62:] = -100.
        expected = torch.zeros(2, 150, 6)
        expected[:, :62] = .5
        torch.testing.assert_close(fit_task(error), expected)
        error[:, 8:] = 500.
        torch.testing.assert_close(fit_task(error), torch.ones_like(expected))

    def test_camera_learns_from_train_views_and_rejects_bad_slopes(self):
        flat = torch.zeros(2, flat_size(True))
        w = unpack(flat)
        for name, value in w.items():
            if name.endswith("scale"):
                value.fill_(1.)
        w["pickup.basis"][:, 0, 0] = 1
        x = torch.zeros(2, 10, 18)
        x[:, :, 6] = torch.arange(10) - 3.5
        target = torch.zeros(2, 10, 150, 6)
        target[:, :, 0, 0] = x[:, :, 6]
        target[1, 8:, 0, 0].neg_()
        update = fit_pickup(flat, x, target)
        self.assertTrue(update[0].any())
        self.assertFalse(update[1].any())
        y = predict(adjust_pickup(flat, update), x)
        self.assertLess(float((target[0] - y[0]).abs().max()), .15)
        target[0, 8:, 0, 0] *= 1.2
        torch.testing.assert_close(fit_pickup(flat, x, target), update)

    @torch.no_grad()
    def test_sequential_edits_and_reload(self):
        model = self.model
        texts = torch.randn(6, WIDTH)
        contexts = torch.cat((model.normalize(texts), model.encode(texts)), dim=1)
        dual = directions(model, contexts)
        targets = torch.zeros(len(texts), model.update.out_features)
        for part in (slice(0, 1), slice(1, 3)):
            targets[part] = torch.randn_like(targets[part]) * .03
            model.update.weight.addmm_(targets[part].T, dual[part])
            torch.testing.assert_close(model.update(model.features(contexts)), targets)
        # A far-off context must not trigger an arbitrary unseen movement edit.
        self.assertLess(model.features(contexts * 100).norm().item(), 1e-6)
        self.assertEqual([k for k, p in model.named_parameters() if p.requires_grad], ["update.weight"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            save_generator(model, path)
            restored = load_generator(path)
            for a, b in zip(model.generate(texts), restored.generate(texts), strict=True):
                torch.testing.assert_close(a, b)
            torch.testing.assert_close(restored(texts), torch.stack([v[0] for v in model.generate(texts)]))


if __name__ == "__main__":
    unittest.main()
