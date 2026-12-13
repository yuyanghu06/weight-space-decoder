"""Exercise the expanded architecture without downloading text encoders or training files."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder.expanded_generator import (
    ExpandedGenerator, coordinates, load_generator, save_generator,
)
from weight_space_decoder.expanded_reward import simulate
from weight_space_decoder.expanded_train import batch_loss, epoch_examples
from weight_space_decoder.generated_movement import flat_size, unpack
from weight_space_decoder.hybrid_text import WIDTH


class ExpandedGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(27)
        self.model = ExpandedGenerator(hidden=24, width=16, decoder=16)
        self.model.decoder.units.fill_(.01)
        self.model.feedback_units.fill_(.01)

    def test_scales_and_relative_center_roundtrip(self):
        flat = torch.randn(2, flat_size(True))
        for key, value in unpack(flat).items():
            if key.endswith('scale'):
                value.exp_()
        torch.testing.assert_close(coordinates(coordinates(flat), inverse=True), flat)

    def test_checkpoint_and_learned_continuation(self):
        texts = torch.randn(2, WIDTH)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'generator.pt'
            save_generator(self.model, path)
            model = load_generator(path)
            torch.testing.assert_close(model(texts), self.model(texts))
            first = model.encode(texts)
            first[:, -1] = torch.tensor([-.7, .7])
            with patch.object(model, 'encode', return_value=first):
                single, pair = model.generate(texts)
            self.assertEqual(single.shape, (1, flat_size(True)))
            self.assertEqual(pair.shape, (2, flat_size(True)))
            second = model.segment_plan(texts[1:], torch.ones(1))
            torch.testing.assert_close(pair[1:], model.decode(second))

    def test_every_segment_and_alternative_appears(self):
        data = dict(weights=torch.zeros(3, 1), old=torch.arange(10).view(1, 10, 1),
                    new=torch.arange(10, 18).view(2, 4, 1))
        seen = [set(), set(), set()]
        for epoch in range(1, 10):
            indices, vectors = epoch_examples(data, epoch)
            self.assertEqual(sorted(indices.tolist()), [0, 0, 1, 1, 2, 2])
            for i, v in zip(indices, vectors, strict=True):
                seen[i].add(v.item())
        self.assertEqual(seen, [set(range(10)), set(range(10, 14)), set(range(14, 18))])

    def test_both_losses_reach_planner_and_decoder(self):
        data = dict(position=torch.tensor([0., 1.]), weights=torch.randn(2, flat_size(True)),
                    plan=torch.randn(2, 32), x=torch.randn(2, 50, 18), y=torch.randn(2, 50, 150, 6))
        for weight in (True, False):
            self.model.zero_grad(set_to_none=True)
            loss = batch_loss(self.model, data, torch.arange(2), torch.randn(2, WIDTH), weight, .03)
            loss.backward()
            for p in (self.model.planner.text[0].weight, self.model.planner.out[-1].weight,
                      self.model.decoder.heads[0].weight, self.model.decoder.heads[-1].weight):
                self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0)

    def test_rewards_cannot_report_a_positive_failure(self):
        array = np.zeros((1, flat_size(True)), dtype=np.float32)
        with patch('weight_space_decoder.expanded_reward.evaluate',
                   return_value={'success':False, 'reward':.25}):
            with self.assertRaises(ValueError):
                simulate(({'id':'example'}, 10, [array]))
