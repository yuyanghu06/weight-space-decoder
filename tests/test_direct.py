"""Offline checks on the learned encoder and direct factor generator."""

import unittest

import torch

from weight_space_decoder.adapters import AdapterSchema, LayerSpec
from weight_space_decoder.direct import DirectGenerator, WeightEncoder, sketch


class DirectTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.schema = AdapterSchema(
            "sample", "one", tuple(LayerSpec(f"layer{j}", 11, 9, 3) for j in range(4))
        )
        self.weights = [torch.randn(5, 3, 20) for _ in self.schema.layers]

    def test_representation_respects_shared_layers_and_rotations(self):
        for x in self.weights[:-1]:
            x[1] = x[0]
        enc = WeightEncoder(4)
        x, _, sims = sketch(self.weights, self.schema)
        plan, code = enc(x)
        torch.testing.assert_close(code[0, :-1], code[1, :-1])
        self.assertFalse(torch.equal(code[0, -1], code[1, -1]))
        self.assertFalse(torch.equal(plan[0], plan[1]))
        torch.testing.assert_close(sims[:-1, 0, 1], torch.ones(3))
        rotation = torch.linalg.qr(torch.randn(3, 3)).Q
        rotated, _, similar = sketch([rotation @ w for w in self.weights], self.schema)
        torch.testing.assert_close(rotated, x, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(similar, sims, atol=1e-5, rtol=1e-5)
        enc.objective(x, sims).backward()
        self.assertTrue(all(p.grad.norm() > 0 for p in enc.parameters()))

    def test_writers_and_planner_are_differentiable(self):
        net = DirectGenerator(self.schema, text_size=7)
        text = torch.randn(2, 7)
        noise = torch.randn(2, 32)
        y = net(text, noise)
        self.assertEqual(len(y), 4)
        self.assertEqual(y[0].shape, (2, 3, 20))
        self.assertFalse(torch.equal(y[0][0], y[0][1]))
        sum(v.square().mean() for v in y).backward()
        for p in [
            net.planner.out[-1].weight,
            net.cell.weight_ih,
            net.code,
            *(w.weight for w in net.writers),
        ]:
            self.assertGreater(p.grad.norm().item(), 0)
        with torch.no_grad():
            # The fourth layer depends on the first decoded layer code.
            net.code[0].zero_()
            self.assertFalse(torch.equal(net(text, noise)[-1], y[-1]))
