"""Exercise the whole path from a frozen embedding through standalone policy export."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from weight_space_decoder.generated_movement import load_policy, save_policy, unpack
from weight_space_decoder.hybrid_generator import HybridGenerator, load_generator, save_generator
from weight_space_decoder.hybrid_text import WIDTH


class HybridGeneratorTest(unittest.TestCase):
    def test_production_size_excludes_the_text_encoder(self):
        with torch.device("meta"):
            model = HybridGenerator()
        def count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)
        self.assertEqual(count(model.planner), 75_646_592)
        self.assertEqual(count(model.decoder), 24_353_408)
        self.assertEqual(count(model), 100_000_000)

    def test_end_to_end_gradients_and_export(self):
        model = HybridGenerator(hidden=24, width=16, decoder=12)
        # In a real run these offsets come from the 144 training policies.
        for name, field in unpack(model.decoder.mean[None]).items():
            if name.endswith("scale"):
                field.fill_(1)
        text = torch.randn(2, WIDTH)
        steps = []
        model.planner.noisy.register_forward_hook(lambda *_: steps.append("plan"))
        model.decoder.cell.register_forward_hook(lambda *_: steps.append("write"))
        weights = model(text)
        self.assertEqual(steps, ["plan"] * 8 + ["write"] * 8)
        self.assertEqual(weights.shape, (2, 25_576))
        weights.square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
            self.assertGreater(p.grad.abs().sum(), 0, name)
        with TemporaryDirectory() as tmp:
            generator, policy = Path(tmp) / "model.pt", Path(tmp) / "movement.safetensors"
            save_generator(model, generator)
            loaded = load_generator(generator)
            self.assertFalse(loaded.training)
            with torch.no_grad():
                restored = loaded(text)
            torch.testing.assert_close(restored, weights, rtol=0, atol=0)
            save_policy(restored[0], policy)
            torch.testing.assert_close(load_policy(policy), weights[0], rtol=0, atol=0)
