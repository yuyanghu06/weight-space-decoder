"""Direct weight generation, end-to-end gradients and validation stopping."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn.functional import pad

from weight_space_decoder.generated_movement import flat_size, load_policy, predict, unpack
from weight_space_decoder.movement_generator import (
    LATENT, MovementGenerator, generate, load_generator, save_generator,
)
from weight_space_decoder.movement_train import Plateau, initialize, motion_loss, weight_loss
from weight_space_decoder.movement_feedback import solve


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(124)
        self.vectors = torch.randn(16, 768, generator=rng)
        self.targets = .02 * torch.randn(16, flat_size(), generator=rng)
        for k, value in unpack(self.targets).items():
            if k.endswith("scale"):
                value.fill_(1.)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            self.model = MovementGenerator()
            initialize(self.model, {"weights": self.targets, "embedding": self.vectors})

    def test_motion_and_weight_losses_reach_pickup_and_encoder(self):
        flat = self.model(self.vectors[:3])
        flat.retain_grad()
        rng = torch.Generator().manual_seed(128)
        x = torch.randn(3, 2, 18, generator=rng)
        target = torch.randn(3, 2, 150, 6, generator=rng)
        loss = motion_loss(predict(flat, x), target)
        loss.backward(retain_graph=True)
        for name, grad in unpack(flat.grad).items():
            self.assertTrue(grad.isfinite().all() and grad.count_nonzero(), name)
        for param in self.model.encoder.parameters():
            self.assertGreater(param.grad.abs().sum(), 0)
        flat.grad.zero_()
        weight_loss(self.model, flat, self.targets[:3]).backward()
        self.assertGreater(flat.grad.abs().sum(), 0)

    def test_complete_export_needs_only_prompt_and_generator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.model.feedback = torch.nn.Linear(LATENT, 776)
            save_generator(self.model, root / "generator.pt")
            reloaded = load_generator(root / "generator.pt")
            for i in range(2):
                vector = self.vectors[i:i+1]
                prompt = f"free text {i}"
                with patch("weight_space_decoder.movement_generator.embed_prompts",
                           return_value=vector) as embed:
                    generate(root / "generator.pt", prompt, root / str(i))
                embed.assert_called_once_with([prompt])
                self.assertTrue(torch.equal(load_policy(root / str(i)), reloaded(vector)[0]))
            outputs = unpack(torch.stack([load_policy(root / str(i)) for i in range(2)]))
            for key in ("pickup.linear.weight", "pickup.residual.0.weight",
                        "transfer.coefficients", "feedback.weight"):
                self.assertFalse(torch.equal(*outputs[key].unbind()), key)

    def test_validation_stops_after_plateau_and_keeps_lowest_score(self):
        stop = Plateau(3, .01)
        for i, score in enumerate([.5, .4, .401, .398, .401]):
            stop.observe(score, i)
        self.assertEqual((stop.stale, stop.epoch, stop.best), (3, 3, .398))
        with self.assertRaises(FloatingPointError):
            stop.observe(float("nan"), 5)

    def test_camera_projection_matches_explicit_ridge(self):
        rng = torch.Generator().manual_seed(320)
        x, z, y = [torch.randn(*shape, generator=rng, dtype=torch.double)
                   for shape in ((24, 4), (24, 3), (24,))]
        w = solve(x, z, y, 1., .3)
        predicted = (pad(z, (0, 1), value=1.) @ w.double().T * pad(x, (0, 1), value=1.)).sum(1)
        def normalized(v):
            return (v - v.mean(0)) / v.std(0, correction=0)
        features = torch.einsum("bi,bj->bij", pad(normalized(x), (0, 1), value=1.),
                                pad(normalized(z)/3**.5, (0, 1), value=1.)).flatten(1)
        explicit = torch.linalg.solve(features.T @ features + .3 * torch.eye(20), features.T @ y)
        torch.testing.assert_close(predicted, features @ explicit, rtol=1e-5, atol=1e-6)
