"""Check the cached loss against explicit movement predictions, without downloading weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from weight_space_decoder.behavior import ActionLoss, SmolVLAActionLoss, _OneStep
from weight_space_decoder.sim_fit import HEAD


class ActionLossTests(unittest.TestCase):
    def test_direct_radian_errors_and_gradients(self):
        rng = torch.Generator().manual_seed(27)
        std = torch.tensor([0.33, 0.1, 0.11, 0.13, 0.05, 0.2])
        # 2 starts, 3 draws each, 150 actions per draw.
        x = torch.randn(900, 720, generator=rng, dtype=torch.double)
        a = torch.randn(16, 720, generator=rng) * 0.03
        b = torch.randn(32, 16, generator=rng) * 0.04
        source = (b @ a)[:6].double()
        residuals = {}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            profile = path / "profile.json"
            profile.write_text(
                json.dumps(
                    {"units": "radians", "chunk_size": 50, "action_std": std.tolist()}
                )
            )
            gram = x.T @ x
            for name in ("sim-place", "sim-hold"):
                y = torch.randn(900, 6, generator=rng, dtype=torch.double)
                residuals[name] = y
                save_file(
                    {"gram": gram, "cross": x.T @ y},
                    path / f"{name}.safetensors",
                    metadata={
                        "starts": "[[0,0,0,0],[1,0,1,0]]",
                        "draws_per_start": "3",
                    },
                )
            with patch(
                "weight_space_decoder.behavior.load_adapter",
                return_value={HEAD: (a, b)},
            ):
                loss = ActionLoss(path, path / "teacher", profile)
        for name, y in residuals.items():
            update = (
                torch.randn(32, 720, generator=rng, dtype=torch.double)
                .mul(0.01)
                .requires_grad_()
            )
            actual = loss(name, update)
            direct = ((y - x @ (update[:6] - source).T) * std).square().mean()
            optimum = torch.linalg.lstsq(x, y).solution
            constant = ((y - x @ optimum) * std).square().mean()
            torch.testing.assert_close(
                actual, direct - constant, rtol=1e-10, atol=1e-12
            )
            actual_grad = torch.autograd.grad(actual, update)[0]
            direct_grad = torch.autograd.grad(direct, update)[0]
            torch.testing.assert_close(actual_grad, direct_grad, rtol=1e-9, atol=1e-12)
            self.assertEqual(actual_grad[6:].count_nonzero().item(), 0)
            self.assertLess(loss(name, update - actual_grad).item(), actual.item())
            # The generator passes a differentiable BA product in single precision.
            left, right = b.clone().requires_grad_(), a.clone().requires_grad_()
            loss(name, left @ right).backward()
            for grad in (left.grad, right.grad):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.norm().item(), 0)
        with self.assertRaises(ValueError):
            loss("sim-hold", torch.zeros(6, 720))

    def test_full_sampler_backpropagates_without_mutating_the_base(self):
        class TinyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.action_out_proj = torch.nn.Linear(2, 6, bias=False)
                self.action_out_proj.weight.data.fill_(0.25)

            def sample_actions(self, images, masks, tokens, token_masks, state, noise):
                return self.action_out_proj(noise)

        objective = SmolVLAActionLoss.__new__(SmolVLAActionLoss)
        objective.sampler = _OneStep(TinyPolicy().requires_grad_(False))
        weight = objective.sampler.model.action_out_proj.weight
        original = weight.clone()
        objective.weights = {HEAD: weight}
        objective.inputs = (None, None, None, None, None, torch.ones(1, 50, 2))
        objective.std = torch.arange(1.0, 7.0)
        objective.mean = torch.ones(6)
        objective.targets = torch.zeros(50, 6)
        a = torch.ones(1, 2, requires_grad=True)
        b = torch.ones(6, 1, requires_grad=True)
        value = objective({HEAD: (a, b)})
        torch.testing.assert_close(value, (2.5 * objective.std + 1).square().mean())
        value.backward()
        for grad in (a.grad, b.grad):
            self.assertGreater(grad.norm().item(), 0)
        self.assertIsNone(weight.grad)
        self.assertTrue(
            torch.equal(original, objective.sampler.model.action_out_proj.weight)
        )


if __name__ == "__main__":
    unittest.main()
