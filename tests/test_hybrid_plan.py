"""Check the full planner's dimensions on meta and its behavior on a small CPU model."""

import math
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder.hybrid_plan import DiffusionPlanner


class DiffusionPlannerTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            self.model = DiffusionPlanner(text=7, plan=4, hidden=16, width=12, blocks=2, denoise_blocks=2)
            self.text = torch.randn(3, 7)
            self.noise = torch.randn(3, 4)
            self.clean = torch.randn(3, 4)

    def test_default_dimensions_without_allocating_weights(self):
        with torch.device("meta"):
            model = DiffusionPlanner()
            self.assertEqual(sum(p.numel() for p in model.parameters()), 64_917_408)
            text = torch.empty(3, 384)
            self.assertEqual(model.condition(text).shape, (3, 512))
            self.assertEqual(model.sample(text, torch.empty(3, 32)).shape, (3, 32))

    def test_denoiser_uses_prompt_noise_and_time(self):
        condition = self.model.condition(self.text)
        theta = torch.tensor([[.1], [.4], [.9]])
        prediction = self.model.denoise(self.noise, theta, condition)
        for noisy, angle, context in [
            (-self.noise, theta, condition),
            (self.noise, theta + .2, condition),
            (self.noise, theta, condition.roll(1, 0)),
        ]:
            changed = self.model.denoise(noisy, angle, context)
            self.assertFalse(torch.allclose(prediction, changed))

    def test_objective_matches_cosine_corruption_and_clean_plan_loss(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            theta = torch.rand(3, 1) * (math.pi / 2)
            noisy = theta.cos() * self.clean + theta.sin() * torch.randn_like(self.clean)
            prediction = self.model.denoise(noisy, theta, self.model.condition(self.text))
            torch.manual_seed(17)
            loss = self.model.objective(self.clean, self.text)
        self.assertEqual(loss.shape, ())
        torch.testing.assert_close(loss, (prediction - self.clean).square().mean())
        loss.backward()
        for name, param in self.model.named_parameters():
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.norm(), 0, name)

    def test_sampling_matches_ddim_and_conditions_once(self):
        with patch.object(self.model, "condition", wraps=self.model.condition) as condition, \
                patch.object(self.model, "denoise", wraps=self.model.denoise) as denoise:
            result = self.model.sample(self.text, self.noise, steps=4)
        self.assertEqual(condition.call_count, 1)
        self.assertEqual(denoise.call_count, 4)
        context = self.model.condition(self.text)
        state = self.noise
        for i, call in enumerate(denoise.call_args_list):
            angle = (4 - i) * math.pi / 8
            following = angle - math.pi / 8
            theta = torch.full((3, 1), angle)
            torch.testing.assert_close(call.args, (state, theta, context))
            clean = self.model.denoise(state, theta, context)
            residual = (state - math.cos(angle) * clean) / math.sin(angle)
            state = math.cos(following) * clean + math.sin(following) * residual
        torch.testing.assert_close(result, state)
        torch.testing.assert_close(result, self.model.sample(self.text, self.noise, steps=4))
        self.assertFalse(torch.allclose(result, self.model.sample(self.text, self.noise, steps=1)))
        with self.assertRaises(ValueError):
            self.model.sample(self.text, self.noise, steps=0)

    def test_sampler_cannot_bypass_denoiser(self):
        with patch.object(self.model, "denoise", return_value=torch.zeros_like(self.noise)):
            torch.testing.assert_close(self.model.sample(self.text, self.noise), torch.zeros_like(self.noise))

    def test_gradients_flow_through_all_sampling_steps(self):
        text, noise = self.text.requires_grad_(), self.noise.requires_grad_()
        states = []
        handle = self.model.out.register_forward_hook(lambda _module, _inputs, output: states.append(output))
        self.addCleanup(handle.remove)
        sample = self.model.sample(text, noise)
        self.assertEqual(len(states), 8)
        loss = (sample - self.clean).square().mean()
        gradients = torch.autograd.grad(loss, [text, noise, *states, *self.model.parameters()])
        for grad in gradients:
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm(), 0)
