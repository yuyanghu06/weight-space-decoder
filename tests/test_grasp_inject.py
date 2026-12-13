import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from weight_space_decoder.grasp_inject import grasp_inject


class ToyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(7, 3, padding_idx=0)
        self.patch = nn.Conv2d(2, 3, (2, 3), stride=(1, 2), padding=1, padding_mode="reflect")
        self.state = nn.Linear(5, 3)
        self.action = nn.Linear(3, 2)

    def forward(self, tokens, pixels, joints):
        states = self.state(input=joints)
        vision = self.patch(pixels).mean(dim=(-2, -1))
        language = self.embed(tokens).sum(dim=1)
        return self.action((states + vision + language).tanh())


class GraspInjectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.policy = ToyPolicy().double()
        self.tokens = torch.tensor([[0, 2, 3], [0, 1, 4]])
        self.pixels = torch.randn(2, 2, 4, 5, dtype=torch.double)
        self.joints = torch.randn(2, 5, dtype=torch.double)
        with torch.no_grad():
            # A merged embedding can return a nonzero padding row even though
            # that row should receive no gradient.
            self.policy.embed.weight[0].fill_(0.3)

    def factors(self):
        result = {}
        for name in ("embed", "patch", "state", "action"):
            weight = self.policy.get_submodule(name).weight.flatten(1)
            result[name] = (torch.randn(2, weight.shape[1], dtype=torch.double, requires_grad=True),
                            torch.randn(weight.shape[0], 2, dtype=torch.double, requires_grad=True))
        return result

    def dense(self, factors):
        p = self.policy
        weights = {name: p.get_submodule(name).weight.detach() +
                   (b @ a).reshape_as(p.get_submodule(name).weight)
                   for name, (a, b) in factors.items()}
        states = F.linear(self.joints, weights["state"], p.state.bias.detach())
        patches = p.patch._conv_forward(self.pixels, weights["patch"], p.patch.bias.detach())
        tokens = F.embedding(self.tokens, weights["embed"], padding_idx=p.embed.padding_idx)
        mixed = (states + patches.mean(dim=(-2, -1)) + tokens.sum(dim=1)).tanh()
        return F.linear(mixed, weights["action"], p.action.bias.detach())

    def test_forward_and_both_factor_gradients_match_dense_merge(self):
        p = self.policy
        originals = {name: tensor.clone() for name, tensor in p.state_dict().items()}
        baseline = p(self.tokens, self.pixels, self.joints)
        factors = self.factors()
        tensors = tuple(t for pair in factors.values() for t in pair)
        with grasp_inject(p, factors):
            self.assertFalse(any(param.requires_grad for param in p.parameters()))
            actual = p(self.tokens, self.pixels, self.joints)
        expected = self.dense(factors)
        torch.testing.assert_close(actual, expected)
        real_grads = torch.autograd.grad(actual.square().sum(), tensors)
        dense_grads = torch.autograd.grad(expected.square().sum(), tensors)
        for actual_grad, expected_grad in zip(real_grads, dense_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad)
            self.assertGreater(actual_grad.abs().sum().item(), 0)
        self.assertTrue(all(param.grad is None and param.requires_grad for param in p.parameters()))
        for name, value in p.state_dict().items():
            self.assertTrue(torch.equal(value, originals[name]))
        torch.testing.assert_close(p(self.tokens, self.pixels, self.joints), baseline)

    def test_nonreentrant_checkpoint_rebuilds_hooks_and_preserves_generator_gradient(self):
        p = self.policy
        decoder = nn.Linear(3, 16).double()
        prompt = torch.randn(3, dtype=torch.double)
        calls = []

        def predict(scores):
            calls.append(None)
            factors = {"state": (scores[:10].reshape(2, 5), scores[10:].reshape(3, 2))}
            with grasp_inject(p, factors):
                return p(self.tokens, self.pixels, self.joints).square().mean()

        expected = torch.autograd.grad(predict(decoder(prompt)), tuple(decoder.parameters()))
        actual = torch.autograd.grad(checkpoint(predict, decoder(prompt), use_reentrant=False),
                                     tuple(decoder.parameters()))
        self.assertEqual(len(calls), 3)
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want)
            self.assertGreater(got.abs().sum().item(), 0)
        self.assertTrue(all(not module._forward_hooks for module in p.modules()))
        self.assertTrue(all(param.grad is None and param.requires_grad for param in p.parameters()))

    def test_failed_forward_restores_hooks_and_original_freeze(self):
        self.policy.embed.weight.requires_grad_(False)
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            with grasp_inject(self.policy, self.factors()):
                raise RuntimeError("stopped")
        self.assertFalse(self.policy.embed.weight.requires_grad)
        self.assertTrue(self.policy.patch.weight.requires_grad)
        self.assertTrue(all(not module._forward_hooks for module in self.policy.modules()))

    def test_rejects_malformed_factors_before_registering_hooks(self):
        factors = self.factors()
        a, b = factors["action"]
        factors["action"] = a[:, :-1], b
        with self.assertRaisesRegex(ValueError, "action: expected LoRA factors"):
            with grasp_inject(self.policy, factors):
                self.fail("Invalid factors were accepted")
        self.assertTrue(all(not module._forward_hooks for module in self.policy.modules()))


if __name__ == "__main__":
    unittest.main()
