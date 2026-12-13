import unittest

import torch

from weight_space_decoder.generated_movement import flat_size, shapes, unpack
from weight_space_decoder.hybrid_decoder import GROUPS, SIZES, LayerWeightDecoder


class LayerWeightDecoderTests(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng(devices=[])
        self.enterContext(rng)
        torch.random.default_generator.manual_seed(17)

    def test_default_decoder_initial_scale_and_full_policy_layout(self):
        model = LayerWeightDecoder()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 14_429_928)
        self.assertEqual(tuple(k for group in GROUPS for k in group), tuple(shapes(True)))
        self.assertEqual(SIZES, (6732, 304, 1824, 6208, 3120, 784, 5828, 776))
        self.assertEqual(tuple(head.out_features for head in model.heads), SIZES)
        self.assertEqual(model.mean.shape, (flat_size(True),))
        self.assertTrue(torch.all(model.mean == 0) and torch.all(model.units == 1))
        with torch.no_grad():
            result = model(torch.randn(12, 32))
        self.assertEqual(result.shape, (12, 25_576))
        for group in result.split(SIZES, dim=1):
            self.assertTrue(.002 < group.std().item() < .03)

    def test_every_group_writes_its_own_tensors_before_rescaling(self):
        model = LayerWeightDecoder(plan=5, hidden=24)
        plans = torch.randn(2, 5)
        with torch.no_grad():
            for i, head in enumerate(model.heads):
                head.weight.zero_()
                head.bias.fill_(i + 1)
            model.mean.copy_(torch.linspace(-1., 1., flat_size(True)))
            model.units.copy_(torch.linspace(.01, .1, flat_size(True)))
        normalized = model.normalized(plans)
        named = unpack(normalized)
        for i, group in enumerate(GROUPS):
            for name in group:
                self.assertTrue(torch.all(named[name] == i + 1), name)
        self.assertTrue(torch.equal(model(plans), model.mean + normalized * model.units))
        with self.assertRaisesRegex(ValueError, "5-value"):
            model(torch.randn(2, 4))

    def test_each_intervention_changes_only_the_current_and_later_outputs_for_that_row(self):
        model = LayerWeightDecoder(hidden=48)
        plan = torch.randn(2, 32, requires_grad=True)
        original = model.normalized(plan)
        gradient = torch.autograd.grad(original[0, -SIZES[-1]:].square().sum(), plan)[0]

        def change_first_row(module, inputs, weights):
            return weights + weights.new_tensor([[1.], [0.]])

        offset = 0
        for i, size in enumerate(SIZES[:-1]):
            with self.subTest(group=i), model.heads[i].register_forward_hook(change_first_row):
                changed = model.normalized(plan)
                self.assertTrue(torch.equal(changed[1], original[1]))
                self.assertTrue(torch.equal(changed[0, :offset], original[0, :offset]))
                following = slice(offset + size, offset + size + SIZES[i + 1])
                self.assertFalse(torch.equal(changed[0, following], original[0, following]))
                altered = torch.autograd.grad(changed[0, -SIZES[-1]:].square().sum(), plan)[0]
                self.assertFalse(torch.equal(gradient[0], altered[0]))
            offset += size

    def test_feedback_loss_reaches_every_prior_writer_and_projection(self):
        model = LayerWeightDecoder(hidden=48)
        plans = torch.randn(3, 32, requires_grad=True)
        feedback = model.normalized(plans)[:, -SIZES[-1]:]
        feedback.square().mean().backward()
        for name, parameter in [("plan", plans), *model.named_parameters()]:
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(parameter.grad.isfinite().all() and parameter.grad.any(), name)
