"""Count the production network without storage and exercise a CPU-sized copy."""

import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import multilayer_generator as generator
from weight_space_decoder.multilayer_pretrain import encode_teacher_weights, weight_features


class BillionGeneratorTests(unittest.TestCase):
    def test_production_parameter_count_without_allocating_weights(self):
        config = dict(size="billion", text_width=768, output_width=32, layers=305, seed=17,
                      **generator.BILLION)
        with torch.device("meta"):
            model = generator.build_network(config)
        self.assertTrue(all(p.is_meta for p in model.parameters()))
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(trainable, sum(p.numel() for p in model.parameters()))
        self.assertGreaterEqual(trainable, 1_000_000_000)
        self.assertLess(trainable, 1_100_000_000)

    def test_teacher_encoder_preserves_weight_similarity_and_layer_order(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(73)
        updates = torch.randn(4, 6, 9, dtype=torch.float64)
        grams = updates @ updates.mT
        features, similarity = weight_features(grams)
        unit = torch.nn.functional.normalize(updates, dim=-1)
        torch.testing.assert_close(similarity, (unit @ unit.mT).float())
        log_size = updates.norm(dim=-1).log()
        scale = (log_size - log_size.mean(dim=1, keepdim=True)).T.float()
        torch.testing.assert_close(features[..., -1], scale)
        plans, codes, _ = encode_teacher_weights(grams, action_index=1, steps=2)
        self.assertEqual(plans.shape, (6, 32))
        self.assertEqual(codes.shape, (6, 4, 21))
        torch.testing.assert_close(codes[..., -1], scale)

    def test_fixed_noise_sampling_and_joint_gradients_on_cpu(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(37)
        config = dict(size="billion", text_width=5, output_width=3, layers=7, seed=17,
                      hidden=32, expansion=64, depth=2, condition_width=16)
        model = generator.build_network(config)
        text = torch.randn(4, 5)
        with patch.object(model.planner, "forward", wraps=model.planner.forward) as denoise:
            plans = model(text)
        self.assertEqual(denoise.call_count, 8)
        self.assertEqual(plans.shape, (4, 32))
        fixed = torch.randn(32, generator=torch.Generator().manual_seed(17))
        torch.testing.assert_close(plans, model.sample_plan(text, fixed))
        torch.testing.assert_close(plans[0], model(text[0]))
        scores = model.decode_plan(plans)
        self.assertEqual(scores.shape, (4, 7, 3))
        torch.testing.assert_close(scores[0], model.decode_plan(plans[0]))
        self.assertFalse(torch.equal(scores[0], scores[1]))
        self.assertFalse(torch.equal(scores[:, 0], scores[:, 1]))

        scores.square().mean().backward()
        for name, parameter in model.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(parameter.grad.isfinite().all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
