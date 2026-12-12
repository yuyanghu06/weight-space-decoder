import tempfile
import unittest
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

from weight_space_decoder.adapters import AdapterLayout, AdapterSchema, LayerSpec, canonicalize, delta_loss
from weight_space_decoder.models import LatentDiffusion, ModelConfig, WeightCodec
from weight_space_decoder.smolvla import merge_checkpoint, smolvla_schema


class WeightSpaceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_gauge_invariant_updates_and_loss(self):
        a, b = torch.randn(3, 9), torch.randn(7, 3)
        gauge = torch.diag(torch.tensor([0.2, -2.0, 8.0]))
        canon_a, canon_b = canonicalize(gauge @ a, b @ gauge.inverse(), scale=0.4)
        torch.testing.assert_close(canon_b @ canon_a, 0.4 * (b @ a), atol=2e-6, rtol=2e-6)
        p_a, p_b = torch.randn_like(a, requires_grad=True), torch.randn_like(b, requires_grad=True)
        predicted = {"layer": (p_a, p_b)}
        target = {"layer": (canon_a, canon_b)}
        expected = (p_b @ p_a - canon_b @ canon_a).square().sum() / (canon_b @ canon_a).square().sum()
        actual = delta_loss(predicted, target)
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(
            torch.autograd.grad(actual, (p_a, p_b)), torch.autograd.grad(expected, (p_a, p_b))
        ):
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_cached_generation_matches_causal_decode(self):
        schema = AdapterSchema("test", "one", (LayerSpec("first", 5, 8, 2), LayerSpec("second", 2, 3, 2)))
        layout = AdapterLayout(schema, 7)
        config = ModelConfig(d_model=16, heads=4, codec_layers=1, decoder_layers=2, planner_layers=1,
                             latent_tokens=3, latent_dim=6, dropout=0, diffusion_steps=8)
        codec = WeightCodec(config, layout.token_count, layout.token_width).eval()
        latents = torch.randn(2, 3, 6)
        generated = codec.generate(latents, layout.mask)
        decoded = codec.decode(generated, latents).masked_fill(~layout.mask, 0)
        torch.testing.assert_close(generated, decoded, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.equal(layout.pack(layout.unpack(generated)), generated))

    def test_planner_text_mask_and_seed(self):
        config = ModelConfig(d_model=16, heads=4, planner_layers=1, latent_tokens=3, latent_dim=6,
                             dropout=0, diffusion_steps=8)
        planner = LatentDiffusion(config, 5).eval()
        features = torch.randn(1, 3, 5)
        mask = torch.tensor([[True, True, False]])
        generated = planner.sample(features, mask, steps=4, generator=torch.Generator().manual_seed(9))
        changed = features.clone()
        changed[:, 2] *= 500
        masked = planner.sample(changed, mask, steps=4, generator=torch.Generator().manual_seed(9))
        torch.testing.assert_close(generated, masked)
        changed[:, 1] *= 500
        edited = planner.sample(changed, mask, steps=4, generator=torch.Generator().manual_seed(9))
        self.assertGreater(float((edited - generated).abs().max()), 0.001)

    def test_checkpoint_merge_preserves_base_dtype_and_other_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            base.mkdir()
            (base / "config.json").write_text("{}")
            (base / "policy_postprocessor.json").write_text("{}")
            weights = {"first.weight": torch.randn(3, 4).bfloat16(), "other.weight": torch.randn(2, 4)}
            save_file(weights, base / "model.safetensors", metadata={"format": "pt"})
            a, b = torch.randn(2, 4), torch.randn(3, 2)
            output = base.parent / "merged"
            merge_checkpoint(base, output, {"first": (a, b)})
            result = load_file(output / "model.safetensors")
            expected = (weights["first.weight"].float() + b @ a).bfloat16()
            self.assertTrue(torch.equal(result["first.weight"], expected))
            self.assertTrue(torch.equal(result["other.weight"], weights["other.weight"]))
            self.assertTrue((output / "policy_postprocessor.json").exists())

    def test_published_rank_16_layout(self):
        layout = AdapterLayout(smolvla_schema(16), 2048)
        self.assertEqual(layout.token_count, 344)
        self.assertEqual(int(layout.mask.sum()), 645_120)


if __name__ == "__main__":
    unittest.main()
