from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder.adapters import AdapterLayout, AdapterSchema, LayerSpec, delta_loss, save_adapter
from weight_space_decoder.models import LatentDiffusion, ModelConfig, WeightCodec
from weight_space_decoder.rollout import rollout_tokens
from weight_space_decoder.text_training import train_text_only
from weight_space_decoder.training import TrainingConfig, _generate_tokens, evaluate


class TextTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        schema = AdapterSchema("tiny", "test", (LayerSpec("one", 5, 4, 2), LayerSpec("two", 2, 3, 1)))
        self.layout = AdapterLayout(schema, 5)
        self.config = ModelConfig(
            d_model=12, heads=3, codec_layers=1, decoder_layers=2, planner_layers=1,
            latent_tokens=2, latent_dim=4, diffusion_steps=6, dropout=0.2,
        )
        self.planner = LatentDiffusion(self.config, text_dim=3).eval()
        self.codec = WeightCodec(self.config, self.layout.token_count, self.layout.token_width).eval()
        self.features = torch.randn(2, 3, 3)
        self.mask = torch.tensor([[True, True, False], [True, True, True]])
        self.state = {
            "factor_rms": 0.25,
            "latent_mean": torch.randn(1, 1, 4),
            "latent_std": 0.5 + torch.rand(1, 1, 4),
        }

    def test_free_rollout_matches_exported_weights_and_full_gradient(self):
        planner, codec, layout = self.planner.double(), self.codec.double(), self.layout
        features, mask, state = self.features.double(), self.mask, self.state

        def infer():
            return _generate_tokens(state, layout, codec, planner, features, mask, steps=4, seed=17)

        generated = rollout_tokens(
            planner, codec, features, mask, layout.mask, state["latent_mean"], state["latent_std"],
            steps=4, generator=torch.Generator().manual_seed(17),
        )
        torch.testing.assert_close(generated * state["factor_rms"], infer(), rtol=1e-6, atol=1e-7)
        self.assertEqual(torch.count_nonzero(generated[:, ~layout.mask]).item(), 0)
        reference = layout.unpack(torch.randn_like(generated))
        loss = delta_loss(layout.unpack(generated), reference)
        heads = (planner.output[-1].weight, codec.to_values[-1].weight)
        gradients = torch.autograd.grad(loss, heads)

        def inference_error():
            predicted = layout.unpack(infer() / state["factor_rms"])
            errors = []
            for name, (a, b) in reference.items():
                ref_update = b @ a
                pred_a, pred_b = predicted[name]
                error = (pred_b @ pred_a - ref_update).square().sum(dim=(-1, -2))
                errors.append(error / ref_update.square().sum(dim=(-1, -2)))
            return torch.stack(errors).mean()

        # An incorrect detach in an early sampling step or weight token can
        # preserve forward values but give the wrong derivative of inference.
        with torch.no_grad():
            step = 1e-4
            for head, gradient in zip(heads, gradients):
                size = torch.linalg.vector_norm(gradient)
                self.assertGreater(size.item(), 1e-5)
                direction = gradient / size
                original = head.clone()
                head.copy_(original + step * direction)
                plus = inference_error()
                head.copy_(original - step * direction)
                minus = inference_error()
                head.copy_(original)
                torch.testing.assert_close((plus - minus) / (2 * step), size, atol=2e-6, rtol=1e-4)

    def test_first_rise_uses_generated_adapter_and_keeps_initial_best(self):
        layout, codec, planner = self.layout, self.codec, self.planner
        config = TrainingConfig(
            model=self.config, token_width=layout.token_width, batch_size=1, codec_lr=0.01, planner_lr=0.01,
        )
        state = {
            **self.state,
            "version": 1, "schema": layout.schema.to_dict(), "config": asdict(config), "text_dim": 3,
            "codec": codec.state_dict(), "planner": planner.state_dict(), "planner_epoch": 3, "joint_epoch": 2,
        }
        prompts = ("Lift the cube.", "Release the cube.")

        def encode(prompts_to_encode):
            indices = [prompts.index(prompt) for prompt in prompts_to_encode]
            return self.features[indices], self.mask[indices]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "start.pt"
            torch.save(state, checkpoint)
            records = []
            for split, prompt in zip(("train", "val"), prompts):
                if split == "val":
                    # This makes the starting model a perfect reference on the
                    # held-out task. A real training step should make it worse.
                    with torch.no_grad():
                        tokens = _generate_tokens(state, layout, codec, planner, *encode([prompt]), steps=None, seed=17)[0]
                else:
                    tokens = torch.randn(layout.token_count, layout.token_width)
                filename = f"{split}.safetensors"
                save_adapter(root / filename, layout.unpack(tokens), schema=layout.schema)
                records.append({"task_id": split, "prompt": prompt, "split": split, "adapter": filename})
            manifest = root / "manifest.jsonl"
            manifest.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            output = root / "run"
            with patch("weight_space_decoder.training.PromptEncoder", return_value=encode):
                expected = evaluate(checkpoint, manifest, torch.device("cpu"))["generated_delta_error"]
                with (
                    patch.object(WeightCodec, "encode", side_effect=AssertionError("Reference adapter used as input")),
                    redirect_stdout(io.StringIO()),
                ):
                    result = train_text_only(checkpoint, manifest, output, torch.device("cpu"))
            saved = torch.load(output / "generator.pt", weights_only=True)

        self.assertAlmostEqual(expected, 0, places=6)
        self.assertEqual(result["baseline"]["generated_delta_error"], expected)
        self.assertEqual(result["best_text_only_epoch"], 0)
        self.assertEqual(result["stopped_text_only_epoch"], 1)
        self.assertEqual(saved["text_only_epoch"], 0)
        self.assertEqual(saved["joint_epoch"], 2)
        self.assertEqual(saved["planner_epoch"], 3)
        for group in ("codec", "planner"):
            for key, value in saved[group].items():
                torch.testing.assert_close(value, state[group][key], rtol=0, atol=0)
