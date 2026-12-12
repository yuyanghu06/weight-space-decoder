from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder.adapters import AdapterLayout, AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.joint import _decoder_parameters, joint_losses, train_joint
from weight_space_decoder.models import LatentDiffusion, ModelConfig, WeightCodec
from weight_space_decoder.training import TrainingConfig


class JointTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        schema = AdapterSchema(
            "test", "fixed", (LayerSpec("first", 5, 4, 2), LayerSpec("second", 3, 2, 1))
        )
        self.layout = AdapterLayout(schema, token_width=7)
        self.config = ModelConfig(
            d_model=12,
            heads=3,
            codec_layers=1,
            decoder_layers=1,
            planner_layers=1,
            latent_tokens=2,
            latent_dim=4,
            diffusion_steps=8,
            dropout=0,
        )

    def test_delta_only_updates_planner_and_decoder_heads_with_encoder_frozen(self):
        config, layout = self.config, self.layout
        codec = WeightCodec(config, layout.token_count, layout.token_width)
        planner = LatentDiffusion(config, text_dim=5)
        decoder_parameters = _decoder_parameters(codec)
        encoder_parameters = [
            parameter
            for name, parameter in codec.named_parameters()
            if name.startswith(("encode_tokens", "encoder_", "plan_queries", "pool", "to_latent"))
        ]
        self.assertTrue(encoder_parameters)
        self.assertTrue(all(not parameter.requires_grad for parameter in encoder_parameters))
        encoder_before = [parameter.detach().clone() for parameter in encoder_parameters]

        tokens = torch.randn(2, layout.token_count, layout.token_width).masked_fill(~layout.mask, 0)
        latent_mean = torch.randn(1, 1, config.latent_dim)
        latent_std = 0.5 + torch.rand(1, 1, config.latent_dim)
        with torch.no_grad():
            latents = (codec.encode(tokens) - latent_mean) / latent_std
        text = torch.randn(2, 3, 5)
        text_mask = torch.tensor([[True, True, True], [True, True, False]])
        losses = joint_losses(
            planner, codec, tokens, latents, text, text_mask, layout, layout.mask,
            latent_mean, latent_std, history_dropout=0.5, delta_weight=1.0,
            generator=torch.Generator().manual_seed(53),
        )
        self.assertEqual(set(losses), {"joint", "diffusion", "factor", "delta"})
        delta = losses["delta"]
        self.assertTrue(torch.isfinite(delta))
        self.assertGreater(delta.item(), 0)

        planner_head = planner.output[-1].weight
        decoder_head = codec.to_values[-1].weight
        heads = (planner_head, decoder_head)
        head_before = [head.detach().clone() for head in heads]
        optimizer = torch.optim.SGD(
            [*planner.parameters(), *decoder_parameters], lr=0.05
        )
        optimizer.zero_grad(set_to_none=True)
        delta.backward()
        for head in heads:
            self.assertIsNotNone(head.grad)
            self.assertTrue(torch.isfinite(head.grad).all())
            self.assertGreater(head.grad.abs().max().item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in encoder_parameters))

        optimizer.step()
        for head, original in zip(heads, head_before):
            self.assertFalse(torch.equal(head.detach(), original))
        for parameter, original in zip(encoder_parameters, encoder_before):
            torch.testing.assert_close(parameter, original, atol=0, rtol=0)

    def test_joint_training_stops_at_first_rise_and_preserves_earliest_best(self):
        layout = self.layout
        config = TrainingConfig(
            model=self.config,
            token_width=layout.token_width,
            batch_size=1,
        )
        codec = WeightCodec(self.config, layout.token_count, layout.token_width)
        planner = LatentDiffusion(self.config, text_dim=5)
        initial_head = planner.output[-1].bias.detach().clone()
        state = {
            "version": 1,
            "schema": layout.schema.to_dict(),
            "config": asdict(config),
            "factor_rms": 1.0,
            "codec": codec.state_dict(),
            "planner": planner.state_dict(),
            "latent_mean": torch.zeros(1, 1, self.config.latent_dim),
            "latent_std": torch.ones(1, 1, self.config.latent_dim),
            "text_dim": 5,
            "planner_epoch": 1,
        }
        validation_scores = iter((1.0, 0.75, 0.75, 0.9))
        validation_seeds = []
        training_steps = 0

        def scripted_epoch(_loader, planner, *_args, optimizer=None, generator=None, **_kwargs):
            nonlocal training_steps
            if optimizer is None:
                validation_seeds.append(generator.initial_seed())
                score = next(validation_scores)
            else:
                training_steps += 1
                with torch.no_grad():
                    planner.output[-1].bias.copy_(initial_head + training_steps)
                score = 0.5
            return {"joint": score, "diffusion": score, "factor": score, "delta": score}

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            checkpoint = directory / "initial.pt"
            torch.save(state, checkpoint)
            manifest = directory / "manifest.jsonl"
            with manifest.open("w", encoding="utf-8") as file:
                for split, prompt in (("train", "Move the block"), ("val", "Stack the block")):
                    adapter = directory / f"{split}.safetensors"
                    factors = {
                        layer.name: (torch.randn(layer.a_shape), torch.randn(layer.b_shape))
                        for layer in layout.schema.layers
                    }
                    save_adapter(adapter, factors, schema=layout.schema)
                    record = {"split": split, "task_id": split, "prompt": prompt, "adapter": adapter.name}
                    file.write(json.dumps(record) + "\n")

            output = directory / "joint"
            with (
                patch("weight_space_decoder.training.PromptEncoder", return_value=None),
                patch("weight_space_decoder.joint._joint_epoch", side_effect=scripted_epoch),
                redirect_stdout(io.StringIO()),
            ):
                outcome = train_joint(checkpoint, manifest, output, torch.device("cpu"))
            saved = torch.load(output / "generator.pt", map_location="cpu", weights_only=True)

        self.assertEqual(training_steps, 3)
        self.assertEqual(outcome["stopped_joint_epoch"], 3)
        self.assertEqual(outcome["best_joint_epoch"], 1)
        self.assertEqual(outcome["best_val"]["joint"], 0.75)
        self.assertEqual(outcome["val"]["joint"], 0.9)
        self.assertEqual(validation_seeds, [config.seed] * 4)
        self.assertEqual(saved["joint_epoch"], 1)
        torch.testing.assert_close(saved["planner"]["output.1.bias"], initial_head + 1)


if __name__ == "__main__":
    unittest.main()
