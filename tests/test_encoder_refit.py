from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder.adapters import AdapterLayout, AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.joint import _joint_epoch
from weight_space_decoder.models import LatentDiffusion, ModelConfig, WeightCodec
from weight_space_decoder.text import TextConfig
from weight_space_decoder.text_training import train_text_only
from weight_space_decoder.training import TrainingConfig, evaluate, refit_text_encoder


class EncoderRefitTests(unittest.TestCase):
    def test_refit_and_continue_from_last_without_command_hints(self):
        torch.manual_seed(4)
        device = torch.device("cpu")
        schema = AdapterSchema("tiny", "fixed", (LayerSpec("layer", 4, 3, 1),))
        layout = AdapterLayout(schema, token_width=4)
        model = ModelConfig(d_model=8, heads=2, latent_tokens=2, latent_dim=4,
                            codec_layers=1, decoder_layers=1, planner_layers=1, diffusion_steps=2, dropout=0)
        original_text = TextConfig(encoder="original", revision="old")
        replacement = TextConfig(encoder="replacement", revision="new")
        config = TrainingConfig(model=model, text=original_text, token_width=4, batch_size=1)
        codec = WeightCodec(model, layout.token_count, layout.token_width)
        planner = LatentDiffusion(model, text_dim=3)
        state = {
            "version": 1, "schema": schema.to_dict(), "config": asdict(config),
            "factor_rms": 1.0, "latent_mean": torch.rand(1, 1, 4),
            "latent_std": torch.rand(1, 1, 4) + 0.5, "codec": codec.state_dict(),
            "planner": planner.state_dict(), "text_dim": 3, "planner_epoch": 9,
            "joint_epoch": 1, "text_only_epoch": 10, "conditioning_field": "capability_description",
        }
        prompts = ["Sort red blocks.", "Stack blue blocks."]
        features = torch.randn(2, 3, 7)
        consumed = []

        def new_encoder(text, _device):
            self.assertEqual(text, replacement)

            def encode(descriptions):
                consumed.extend(descriptions)
                indices = [prompts.index(description) for description in descriptions]
                batch = features[indices]
                return batch, torch.ones(batch.shape[:2], dtype=torch.bool)

            return encode

        def load(path):
            return torch.load(path, weights_only=True, map_location=device)

        checked_source_weights = False

        def inspect_first_batch(loader, new_planner, new_codec, *args, **kwargs):
            nonlocal checked_source_weights
            if not checked_source_weights:
                for name, value in new_codec.state_dict().items():
                    torch.testing.assert_close(value, state["codec"][name], rtol=0, atol=0)
                for name, value in new_planner.state_dict().items():
                    if not name.startswith("text_input."):
                        torch.testing.assert_close(value, state["planner"][name], rtol=0, atol=0)
                checked_source_weights = True
            return _joint_epoch(loader, new_planner, new_codec, *args, **kwargs)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "original.pt"
            torch.save(state, checkpoint)
            manifest = root / "manifest.jsonl"
            records = []
            for description, split in zip(prompts, ("train", "val")):
                file = f"{split}.safetensors"
                save_adapter(root / file, {"layer": (torch.randn(1, 4), torch.randn(3, 1))}, schema=schema)
                records.append({"capability_description": description, "task_id": split, "split": split,
                                "adapter": file, "prompt": f"command for {split}"})
            manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
            refit, full = root / "refit", root / "full"
            logs = io.StringIO()
            with (
                patch("weight_space_decoder.training.PromptEncoder", side_effect=new_encoder),
                patch("weight_space_decoder.joint._joint_epoch", side_effect=inspect_first_batch),
                redirect_stdout(logs),
            ):
                refit_result = refit_text_encoder(checkpoint, manifest, refit, device, replacement, epochs=2)
                final_refit = load(refit / "last-generator.pt")
                self.assertEqual(refit_result["final_joint_epoch"], 2)
                self.assertTrue((refit / "generator.pt").is_file())
                self.assertEqual(final_refit["text_dim"], 7)
                self.assertEqual(final_refit["config"]["text"], asdict(replacement))
                self.assertEqual(final_refit["encoder_refit"]["original_text_only_epoch"], 10)
                self.assertEqual(final_refit["encoder_refit"]["original_text"], asdict(original_text))
                self.assertEqual(final_refit["planner"]["text_input.weight"].shape, (8, 7))
                self.assertEqual(final_refit["joint_training"]["codec_lr"], 0.0003 * 0.2)
                for name in ("latent_mean", "latent_std"):
                    torch.testing.assert_close(final_refit[name], state[name], rtol=0, atol=0)
                for name, value in final_refit["codec"].items():
                    if name.startswith(("encode_tokens", "encoder_", "plan_queries", "pool", "to_latent")):
                        torch.testing.assert_close(value, state["codec"][name], rtol=0, atol=0)
                result = train_text_only(refit / "last-generator.pt", manifest, full, device, epochs=3, lr_scale=0.2)
                final = load(full / "last-generator.pt")
                self.assertTrue((full / "generator.pt").is_file())
                self.assertEqual(result["final_text_only_epoch"], 3)
                self.assertEqual(final["joint_epoch"], 2)
                self.assertEqual(final["text_only_training"]["initial_epoch"], 0)
                self.assertIsNone(final["text_only_training"]["hint_fade_epochs"])
                self.assertEqual(final["text_only_training"]["source_checkpoint"], str(refit / "last-generator.pt"))
                held_out = evaluate(full / "last-generator.pt", manifest, device)
                self.assertTrue(math.isfinite(held_out["generated_delta_error"]))
            for group, name in (("planner", "output.1.weight"), ("codec", "to_values.1.weight")):
                self.assertFalse(torch.equal(final_refit[group][name], state[group][name]))
                self.assertFalse(torch.equal(final[group][name], final_refit[group][name]))
                torch.testing.assert_close(load(checkpoint)[group][name], state[group][name], rtol=0, atol=0)
            events = [json.loads(line)["stage"] for line in logs.getvalue().splitlines()]
            self.assertTrue(checked_source_weights)
            self.assertEqual(events.count("joint_gradient"), 1)
            self.assertEqual(events.count("text_only_gradient"), 1)
            self.assertEqual(events.count("text_only"), 3)
            self.assertEqual(set(consumed), set(prompts))


if __name__ == "__main__":
    unittest.main()
