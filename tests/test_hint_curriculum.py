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
from weight_space_decoder.models import LatentDiffusion, ModelConfig, WeightCodec
from weight_space_decoder.text_training import train_text_only
from weight_space_decoder.training import TrainingConfig, _generate_tokens, evaluate


class HintCurriculumTests(unittest.TestCase):
    def test_twenty_epochs_fade_hints_and_checkpoint_without_early_stopping(self):
        torch.manual_seed(13)
        schema = AdapterSchema("tiny", "fixed", (LayerSpec("projection", 3, 2, 1),))
        layout = AdapterLayout(schema, token_width=3)
        model = ModelConfig(d_model=8, heads=2, codec_layers=1, decoder_layers=1, planner_layers=1,
                            latent_tokens=2, latent_dim=3, diffusion_steps=2, dropout=0)
        config = TrainingConfig(model=model, token_width=3, planner_lr=0.002, codec_lr=0.004)
        planner = LatentDiffusion(model, text_dim=3).eval()
        codec = WeightCodec(model, layout.token_count, layout.token_width).eval()
        state = {
            "version": 1, "conditioning_field": "capability_description", "schema": schema.to_dict(),
            "config": asdict(config), "text_dim": 3, "codec": codec.state_dict(),
            "planner": planner.state_dict(), "planner_epoch": 1, "joint_epoch": 1,
            "factor_rms": 1.0, "latent_mean": torch.zeros(1, 1, 3), "latent_std": torch.ones(1, 1, 3),
        }
        descriptions = ["A policy for stacking.", "A policy for sorting.", "A policy for pushing."]
        commands = ["Stack red on blue.", "Put red in the bin.", "Push the toy."]
        text_features = torch.randn(len(descriptions), 3, 3)
        train_inputs, scoring_inputs = [], []

        def encode(prompts):
            (train_inputs if torch.is_grad_enabled() else scoring_inputs).extend(prompts)
            indices = [next(i for i, desc in enumerate(descriptions) if text.startswith(desc))
                       for text in prompts]
            return text_features[indices], torch.ones(len(indices), 3, dtype=torch.bool)

        real_optimizer = torch.optim.AdamW
        effective_rates = []

        def inspect_optimizer(groups, **kwargs):
            optimizer = real_optimizer(groups, **kwargs)
            effective_rates.extend(group["lr"] for group in optimizer.param_groups)
            return optimizer

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            start = root / "start.pt"
            torch.save(state, start)
            records = []
            for index, (desc, command) in enumerate(zip(descriptions, commands)):
                split = "train" if index < 2 else "val"
                if split == "val":
                    # Start with a perfect held-out adapter. Improving on the
                    # training tasks should still complete all requested epochs.
                    with torch.no_grad():
                        tokens = _generate_tokens(
                            state, layout, codec, planner, *encode([desc]), steps=2, seed=17
                        )[0]
                else:
                    tokens = torch.randn(layout.token_count, layout.token_width)
                adapter = root / f"adapter-{index}.safetensors"
                save_adapter(adapter, layout.unpack(tokens), schema=schema)
                records.append({"task_id": str(index), "split": split, "adapter": adapter.name,
                                "prompt": command, "capability_description": desc})
            manifest = root / "manifest.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
            scoring_inputs.clear()
            output = root / "run"
            log = io.StringIO()
            with (
                patch("weight_space_decoder.training.PromptEncoder", return_value=encode),
                patch("weight_space_decoder.text_training.torch.optim.AdamW", side_effect=inspect_optimizer),
                redirect_stdout(log),
            ):
                result = train_text_only(start, manifest, output, torch.device("cpu"),
                                         hint_fade_epochs=20, lr_scale=0.2)
                last_evaluation = evaluate(output / "last-generator.pt", manifest, torch.device("cpu"))
            best = torch.load(output / "generator.pt", weights_only=True)
            last = torch.load(output / "last-generator.pt", weights_only=True)

        events = [json.loads(line) for line in log.getvalue().splitlines()]
        epochs = [row for row in events if row["stage"] == "text_only"]
        self.assertEqual([row["epoch"] for row in epochs], list(range(1, 21)))
        self.assertEqual(events[-1]["stage"], "text_only_completed")
        self.assertEqual(result["final_text_only_epoch"], 20)
        self.assertEqual(len(train_inputs), 2 * 20)
        self.assertEqual(set(scoring_inputs), set(descriptions))
        for i, row in enumerate(epochs):
            seen = train_inputs[2 * i : 2 * i + 2]
            expected_count = round(2 * (19 - i) / 19)
            self.assertEqual(row["hinted_examples"], expected_count)
            self.assertEqual(len([text for text in seen if text not in descriptions]), expected_count)
            self.assertCountEqual([text.split("\n")[0] for text in seen], descriptions[:2])
            for text in seen:
                desc = text.split("\n")[0]
                if text != desc:
                    self.assertIn(commands[descriptions.index(desc)], text)
        self.assertEqual(effective_rates, [config.planner_lr * 0.2, config.codec_lr * 0.2])
        self.assertGreater(epochs[0]["val"]["generated_delta_error"], result["baseline"]["generated_delta_error"])
        self.assertEqual(result["best_text_only_epoch"], 0)
        self.assertEqual(best["text_only_epoch"], 0)
        self.assertEqual(last["text_only_epoch"], 20)
        for checkpoint in (best, last):
            settings = checkpoint["text_only_training"]
            self.assertEqual(settings["lr_scale"], 0.2)
            self.assertEqual((settings["planner_lr"], settings["codec_lr"]), tuple(effective_rates))
        for group in ("codec", "planner"):
            self.assertTrue(all(torch.equal(value, state[group][name]) for name, value in best[group].items()))
            self.assertTrue(any(not torch.equal(value, best[group][name]) for name, value in last[group].items()))
        self.assertEqual(last_evaluation["generated_delta_error"], epochs[-1]["val"]["generated_delta_error"])
