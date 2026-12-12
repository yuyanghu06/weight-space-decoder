from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder.adapters import AdapterLayout, AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.data import AdapterDataset, read_manifest
from weight_space_decoder.models import ModelConfig
from weight_space_decoder.training import TrainingConfig, _train_warmup, evaluate


class CapabilityConditioningTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.jsonl"
        self.schema = AdapterSchema("test", "fixed", (LayerSpec("first", 3, 4, 1),))
        self.layout = AdapterLayout(self.schema, token_width=4)
        self.rows = [
            {"task_id": "cube", "split": "train", "prompt": "Put the cube in the bin.",
             "capability_description": "A policy for moving cubes into a bin on a table."},
            {"task_id": "sponge", "split": "val",
             "capability_description": "A policy for cleaning spilled water with a sponge."},
        ]
        for index, row in enumerate(self.rows):
            row["adapter"] = f"{row['task_id']}.safetensors"
            factors = {"first": (torch.ones(1, 3), torch.arange(1, 5).reshape(4, 1).float() + index)}
            save_adapter(self.root / row["adapter"], factors, schema=self.schema)

    def write_manifest(self, rows):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_planner_training_and_held_out_generation_receive_the_capability(self):
        self.write_manifest(self.rows)
        texts = []

        def encode(strings):
            texts.extend(strings)
            return torch.ones(len(strings), 2, 3), torch.ones(len(strings), 2, dtype=torch.bool)

        config = TrainingConfig(
            model=ModelConfig(d_model=8, heads=2, codec_layers=1, planner_layers=1, decoder_layers=1,
                              latent_tokens=2, latent_dim=4, diffusion_steps=2, dropout=0),
            token_width=self.layout.token_width, codec_epochs=1, planner_epochs=1,
        )
        expected = [row["capability_description"] for row in self.rows]
        output = self.root / "run"
        with patch("weight_space_decoder.training.PromptEncoder", return_value=encode), redirect_stdout(io.StringIO()):
            _train_warmup(self.manifest, self.schema, config, output, torch.device("cpu"))
            self.assertEqual(texts, expected)
            texts.clear()
            result = evaluate(output / "warmup-generator.pt", self.manifest, torch.device("cpu"))
        self.assertEqual(texts, [expected[1]])
        self.assertEqual(result["val_examples"], 1)
        self.assertEqual(result["conditioning_field"], "capability_description")
        checkpoint = torch.load(output / "warmup-generator.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["conditioning_field"], "capability_description")

    def test_legacy_manifest_preserves_command_text(self):
        self.rows[1]["prompt"] = "Wipe the spill."
        for row in self.rows:
            del row["capability_description"]
        self.write_manifest(self.rows)
        for row in self.rows:
            data = AdapterDataset(self.manifest, self.schema, self.layout, row["split"])
            self.assertEqual(data.conditioning_field, "prompt")
            self.assertEqual(data[0][0], row["prompt"])

    def test_mixed_conditioning_and_duplicate_descriptions_across_splits_are_rejected(self):
        train, val = self.rows
        legacy_val = {**val, "prompt": "Wipe the spill."}
        del legacy_val["capability_description"]
        duplicate = {**val, "capability_description": "  " + train["capability_description"].upper()}
        for rows in ([train, legacy_val], [legacy_val, train], [train, duplicate]):
            with self.subTest(rows=rows):
                self.write_manifest(rows)
                with self.assertRaises(ValueError):
                    read_manifest(self.manifest)

    def test_task_description_pairs_canonicalize_equivalent_state_dicts(self):
        base_a = torch.tensor([[2., 1., 0.], [0., 0., 1.]])
        base_b = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 0.]])
        schema = AdapterSchema("test", "fixed", (LayerSpec("first", 3, 4, 2),))
        layout = AdapterLayout(schema, 4)
        transform = torch.tensor([[2., 1.], [0., 0.5]])
        equivalent = (transform @ base_a, base_b @ torch.linalg.inv(transform))
        rows = []
        for index, pair in enumerate([(base_a, base_b), equivalent]):
            filename = f"gauge-{index}.safetensors"
            save_adapter(self.root / filename, {"first": pair}, schema=schema)
            rows.append({"task_description": f"A policy for cubes in tray {index}.", "task_id": f"tray-{index}",
                         "split": "train", "lora_state_dict": filename})
        self.write_manifest(rows)
        data = AdapterDataset(self.manifest, schema, layout, "train")
        self.assertEqual(data.conditioning_field, "task_description")
        description, first = data[0]
        self.assertEqual(description, rows[0]["task_description"])
        torch.testing.assert_close(first, data[1][1], atol=1e-5, rtol=1e-5)
        canonical_a, canonical_b = layout.unpack(first)["first"]
        torch.testing.assert_close(canonical_b @ canonical_a, base_b @ base_a)


if __name__ == "__main__":
    unittest.main()
