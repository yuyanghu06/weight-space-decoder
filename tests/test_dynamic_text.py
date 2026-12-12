from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from weight_space_decoder.adapters import AdapterSchema, LayerSpec, save_adapter
from weight_space_decoder.models import LatentDiffusion, ModelConfig
from weight_space_decoder.text import PromptEncoder, TextConfig
from weight_space_decoder.training import TrainingConfig, _load_generator, _train_warmup


class DynamicTextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        model_dir = self.root / "encoder"
        model_dir.mkdir()
        vocab = model_dir / "vocab.txt"
        vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "move", "red", "blue"]))
        tokenizer = BertTokenizerFast(str(vocab), model_max_length=128)
        tokenizer.save_pretrained(model_dir)
        model_config = BertConfig(vocab_size=len(tokenizer), hidden_size=8, num_hidden_layers=1,
                                  num_attention_heads=2, intermediate_size=16, max_position_embeddings=128)
        BertModel(model_config).save_pretrained(model_dir)
        self.text = TextConfig(encoder=str(model_dir), revision="local-test")
        self.device = torch.device("cpu")
        self.prefix = "move " * 80

    def test_batch_padding_suffix_and_frozen_encoder(self):
        encoder = PromptEncoder(self.text, self.device)
        red, blue = self.prefix + "red", self.prefix + "blue"
        features, mask = encoder(["move", red, blue])
        self.assertEqual(features.shape, (3, 83, 8))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.sum(dim=1).tolist(), [3, 83, 83])
        self.assertFalse(mask[0, 3:].any())
        self.assertFalse(torch.equal(features[1, -2], features[2, -2]))
        self.assertFalse(features.requires_grad)
        self.assertFalse(any(p.requires_grad for p in encoder.model.parameters()))

        short, short_mask = encoder(["move"])
        self.assertEqual(short.shape, (1, 3, 8))
        self.assertTrue(short_mask.all())
        torch.testing.assert_close(short[0], features[0, :3], rtol=1e-5, atol=1e-6)

    def test_native_position_limit_includes_start_and_end(self):
        encoder = PromptEncoder(self.text, self.device)
        at_limit, _ = encoder(["move " * 126])
        self.assertEqual(at_limit.shape[1], 128)
        with self.assertRaises(ValueError) as caught:
            encoder(["move", "move " * 127])
        self.assertIn("129", str(caught.exception))
        self.assertIn("128", str(caught.exception))

    def test_warmup_batches_and_legacy_checkpoint(self):
        schema = AdapterSchema("tiny", "test", (LayerSpec("layer", 3, 2, 1),))
        descriptions = ["move", "move red", self.prefix + "blue", "red blue red"]
        rows = []
        for index, description in enumerate(descriptions):
            filename = f"{index}.safetensors"
            factors = {"layer": (torch.randn(1, 3), torch.randn(2, 1))}
            save_adapter(self.root / filename, factors, schema=schema)
            rows.append({"task_id": str(index), "split": "train" if index < 3 else "val",
                         "capability_description": description, "adapter": filename})
        manifest = self.root / "manifest.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        config = TrainingConfig(
            model=ModelConfig(d_model=8, heads=2, codec_layers=1, decoder_layers=1, planner_layers=1,
                              latent_tokens=2, latent_dim=4, diffusion_steps=2, dropout=0),
            text=self.text, token_width=4, batch_size=2, codec_epochs=1, planner_epochs=1,
        )
        original_loss = LatentDiffusion.loss
        lengths_seen = []

        def inspect_batch(planner, latents, features, mask, **kwargs):
            lengths = mask.sum(dim=1).tolist()
            self.assertEqual(features.shape[1], max(lengths))
            self.assertEqual(mask.shape, features.shape[:2])
            lengths_seen.extend(lengths)
            return original_loss(planner, latents, features, mask, **kwargs)

        run = self.root / "run"
        with patch.object(LatentDiffusion, "loss", inspect_batch), redirect_stdout(io.StringIO()):
            _train_warmup(manifest, schema, config, run, self.device)
        self.assertCountEqual(lengths_seen, [3, 4, 83, 5])

        legacy = torch.load(run / "warmup-generator.pt", map_location="cpu", weights_only=True)
        legacy["config"]["text"]["max_length"] = 64
        legacy_path = self.root / "legacy.pt"
        torch.save(legacy, legacy_path)
        _, _, _, _, planner, encoder = _load_generator(legacy_path, self.device)
        features, mask = encoder([self.prefix + "red", self.prefix + "blue"])
        self.assertEqual(mask.sum(dim=1).tolist(), [83, 83])
        noisy = torch.zeros(2, config.model.latent_tokens, config.model.latent_dim)
        with torch.no_grad():
            predicted = planner(noisy, torch.ones(2, dtype=torch.long), features, mask)
        self.assertTrue(torch.isfinite(predicted).all())
        self.assertFalse(torch.equal(predicted[0], predicted[1]))


if __name__ == "__main__":
    unittest.main()
