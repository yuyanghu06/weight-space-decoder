"""Verify the frozen sentence input and exact phrase cache without downloading weights."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from weight_space_decoder import hybrid_text as text


class HybridTextTests(unittest.TestCase):
    def test_offline_encoder_requests_only_the_installed_files(self):
        text._encoder.cache_clear()
        with (
            patch.object(
                text, "snapshot_download", side_effect=FileNotFoundError
            ) as fetch,
            self.assertRaises(FileNotFoundError),
        ):
            text._encoder()
        fetch.assert_called_once_with(
            text.ENCODER,
            revision=text.REVISION,
            allow_patterns=text.ENCODER_FILES,
            local_files_only=True,
            token=False,
        )

    def test_masked_mean_unit_norm_and_input_order(self):
        prompts = ["lift", "move red blocks", "lift"]
        hidden = torch.zeros(3, 3, 384)
        hidden[0, 0, 0], hidden[0, 1, 1] = 3, 4
        hidden[0, 2] = 100  # Must be ignored as padding.
        hidden[1, :, 2] = 2
        hidden[2] = hidden[0]
        tokens = {"attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 0]])}
        with patch.object(text, "_encoder") as load:
            tokenizer = unittest.mock.Mock(return_value=tokens)
            model = unittest.mock.Mock(
                return_value=SimpleNamespace(last_hidden_state=hidden)
            )
            load.return_value = tokenizer, model
            encoded = text.embed_prompts(prompts)
        self.assertEqual(tokenizer.call_args.args[0], prompts)
        self.assertEqual(encoded.shape, (3, 384))
        self.assertEqual(encoded.device.type, "cpu")
        self.assertEqual(encoded.dtype, torch.float32)
        torch.testing.assert_close(encoded[0, :2], torch.tensor([0.6, 0.8]))
        torch.testing.assert_close(encoded[1, 2], torch.tensor(1.0))
        torch.testing.assert_close(encoded[0], encoded[2])
        torch.testing.assert_close(encoded.norm(dim=1), torch.ones(3))

    def test_empty_and_blank_inputs_do_not_load_encoder(self):
        with patch.object(text, "_encoder") as load:
            self.assertEqual(text.embed_prompts([]).shape, (0, 384))
            with self.assertRaises(ValueError):
                text.embed_prompts(["  "])
            load.assert_not_called()

    def test_cache_preserves_original_then_ordered_variants_without_metadata(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for path in (
                "weightgen/data",
                "weightgen/text",
                "synthetic/expanded",
                "desktop-scenes",
            ):
                (root / path).mkdir(parents=True)
            ids = ["private-id-1", "private-id-2"]
            variants = [[f"{word} {i}" for i in range(8)] for word in ("sort", "hold")]
            for split, phrases in (
                ("fit", ["Sort.", "Hold."]),
                ("tune", ["Tune"]),
                ("diagnostic", ["Check"]),
            ):
                torch.save(
                    {"ids": ids, "texts": phrases}, root / f"weightgen/data/{split}.pt"
                )
            torch.save(
                {"ids": ids, "texts": variants}, root / "weightgen/text/augmented.pt"
            )
            rows = [
                {"capability_description": t, "command": "Do not embed", "pan": 0.7}
                for t in ("Sort.", "Test")
            ]
            (root / "synthetic/expanded/capabilities.jsonl").write_text(
                "\n".join(map(json.dumps, rows))
            )
            (root / "desktop-scenes/catalog.json").write_text(
                json.dumps(
                    [
                        {
                            "description": "Full scene",
                            "phrases": ["not a full description"],
                            "task": {"pan": 0.2},
                        }
                    ]
                )
            )
            expected = [
                "Sort.",
                *variants[0],
                "Hold.",
                *variants[1],
                "Tune",
                "Check",
                "Test",
                "Full scene",
            ]
            vectors = torch.eye(len(expected), 384)
            with patch.object(text, "embed_prompts", return_value=vectors) as encode:
                self.assertEqual(text.prepare(root), len(expected))
            encode.assert_called_once_with(expected)
            cache = torch.load(root / "hybrid/text.pt", weights_only=True)
            self.assertEqual(list(cache), expected)
            torch.testing.assert_close(torch.stack(list(cache.values())), vectors)
