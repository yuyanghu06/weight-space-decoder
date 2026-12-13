import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import movement_text as text


class MovementTextTests(unittest.TestCase):
    def test_offline_pooled_inputs_preserve_order_and_duplicates(self):
        prompts = ["sort fruit", "move blocks", "sort fruit"]
        raw = torch.eye(3, 768, dtype=torch.float64)[[0, 1, 0]] * 3
        with (
            patch.object(text, "snapshot_download", return_value="/cached") as snapshot,
            patch.object(text, "embed", return_value=raw) as encode,
        ):
            result = text.embed_prompts(prompts)
        snapshot.assert_called_once_with(
            "google/embeddinggemma-2", revision="f9972ac22e696a105c482202646979e33e4b5a1e",
            local_files_only=True, token=False,
        )
        records, config = encode.call_args.args
        self.assertEqual(records, [{"capability_description": p} for p in prompts])
        self.assertEqual((config.encoder, config.representation), ("/cached", "pooled"))
        torch.testing.assert_close(result, raw.float() / 3)

    def test_cache_only_contains_exact_descriptions_from_all_splits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            accepted, expanded = root / "accepted.jsonl", root / "expanded.jsonl"
            prompts = ["A model that can sort.", "Move fruit.", "Pick up blocks."]
            lines = [
                json.dumps(dict(
                    capability_description=p, split=split, command="Drop it.",
                    pan=0.4, start_pan=-0.1, task_id="internal",
                ))
                for p, split in zip(prompts, ["train", "val", "test"])
            ]
            accepted.write_text(lines[0])
            expanded.write_text("\n".join(lines))
            vectors = torch.eye(3, 768)
            with patch.object(text, "embed_prompts", return_value=vectors) as encode:
                text.prepare(accepted, expanded, root)
            encode.assert_called_once_with(prompts)
            cache = torch.load(root / "embeddings.pt", weights_only=True)
            self.assertEqual(list(cache), prompts)
            torch.testing.assert_close(torch.stack(list(cache.values())), vectors)
            stats = json.loads((root / "stats.json").read_text())
            self.assertEqual(stats["duplicate_rows"], 1)
            self.assertEqual(stats["unique_descriptions"], 3)
