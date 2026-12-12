from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder.cli import main
from weight_space_decoder.text import PromptEncoder, TextConfig


class PretrainingTests(unittest.TestCase):
    def test_offline_cli_trains_both_stages_and_merges_generated_adapter(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "sanity"
            log = io.StringIO()
            with patch("sys.argv", ["weight-space-decoder", "sanity-check", "--output", str(output)]):
                with redirect_stdout(log):
                    main()
            entries = [json.loads(line) for line in log.getvalue().splitlines() if line.startswith('{"stage"')]
            self.assertEqual([row["stage"] for row in entries], ["data", "codec", "planner"])
            self.assertEqual(entries[0]["conditioning_field"], "task_description")
            self.assertTrue(all(torch.isfinite(torch.tensor(row["train_loss"])) for row in entries[1:]))
            self.assertTrue(torch.isfinite(torch.tensor(entries[-1]["val_loss"])))

            report = json.loads((output / "sanity.json").read_text())
            generator = torch.load(report["checkpoint"], weights_only=True, map_location="cpu")
            codec = torch.load(output / "pretrained/codec.pt", weights_only=True, map_location="cpu")
            for name, value in codec["codec"].items():
                self.assertTrue(torch.equal(value, generator["codec"][name]), name)
            self.assertEqual(generator["planner_epoch"], 1)
            self.assertEqual(generator["text_dim"], 768)
            self.assertNotIn("joint_epoch", generator)
            self.assertEqual(report["merged_layers"], 2)
            self.assertLess(report["max_merge_output_error"], 1e-6)
            self.assertTrue((output / "merged/model.safetensors").is_file())

            encoder = PromptEncoder(TextConfig(**generator["config"]["text"]), torch.device("cpu"))
            features, mask = encoder(["sort red blocks", "move green blocks to the right tray"])
            self.assertEqual(features.shape, (2, 1, 768))
            self.assertTrue(mask.all())
            self.assertFalse(torch.equal(features[0], features[1]))


if __name__ == "__main__":
    unittest.main()
