import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import movement_phrasing as phrasing


HOLD = "A model that can pick up green sticks on a plain table and hold them above their starting spot."
PLACE = "A model that can pick up orange cubes on a checkered table and put them in a white bowl on the left."


class PhrasingTests(unittest.TestCase):
    def test_placement_keeps_the_correct_relation_and_grammar(self):
        for plural, single, prep, dest in [
            ("orange cubes", "an orange cube", "in", "white bowl"),
            ("purple screwdrivers", "a purple screwdriver", "in", "brown box"),
            ("blue screwdrivers", "a blue screwdriver", "on", "black square mat"),
            ("pieces of brown bread", "a piece of brown bread", "on", "red plate"),
            ("yellow bananas", "a yellow banana", "on", "blue plate"),
            ("red blocks", "a red block", "on", "flat green target"),
        ]:
            with self.subTest(item=plural, destination=dest):
                original = (
                    f"A model that can pick up {plural} on a checkered table "
                    f"and put them {prep} a {dest} on the right."
                )
                prompts = phrasing.variations(original)
                self.assertEqual(len(set(prompts)), 8)
                self.assertNotIn(original, prompts)
                for prompt in prompts:
                    self.assertTrue(plural in prompt or single in prompt)
                    self.assertIn("checkered table", prompt)
                    self.assertIn(f"{dest} on the right", prompt)
                    self.assertNotIn("left", prompt)
                self.assertIn(f"{prep}to the {dest}", prompts[0])
                self.assertIn(f"{prep} the {dest}", prompts[1])

    def test_pickup_does_not_introduce_a_placement_or_starting_position(self):
        for prompt in phrasing.variations(HOLD):
            self.assertIn("green stick", prompt)
            self.assertIn("plain table", prompt)
            self.assertNotRegex(prompt, r"left|right|start|angle|joint|\d")
        with self.assertRaises(ValueError):
            phrasing.variations(PLACE + " Start the arm at 0.03 radians.")

    def test_augment_only_the_fit_prompts_in_order_and_reject_overlap(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            fit = {"ids": ["z", "a"], "texts": [HOLD, PLACE]}
            torch.save(fit, data / "fit.pt")
            for name in ("tune", "diagnostic"):
                torch.save({"ids": [name], "texts": ["held out"]}, data / f"{name}.pt")
            original = data / "capabilities.jsonl"
            original.write_text(json.dumps({"capability_description": "validation"}) + "\n")
            output = data / "augmented.pt"
            vectors = torch.arange(16 * 768, dtype=torch.float32).reshape(16, 768)
            with patch.object(phrasing, "embed_prompts", return_value=vectors) as encode:
                phrasing.prepare(data, original, output)
                result = torch.load(output, weights_only=True)
                self.assertEqual(result["ids"], fit["ids"])
                self.assertEqual(result["texts"], [phrasing.variations(HOLD), phrasing.variations(PLACE)])
                torch.testing.assert_close(result["embeddings"], vectors.reshape(2, 8, 768))
                overlap = result["texts"][0][0]
                original.write_text(json.dumps({"capability_description": overlap}) + "\n")
                with self.assertRaisesRegex(ValueError, "distinct"):
                    phrasing.prepare(data, original, output)
                encode.assert_called_once_with(result["texts"][0] + result["texts"][1])
