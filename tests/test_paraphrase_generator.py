"""Check the language front end independently of downloaded models and simulation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from weight_space_decoder import paraphrase_generator as pg


class ParaphraseGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(12)
        self.model = pg.Wording(["", "lift", "blue", "cube"], 4, width=16, heads=2)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = self.root / "base.pt"
        self.base.write_bytes(b"frozen")
        self.checkpoint = self.root / "words.pt"
        torch.save(dict(format=pg.FORMAT, config=self.model.config, encoder=pg.ENCODER,
                        revision=pg.REVISION, movement_sha256=pg.digest(self.base),
                        state=self.model.state_dict(), selection={}), self.checkpoint)

    def test_padding_does_not_change_the_words(self):
        x = torch.randn(2, 9, pg.WIDTH)
        x[:, :, 0] = 0
        out = self.model(x)
        torch.testing.assert_close(out, self.model(torch.nn.functional.pad(x, (0, 0, 0, 5))))
        self.assertTrue(out.isfinite().all())
        self.assertEqual(self.model.sentences(torch.tensor([[1, 2, 3, 0]])), ["lift blue cube"])
        out.square().mean().backward()
        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_only_the_predicted_sentence_reaches_movement_generator(self):
        movement = Mock()
        generated = [torch.randn(1, 25576)]
        movement.generate.return_value = generated
        with patch.object(pg, "load_movement", return_value=movement):
            combined = self.root / "combined.pt"
            pg.combine([self.checkpoint, self.checkpoint], combined)
            model = pg.load_generator(combined, self.base)
        self.assertEqual(len(model.language), 2)
        x = torch.randn(1, 6, pg.WIDTH)
        expected = self.model.sentences(self.model(x).argmax(-1))
        vectors = torch.randn(1, pg.WIDTH)
        with patch.object(pg, "tokens", return_value=x), patch.object(pg, "embed_prompts", return_value=vectors) as embed:
            result = model.generate_texts(["Request"], include_descriptions=True)
            embed.assert_called_once_with(expected)
            movement.generate.assert_called_once_with(vectors)
            self.assertEqual(result[0][1], expected[0])
            self.assertIs(result[0][0], generated[0])

    def test_rejects_changed_movement_checkpoint(self):
        self.base.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            pg.load_generator(self.checkpoint, self.base)


if __name__ == "__main__":
    unittest.main()
