"""Verify the shared multimodal inputs independently of task success."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from weight_space_decoder import vla_encoder as enc


class _Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()), requires_grad=False)

    def forward(self, pixel_values, interpolate_pos_encoding):
        self.inputs = pixel_values
        self.interpolate = interpolate_pos_encoding
        patches = pixel_values[:, 0, ::16, ::16].flatten(1)
        tokens = torch.cat((torch.zeros(len(patches), 1), patches), 1)
        return SimpleNamespace(last_hidden_state=(tokens * self.scale)[:, :, None].expand(-1, -1, 256))


class EncoderTests(unittest.TestCase):
    def setUp(self):
        with patch.object(enc, "_shared", return_value=(SimpleNamespace(vision_model=_Vision()), None)):
            self.model = enc.FrozenEncoder()

    def test_views_are_interleaved_by_sample_and_spatial_order_is_preserved(self):
        front = np.zeros((2, 128, 128, 3), dtype=np.uint8)
        wrist = np.full_like(front, 255)
        front[1, 16, 32] = [255, 127, 64]
        wrist[1, 0, 0] = 0
        features = self.model.images(front, wrist)
        self.assertEqual(features.shape, (2, 2, 64, enc.VISION_WIDTH))
        self.assertEqual(features.dtype, torch.float32)
        self.assertEqual(features.device.type, "cpu")
        self.assertFalse(features.requires_grad)
        self.assertTrue(self.model.vision.interpolate)
        expected = torch.from_numpy(np.stack([front[0], wrist[0], front[1], wrist[1]]))
        normalized = (expected.float()/255 - torch.tensor(enc.MEAN)) / torch.tensor(enc.STD)
        torch.testing.assert_close(self.model.vision.inputs, normalized.permute(0, 3, 1, 2))
        patches = normalized[:, ::16, ::16, 0].reshape(2, 2, 64)
        torch.testing.assert_close(features[..., 0], patches)

    def test_trainable_head_can_use_features_but_cannot_train_the_encoder(self):
        self.model.train()
        self.assertFalse(any(m.training for m in self.model.modules()))
        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
        view = np.zeros((1, 128, 128, 3), dtype=np.uint8)
        head = nn.Linear(enc.VISION_WIDTH, 1)
        head(self.model.images(view, view)).sum().backward()
        self.assertIsNotNone(head.weight.grad)
        self.assertIsNone(self.model.vision.scale.grad)

    def test_invalid_camera_pairs_and_text_are_rejected(self):
        valid = np.zeros((1, 128, 128, 3), dtype=np.uint8)
        for invalid in (valid.astype(np.float32), valid[0], valid[:, :64], valid[..., :1], valid[:0]):
            with self.assertRaises(ValueError):
                self.model.images(valid, invalid)
        for invalid in ("single string", [" "], [None]):
            with self.assertRaises(ValueError):
                self.model.text(invalid)

    def test_schema_identifies_shared_checkpoint_and_preprocessing(self):
        for part in (enc.MODEL, enc.REVISION, "front,wrist", "128x128", "64,256", "512"):
            self.assertIn(part, enc.SCHEMA)

    @unittest.skipUnless(all((enc.DIRECTORY / f).is_file() for f in enc.FILES), "Needs TinyCLIP")
    def test_image_and_text_share_one_local_frozen_model(self):
        model = enc.FrozenEncoder()
        shared, _ = enc._shared()
        self.assertIs(model.vision, shared.vision_model)
        self.assertFalse(any(p.requires_grad for p in shared.parameters()))
        front = np.zeros((1, 128, 128, 3), dtype=np.uint8)
        pair = model.images(front, 255 - front)
        self.assertTrue(torch.isfinite(pair).all())
        self.assertFalse(torch.equal(pair[:, 0], pair[:, 1]))
        self.assertTrue(torch.equal(pair, model.images(front, 255 - front)))
        strings = ["Control the arm using cameras.", "Sort red before blue.", "Sort blue before red."]
        actual = model.text(strings)
        self.assertEqual(actual.shape, (3, 512))
        self.assertFalse(torch.equal(actual[1], actual[2]))
        self.assertFalse(actual.requires_grad)
        torch.testing.assert_close(actual.norm(dim=1), torch.ones(3))
        torch.testing.assert_close(actual, torch.cat([enc.embed_prompts([s]) for s in strings]))
        with self.assertRaisesRegex(ValueError, "77"):
            model.text(["word " * 80])
