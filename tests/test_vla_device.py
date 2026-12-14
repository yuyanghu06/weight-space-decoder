"""Hardware routing checks for the offline camera, teacher and simulator paths."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import (
    vla_cache,
    vla_encoder,
    vla_policy,
    vla_runtime,
    vla_train,
)
from weight_space_decoder.vla_device import camera_device, training_device


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("WSD_VLA_DEVICE", None)
        vla_runtime._encoder_for.cache_clear()
        self.addCleanup(vla_runtime._encoder_for.cache_clear)

    def test_defaults_preserve_mac_and_require_nvidia_opt_in(self):
        with patch.object(torch.backends.mps, "is_available", return_value=True):
            self.assertEqual(camera_device().type, "mps")
            self.assertEqual(training_device().type, "cpu")
        with (
            patch.object(torch.backends.mps, "is_available", return_value=False),
            patch.object(torch.cuda, "is_available", return_value=True),
        ):
            self.assertEqual(camera_device().type, "cpu")
            self.assertEqual(training_device().type, "cpu")

    def test_cuda_reaches_both_camera_paths_and_fit_unless_overridden(self):
        os.environ["WSD_VLA_DEVICE"] = "cuda"
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(vla_cache, "FrozenEncoder") as offline,
            patch.object(vla_cache, "_project", return_value=torch.eye(32)),
            patch.object(vla_runtime, "FrozenEncoder") as live,
            patch.object(torch, "set_num_threads"),
        ):
            vla_cache._setup(Path("."))
            vla_runtime._encoder()
            vla_runtime._encoder()
            offline.return_value.to.assert_called_once_with(torch.device("cuda"))
            live.return_value.to.assert_called_once_with(torch.device("cuda"))
            self.assertEqual(training_device().type, "cuda")
            self.assertEqual(training_device("cpu").type, "cpu")
            os.environ["WSD_VLA_DEVICE"] = "cpu"
            vla_runtime._encoder()
            live.return_value.to.assert_called_with(torch.device("cpu"))

    def test_unavailable_cuda_fails_before_loading_models_or_data(self):
        os.environ["WSD_VLA_DEVICE"] = "cuda"
        with (
            patch.object(torch.cuda, "is_available", return_value=False),
            patch("sys.argv", ["vla_train", "--groups", "box"]),
            patch.object(torch, "set_num_threads"),
            patch.object(torch, "load") as load,
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA.*unavailable"):
                vla_cache._setup(Path("."))
            with self.assertRaisesRegex(RuntimeError, "CUDA.*unavailable"):
                vla_runtime._encoder()
            with self.assertRaisesRegex(RuntimeError, "CUDA.*unavailable"):
                vla_train.main()
            load.assert_not_called()

    def test_invalid_cuda_index_is_rejected(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
        ):
            self.assertEqual(training_device("cuda:0"), torch.device("cuda:0"))
            with self.assertRaisesRegex(RuntimeError, "cuda:1.*unavailable"):
                training_device("cuda:1")

    @unittest.skipUnless(
        all((vla_encoder.DIRECTORY / f).is_file() for f in vla_encoder.FILES),
        "Needs TinyCLIP",
    )
    def test_real_camera_features_and_fit_export_remain_cpu_compatible(self):
        os.environ["WSD_VLA_DEVICE"] = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = vla_runtime._encoder()
        self.addCleanup(encoder.cpu)
        self.assertEqual(
            next(encoder.vision.parameters()).device.type, camera_device().type
        )
        views = np.zeros((2, 128, 128, 3), dtype=np.uint8)
        tokens = encoder.images(views, 255 - views)
        self.assertEqual(tokens.device.type, "cpu")
        text = encoder.text(["Move the block."])
        self.assertEqual(text.device.type, "cpu")
        channels = torch.eye(vla_encoder.VISION_WIDTH, 32)
        sample = {
            "images": tokens @ channels,
            "actions": torch.zeros(2, 6),
            "steps": torch.arange(2),
            "success": True,
            "channels_sha256": vla_policy.channels_sha256(channels),
            "encoder": vla_encoder.SCHEMA,
        }
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "features").mkdir()
            torch.save(
                {"channels": channels, "encoder": vla_encoder.SCHEMA},
                root / "channels.pt",
            )
            for split in ("train", "guard"):
                torch.save(sample, root / "features" / f"box-{split}-00000.pt")
            # A tiny update forces a plateau, exercising both checkpoint reloads.
            report = vla_train.train(
                "box", root=root, output=root, patience=1, lr=1e-12
            )
            self.assertEqual(report["device"], os.environ["WSD_VLA_DEVICE"])
            self.assertTrue(report["converged"])
            weights = vla_policy.load(root / "box.safetensors")
            policy = vla_policy.Policy([weights], text, text)
            self.assertTrue(torch.isfinite(policy.step(tokens[:1])).all())
