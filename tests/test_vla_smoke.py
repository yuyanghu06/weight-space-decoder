"""Check the local VLA setup without downloading weights or fitting a model."""

import math
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from weight_space_decoder import vla_encoder, vla_policy, vla_smoke
from weight_space_decoder.so101 import ASSETS


class SmokeTests(unittest.TestCase):
    def test_unverified_teacher_is_rejected_before_replay(self):
        with (
            patch.object(vla_smoke.vla_archive_eval, "accepted", return_value=None),
            patch.object(vla_smoke.vla_archive_eval, "_policy") as load,
        ):
            with self.assertRaisesRegex(ValueError, "unverified selected policy"):
                vla_smoke._weights(SimpleNamespace(id="wrong"))
            load.assert_not_called()

    def test_changed_training_projection_is_rejected(self):
        channels = torch.ones(vla_encoder.VISION_WIDTH, 32)
        weights = vla_policy.pack(vla_policy.VLA().state_dict(), channels)
        changed = {"encoder": vla_encoder.SCHEMA, "channels": channels + 1}
        with (
            patch.object(vla_smoke.vla_archive_eval, "accepted", return_value="digest"),
            patch.object(vla_smoke.vla_archive_eval, "_policy", return_value=("digest", weights)),
            patch.object(torch, "load", return_value=changed),
            patch.object(torch, "save") as save,
        ):
            with self.assertRaisesRegex(ValueError, "training projection"):
                vla_smoke._weights(SimpleNamespace(id="example"))
            save.assert_not_called()

    @unittest.skipUnless(
        find_spec("mujoco") and (ASSETS / "so101.xml").is_file()
        and Path(".runs/weightgen/data/fit.pt").is_file()
        and Path(".runs/expanded592/skills.pt").is_file()
        and (vla_smoke.ROOT / "dense/channels.pt").is_file()
        and (vla_smoke.SELECTED / f"{vla_smoke.EXAMPLE}.safetensors").is_file()
        and all((vla_encoder.DIRECTORY / name).is_file() for name in vla_encoder.FILES),
        "Requires the restored VLA training files and MuJoCo",
    )
    def test_real_offline_replay_and_policy_forward_pass_on_cpu(self):
        with (
            patch.dict(os.environ, {"WSD_VLA_DEVICE": "cpu", "HF_HUB_OFFLINE": "1"}),
            patch("socket.create_connection", side_effect=AssertionError("Unexpected network use")),
        ):
            result = vla_smoke.check()
        self.assertEqual(result["teacher_id"], vla_smoke.EXAMPLE)
        self.assertEqual(result["demonstration_seed"], 123001)
        self.assertTrue(result["demonstration_success"])
        self.assertEqual(result["camera_pairs"], 2)
        self.assertEqual(result["camera_device"], "cpu")
        self.assertEqual(result["policy_device"], "cpu")
        self.assertEqual(len(result["first_prediction_rad"]), 6)
        self.assertTrue(all(map(math.isfinite, result["first_prediction_rad"])))
