"""Exercise a clean movement install and a repeat run without network access."""

from contextlib import chdir, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from weight_space_decoder import install_models as installer
from weight_space_decoder.movement import CHECKPOINT


class InstallTests(unittest.TestCase):
    def test_install_pins_one_movement_bundle_and_only_the_three_scene_inputs(self):
        self.assertRegex(installer.MODEL_REVISION, r"^[0-9a-f]{40}$")
        self.assertRegex(installer.MODEL_SHA, r"^[0-9a-f]{64}$")
        self.assertEqual(CHECKPOINT, Path(".runs/movement/movement.safetensors"))
        expected_scenes = ["v3/manifest.jsonl", "synthetic/tasks.jsonl", "synthetic/capabilities.jsonl"]
        self.assertEqual([name for name, _, _ in installer.SCENES], expected_scenes)
        with (
            patch.object(installer, "fetch") as fetch,
            patch.object(installer, "validate_bundle") as validate,
            patch.object(installer, "build") as build,
            patch.object(installer, "index_scenes") as index,
            redirect_stdout(StringIO()),
        ):
            installer.install()
        self.assertEqual(fetch.call_args_list, [
            call("model", installer.MODEL_REVISION, "movement.safetensors", CHECKPOINT, installer.MODEL_SHA),
            *(call("dataset", installer.DATA_REVISION, *entry) for entry in installer.SCENES),
        ])
        validate.assert_called_once_with(CHECKPOINT)
        index.assert_called_once_with(build.return_value)

    def test_fetch_checks_the_hub_file_and_the_existing_local_copy(self):
        with TemporaryDirectory() as temp, chdir(temp):
            source = Path("hub.safetensors")
            source.write_bytes(b"movement")
            expected = sha256(source.read_bytes()).hexdigest()
            args = ("model", installer.MODEL_REVISION, "movement.safetensors", CHECKPOINT, expected)
            with patch.object(installer, "hf_hub_download", return_value=source) as download:
                installer.fetch(*args)
                self.assertEqual(CHECKPOINT.read_bytes(), b"movement")
                installer.fetch(*args)
                CHECKPOINT.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Unexpected file"):
                    installer.fetch(*args)
                download.assert_called_once_with(
                    installer.REPO, "movement.safetensors", repo_type="model",
                    revision=installer.MODEL_REVISION, token=False,
                )
                CHECKPOINT.unlink()
                source.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Unexpected file"):
                    installer.fetch(*args)
                self.assertFalse(CHECKPOINT.exists())

    def test_malformed_bundle_stops_install_before_scene_indexing(self):
        with (
            patch.object(installer, "fetch"),
            patch.object(installer, "validate_bundle", side_effect=ValueError("Invalid model")),
            patch.object(installer, "build") as build,
        ):
            with self.assertRaisesRegex(ValueError, "Invalid model"):
                installer.install()
            build.assert_not_called()
