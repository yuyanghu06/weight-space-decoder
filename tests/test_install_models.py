"""Exercise a clean beta install and a repeat run without network access."""

import unittest
from contextlib import chdir, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

from weight_space_decoder import hybrid_text
from weight_space_decoder import install_models as installer


class InstallTests(unittest.TestCase):
    def test_beta_destinations_and_pinned_encoder(self):
        paths = {name: str(path) for name, path, _ in installer.MODELS}
        self.assertEqual(
            paths,
            {
                "generator.pt": ".runs/retry592/camera/after.pt",
                "words.pt": ".runs/language263/words.pt",
                "sorting.pt": ".runs/sorting10k/climb/best.pt",
                "scenes.pt": ".runs/desktop-scenes/research-v2.pt",
                "general.pt": ".runs/general/climb/best.pt",
            },
        )
        self.assertEqual(
            [name for name, _, _ in installer.SCENES],
            ["v3/manifest.jsonl", "synthetic/tasks.jsonl", "synthetic/capabilities.jsonl"],
        )
        self.assertEqual(hybrid_text.ENCODER, "sentence-transformers/all-MiniLM-L6-v2")
        self.assertRegex(hybrid_text.REVISION, r"^[0-9a-f]{40}$")
        self.assertEqual(
            set(installer.ENCODER_FILES),
            {
                "config.json",
                "model.safetensors",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.txt",
            },
        )

    def test_missing_release_pins_stop_before_download(self):
        with patch.object(installer, "fetch") as fetch:
            for commit, digest in [("main", "0" * 64), ("0" * 40, "pending")]:
                with (
                    self.subTest(commit=commit, digest=digest),
                    patch.object(installer, "BETA_REVISION", commit),
                    patch.object(installer, "MODELS", [("general.pt", installer.GENERAL, digest)]),
                    self.assertRaisesRegex(ValueError, "pinned model commit"),
                ):
                    installer.install()
            fetch.assert_not_called()

    def test_clean_install_and_repeat_keep_alpha_files(self):
        def fixture(entries):
            result = []
            for name, dest, _ in entries:
                source = Path("hub") / name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(name.encode())
                result.append((name, dest, sha256(name.encode()).hexdigest()))
            return result

        with TemporaryDirectory() as temp, chdir(temp):
            models, scenes = fixture(installer.MODELS), fixture(installer.SCENES)
            previous = [Path(".runs/weightgen/generator.pt"), Path(".runs/desktop-scenes/scenes.pt")]
            for path in previous:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"alpha")

            with (
                patch.object(installer, "BETA_REVISION", "a" * 40),
                patch.object(installer, "MODELS", models),
                patch.object(installer, "SCENES", scenes),
                patch.object(
                    installer, "hf_hub_download", side_effect=lambda _, name, **kw: Path("hub") / name
                ) as download,
                patch.object(installer, "snapshot_download") as encoder,
                patch.object(installer, "validate_generator") as validate,
                patch.object(installer, "build") as build,
                redirect_stdout(StringIO()),
            ):
                installer.install()
                encoder.assert_called_once_with(
                    hybrid_text.ENCODER,
                    revision=hybrid_text.REVISION,
                    allow_patterns=installer.ENCODER_FILES,
                    token=False,
                )
                installer.install()
                expected = [
                    call(installer.REPO, name, repo_type=kind, revision=revision, token=False)
                    for kind, revision, entries in [
                        ("model", installer.BETA_REVISION, models),
                        ("dataset", installer.DATA_REVISION, scenes),
                    ]
                    for name, _, _ in entries
                ]
                self.assertEqual(download.call_args_list, expected)
                self.assertEqual(validate.call_count, 2)
                self.assertEqual(build.call_count, 2)

            for name, dest, _ in models + scenes:
                self.assertEqual(dest.read_bytes(), name.encode())
            for path in previous:
                self.assertEqual(path.read_bytes(), b"alpha")

    def test_validate_loads_each_generator_and_uses_the_local_scene_index(self):
        with (
            patch.object(installer.paraphrase_generator, "load_generator") as language,
            patch.object(installer.sorting_generator, "load") as sorting,
            patch("weight_space_decoder.general_generator", create=True) as general,
            patch("weight_space_decoder.desktop_research_scenes.select_scene") as select,
        ):
            installer.validate_generator()
        language.assert_called_once_with(installer.WORDS)
        sorting.assert_called_once_with()
        general.load.assert_called_once_with(installer.GENERAL)
        select.assert_called_once_with(installer.sorting_generator.PROMPT, overhead=True)

    def test_fetch_checks_the_hub_file_and_the_existing_local_copy(self):
        with TemporaryDirectory() as temp, chdir(temp):
            source = Path("hub.pt")
            source.write_bytes(b"movement")
            expected = sha256(source.read_bytes()).hexdigest()
            dest = installer.GENERAL
            args = ("model", "a" * 40, "general.pt", dest, expected)
            with patch.object(installer, "hf_hub_download", return_value=source) as download:
                installer.fetch(*args)
                self.assertEqual(dest.read_bytes(), b"movement")
                installer.fetch(*args)
                dest.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Unexpected file"):
                    installer.fetch(*args)
                download.assert_called_once_with(
                    installer.REPO,
                    "general.pt",
                    repo_type="model",
                    revision="a" * 40,
                    token=False,
                )
                dest.unlink()
                source.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Unexpected file"):
                    installer.fetch(*args)
                self.assertFalse(dest.exists())

    def test_incompatible_model_stops_install_before_scene_build(self):
        with (
            patch.object(installer, "BETA_REVISION", "a" * 40),
            patch.object(installer, "MODELS", [("general.pt", installer.GENERAL, "0" * 64)]),
            patch.object(installer, "fetch") as fetch,
            patch.object(installer, "snapshot_download"),
            patch.object(installer, "validate_generator", side_effect=ValueError("Invalid model")),
            patch.object(installer, "build") as build,
        ):
            with self.assertRaisesRegex(ValueError, "Invalid model"):
                installer.install()
            fetch.assert_called_once()
            build.assert_not_called()
