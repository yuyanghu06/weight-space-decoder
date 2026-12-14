"""Verify private handoff extraction using disposable files, without Hub credentials."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from weight_space_decoder import vla_handoff as handoff


class RestoreTest(unittest.TestCase):
    def test_windows_entry_points_import_without_unix_resource(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, torch; sys.modules['resource'] = None; "
                    "from weight_space_decoder import vla_later, vla_workers, vla_smoke, "
                    "vla_combined, vla_fit, vla_climb, vla_confirm, vla_return"
                ),
            ],
            check=True,
        )

    def test_full_takeover_preserves_existing_windows_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            root = repo / ".runs"
            groups = {}
            for name, key in [
                ("core", "vla/dense/channels.pt"),
                ("progress", "vla/handoff/windows.txt"),
                ("generator", "expanded592/reward/best.pt"),
                ("selection", "desktop-scenes/research-v2.pt"),
                ("takeover", "vla/handoff/takeover.txt"),
                ("broad-tool", "vla/diverse/dense/features/tool.pt"),
            ]:
                data = name.encode()
                archive = repo / f"{name}.zip"
                with ZipFile(archive, "w") as out:
                    out.writestr(key, data)
                groups[name] = {
                    "name": archive.name,
                    "sha256": handoff._hash(archive),
                    "files": {key: [len(data), hashlib.sha256(data).hexdigest()]},
                }
            (repo / "coordinator.json").write_text(json.dumps(groups))
            previous = root / "vla/handoff/windows.txt"
            previous.parent.mkdir(parents=True)
            previous.write_bytes(b"progress")
            local_result = root / "vla/archive/selected/windows.safetensors"
            local_result.parent.mkdir(parents=True)
            local_result.write_bytes(b"trained locally")
            with (
                patch.object(handoff, "_fetch", side_effect=lambda n, *_: repo / n),
                patch("huggingface_hub.snapshot_download") as download,
            ):
                handoff.restore(full=True, root=root)
            download.assert_called_once()
            self.assertEqual(previous.read_bytes(), b"progress")
            self.assertEqual(local_result.read_bytes(), b"trained locally")
            self.assertEqual(
                (root / "vla/handoff/takeover.txt").read_bytes(), b"takeover"
            )
            self.assertTrue((root / "vla/diverse/dense/features/tool.pt").is_file())

    def test_refuses_conflicts_and_supports_repeated_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "snapshot.zip"
            name = "vla/archive/fixture.json"
            with ZipFile(archive, "w") as out:
                out.writestr(name, b"ok")
            entries = {name: [2, hashlib.sha256(b"ok").hexdigest()]}
            self.assertEqual(handoff._restore(archive, entries, root), 1)
            self.assertEqual(handoff._restore(archive, entries, root), 0)
            (root / name).write_bytes(b"my")
            with self.assertRaisesRegex(ValueError, "differs"):
                handoff._restore(archive, entries, root)
            self.assertEqual((root / name).read_bytes(), b"my")

    def test_rejects_bad_bytes_unknown_files_and_escape(self):
        for name in ("bad", "../escape", "C:/escape", "unexpected"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                file = root / "snapshot.zip"
                with ZipFile(file, "w") as out:
                    out.writestr(name, b"x")
                entries = {name: [1, "wrong-digest"]} if name != "unexpected" else {}
                with self.assertRaises(ValueError):
                    handoff._restore(file, entries, root)
                self.assertEqual(list(root.iterdir()), [file])
