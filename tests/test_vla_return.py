"""Exercise the Windows return with real ZIP files and no Hub or archive writes."""

import io
import json
import stat
import sys
import unittest
import warnings
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from huggingface_hub.hf_api import RepoFile

from weight_space_decoder import vla_return as handback

HEAD = "a" * 40
UPLOAD = "b" * 40
ASSIGNMENT = b"first\nsecond\n"


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.ids = self.root / "windows.txt"
        self.reserved = self.root / "reserved-windows.txt"
        for path in (self.ids, self.reserved):
            path.write_bytes(ASSIGNMENT)
        self.enterContext(
            patch.multiple(
                handback,
                IDS=self.ids,
                RESERVED=self.reserved,
                IDS_SHA256=sha256(ASSIGNMENT).hexdigest(),
            )
        )
        # The evidence validator has its own round-trip tests. Substitute only
        # temporary copies here and ensure the transport invokes both checks.
        self.records = [SimpleNamespace(id=k) for k in ("first", "second")]
        self.enterContext(
            patch.object(handback.transfer, "_records", return_value=self.records)
        )
        self.local = self.enterContext(
            patch.object(handback.transfer, "transfer", side_effect=self._transfer)
        )
        self.hub = self.enterContext(patch.object(handback, "HfApi"))
        self.api = self.hub.return_value
        self.api.repo_info.return_value = SimpleNamespace(
            id=handback.REPO, private=True, sha=HEAD
        )
        self.remote = self.root / "complete.zip"
        self.api.get_paths_info.side_effect = self._info
        self.api.upload_file.side_effect = self._upload
        self.api.hf_hub_download.return_value = str(self.remote)

    def _transfer(self, mode, ids, bundle):
        self.assertEqual(ids.read_bytes(), ASSIGNMENT)
        files = {}
        for name, folders in (
            ("first", (handback.transfer.SELECTED,)),
            ("second", handback.transfer.ATTEMPTS),
        ):
            for folder in folders:
                for relative in handback.transfer._files(folder, name):
                    data = relative.as_posix().encode() + b"\r\n"
                    files[relative.as_posix()] = sha256(data).hexdigest()
                    if mode == "export":
                        (bundle / relative).parent.mkdir(parents=True, exist_ok=True)
                        (bundle / relative).write_bytes(data)
                    else:
                        self.assertEqual((bundle / relative).read_bytes(), data)
        result = {
            "files": files,
            "results": {"first": {"accepted": "ok"}, "second": {"failed": {}}},
        }
        if mode == "export":
            (bundle / "manifest.json").write_text(json.dumps(result))
        else:
            self.assertEqual(
                json.loads((bundle / "manifest.json").read_bytes()), result
            )
        return result

    def _info(self, **kw):
        self.assertEqual(kw["paths"], [handback.REMOTE])
        self.assertTrue(kw["expand"])
        self.assertIn(kw["revision"], (HEAD, UPLOAD))
        if not self.remote.exists():
            return []
        size = self.remote.stat().st_size
        return [
            RepoFile(
                path=handback.REMOTE,
                size=size,
                oid="d" * 40,
                lfs={
                    "oid": handback._digest(self.remote),
                    "size": size,
                    "pointerSize": 64,
                },
                lastCommit={
                    "id": UPLOAD,
                    "date": "2026-12-14T12:00:00Z",
                    "title": "results",
                },
            )
        ]

    def _upload(self, **kw):
        self.assertEqual(kw["revision"], handback.BRANCH)
        self.assertEqual(kw["parent_commit"], HEAD)
        self.assertEqual(
            kw["path_in_repo"], "vla/windows-20261214/returns/complete.zip"
        )
        self.assertIs(kw["create_pr"], False)
        self.assertFalse(self.remote.exists())
        self.remote.write_bytes(kw["path_or_fileobj"].read_bytes())
        return SimpleNamespace(oid=UPLOAD)

    def _cli(self, *args):
        with (
            patch.object(sys, "argv", ["vla_return", *args]),
            redirect_stdout(io.StringIO()) as out,
        ):
            handback.main()
        return json.loads(out.getvalue())

    def test_round_trip_uses_one_private_file_and_exact_reported_commit(self):
        self.assertEqual(self._cli("status"), {"complete": False, "revision": None})
        self.api.upload_file.assert_not_called()
        self.api.hf_hub_download.assert_not_called()
        self.local.assert_not_called()
        result = self._cli("upload")
        self.assertEqual(result["revision"], UPLOAD)
        self.assertTrue(result["complete"])
        self.assertEqual(self._cli("status"), result)
        self.api.hf_hub_download.assert_not_called()
        received = self._cli("receive", "--revision", UPLOAD)
        self.assertEqual(received, {**result, "accepted": 1, "failed": 1})
        self.assertEqual(
            [call.args[0] for call in self.local.call_args_list], ["export", "import"]
        )
        self.api.hf_hub_download.assert_called_once()
        self.assertEqual(self.api.hf_hub_download.call_args.kwargs["revision"], UPLOAD)
        for request in self.api.method_calls:
            self.assertIs(request.kwargs["token"], True)
            self.assertEqual(request.kwargs["repo_type"], "dataset")
            self.assertEqual(
                request.kwargs["repo_id"],
                "yuyanghu06/weight-space-decoder-training-archive",
            )
        for call in self.api.repo_info.call_args_list:
            self.assertEqual(call.kwargs["revision"], "vla-windows-20261214")

    def test_cannot_overwrite_or_receive_unrelated_commit(self):
        handback.upload()
        with self.assertRaises(FileExistsError):
            handback.upload()
        self.api.upload_file.assert_called_once()
        with self.assertRaisesRegex(ValueError, "exact return commit"):
            handback.receive(HEAD)
        self.api.hf_hub_download.assert_not_called()

    def test_requires_reviewed_assignment_and_matching_mac_reservation(self):
        self.ids.write_bytes(b"first\n")
        with self.assertRaisesRegex(ValueError, "reservation"):
            handback.upload()
        self.ids.write_bytes(ASSIGNMENT)
        self.reserved.write_bytes(b"second\n")
        with self.assertRaisesRegex(ValueError, "reservation"):
            handback.receive()
        self.local.assert_not_called()
        self.api.upload_file.assert_not_called()
        self.api.hf_hub_download.assert_not_called()

    def test_no_transfer_when_repo_is_public_or_redirected(self):
        for repo, private in ((handback.REPO, False), ("another/dataset", True)):
            self.api.repo_info.return_value = SimpleNamespace(
                id=repo, private=private, sha=HEAD
            )
            for action in (handback.upload, handback.receive, handback.status):
                with self.assertRaisesRegex(ValueError, "private"):
                    action()
        self.api.upload_file.assert_not_called()
        self.api.hf_hub_download.assert_not_called()

    def test_incomplete_export_never_uploads(self):
        self.local.side_effect = ValueError("unfinished specialist")
        with self.assertRaisesRegex(ValueError, "unfinished"):
            handback.upload()
        self.api.upload_file.assert_not_called()

    def test_reject_invalid_hub_metadata_and_download_hash(self):
        handback.upload()
        self.local.reset_mock()
        old = self._info(paths=[handback.REMOTE], expand=True, revision=HEAD)
        self.api.get_paths_info.side_effect = None
        self.api.get_paths_info.return_value = old
        old[0].lfs.sha256 = "e" * 64
        with self.assertRaisesRegex(ValueError, "hash or size"):
            handback.receive()
        old[0].lfs = None
        with self.assertRaisesRegex(ValueError, "Hub hash"):
            handback.receive()
        self.local.assert_not_called()

    def test_reject_changed_manifest_before_local_import(self):
        handback.upload()
        self.local.reset_mock()
        with ZipFile(self.remote) as zip_file:
            entries = {name: zip_file.read(name) for name in zip_file.namelist()}
        entries["manifest.json"] += b" "
        with ZipFile(self.remote, "w") as modified:
            for name, data in entries.items():
                modified.writestr(name, data)
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            handback.receive()
        self.local.assert_not_called()

    def test_reject_oversized_archive_before_extraction(self):
        handback.upload()
        self.local.reset_mock()
        for limit in ("MAX_METADATA", "MAX_EVIDENCE"):
            with (
                patch.object(handback, limit, 1),
                self.assertRaisesRegex(ValueError, "size"),
            ):
                handback.receive()
        self.local.assert_not_called()

    def test_reject_path_escapes_duplicates_and_symbolic_links(self):
        handback.upload()
        self.local.reset_mock()
        original = self.remote.read_bytes()
        link = ZipInfo("link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        outside = self.root / "escape"
        for extra in ("../escape", str(outside), "C:\\escape", "manifest.json", link):
            self.remote.write_bytes(original)
            with warnings.catch_warnings(), ZipFile(self.remote, "a") as zip_file:
                warnings.simplefilter("ignore", UserWarning)
                zip_file.writestr(extra, "unsafe")
            with self.assertRaises(ValueError):
                handback.receive()
            self.assertFalse(outside.exists())
        self.local.assert_not_called()
