"""Coordinator admission, restoration and sequencing. No real trainer or simulator runs."""

import json
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import call, patch

from filelock import FileLock

from weight_space_decoder import vla_later as later


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def broad(folder, group, contents):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{group}.safetensors").write_bytes(contents)
    digest = sha256(contents).hexdigest()
    (folder / f"{group}.jsonl").write_text("training log")
    write(
        folder / f"{group}.json",
        {
            "sha256": digest,
            "group": group,
            "converged": True,
            "guard": [{"file": f"{group}-guard-1.pt"}],
        },
    )
    trials = [
        {
            "sha256": digest,
            "index": i,
            "seed": later.vla_validate._seed(group, i),
            "condition": "normal",
            "success": i < 14,
        }
        for i in range(10, 15)
    ]
    write(
        folder / "simulation" / f"{group}.json",
        {"sha256": digest, "group": group, "split": "guard", "trials": trials},
    )
    return digest


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.assets = self.enterContext(patch.object(later, "_assets", return_value=[]))
        self.enterContext(patch.object(later, "ALL", ("box", "hold")))
        self.enterContext(patch.object(later, "REVIEWED", {"box"}))
        self.box = broad(later.TEACHERS, "box", b"reviewed")
        broad(later.FIRST, "box", b"original")
        self.hold = broad(later.FIRST, "hold", b"hold")
        self.accepted = SimpleNamespace(id="a", group="hold")
        self.failed = SimpleNamespace(id="b", group="box")
        self.records = self.enterContext(
            patch.object(later.vla_archive, "records", return_value=[self.accepted, self.failed])
        )
        self.passed = self.enterContext(
            patch.object(
                later.vla_archive_eval,
                "accepted",
                side_effect=lambda folder, record: "a123" if record.id == "a" else None,
            )
        )
        self.retries = self.enterContext(
            patch.object(
                later.vla_archive_eval,
                "failed_attempts",
                return_value={
                    key: {"successes": 2, "sha256": key} for key in ("motion", "position", "steady")
                },
            )
        )
        self.process = self.enterContext(patch.object(later.subprocess, "run"))

    def test_status_checks_real_broad_evidence_preserves_overrides_and_never_writes(self):
        before = {p: p.read_bytes() for p in Path(".").rglob("*") if p.is_file()}
        self.assertEqual(later.main(["--status"]), 0)
        result = json.loads(self.stdout.getvalue())
        self.assertTrue(result["ready"])
        self.assertEqual(result["overrides"], {"box": self.box})
        self.assertEqual(result["specialists_passed"], 1)
        self.assertEqual(result["specialists_below_threshold"], 1)
        self.assertEqual(
            self.passed.call_args_list,
            [call(later.SPECIALISTS, r) for r in (self.accepted, self.failed)],
        )
        self.retries.assert_called_once_with(later.ARCHIVE, self.failed)
        self.assertEqual(before, {p: p.read_bytes() for p in Path(".").rglob("*") if p.is_file()})
        self.process.assert_not_called()

    def test_damaged_override_and_incomplete_specialist_stop_immediately(self):
        (later.TEACHERS / "box.safetensors").write_bytes(b"changed")
        self.retries.return_value = None
        self.assertEqual(later.main(["--device", "cuda"]), 1)
        result = json.loads(self.stdout.getvalue())
        self.assertFalse(result["ready"])
        self.assertEqual(result["reviewed_missing_or_invalid"], ["box"])
        self.assertEqual(result["unfinished_examples"], ["b"])
        self.process.assert_not_called()

    def test_missing_restoration_and_wrong_broad_starts(self):
        self.records.side_effect = FileNotFoundError("skills.pt")
        self.assets.return_value = ["tinyclip/config.json"]
        path = later.FIRST / "simulation/hold.json"
        report = later._read(path)
        report["trials"][0]["seed"] += 1
        write(path, report)
        result, _ = later.inspect()
        self.assertFalse(result["ready"])
        self.assertEqual(result["broad_missing"], ["hold"])
        self.assertEqual(result["missing_or_invalid_inputs"], ["tinyclip/config.json", "skills.pt"])

    def test_duplicate_coordinators_stop_before_any_stage(self):
        with FileLock(later.ROOT / "later.lock"):
            self.assertEqual(later.main(["--device", "cuda"]), 1)
        with patch.object(later, "_legacy_running", return_value=True):
            self.assertEqual(later.main(["--device", "mps"]), 1)
        self.process.assert_not_called()

    def test_device_propagates_to_subprocesses(self):
        for device in ("cuda", "mps"):
            later._run(device, "vla_climb", "climb")
            args, kwargs = self.process.call_args
            self.assertEqual(args[0][-2:], ["weight_space_decoder.vla_climb", "climb"])
            self.assertTrue(kwargs["check"])
            self.assertEqual(kwargs["env"]["WSD_VLA_DEVICE"], device)

    def test_run_in_order_preserve_originals_and_verify_resumed_generator(self):
        _, evidence = later.inspect()
        calls = []

        def simulate(device, name, *args):
            self.assertEqual(device, "cuda")
            calls.append((name, *args))
            if name == "vla_validate":
                write(later.TEACHERS / "verified.json", evidence["teachers"])
            if name == "vla_fit" and "--score-rollouts" not in args:
                later.SUPERVISED.write_bytes(b"generator")
                write(
                    later.SUPERVISED.with_suffix(".json"),
                    {
                        "sha256": later._digest(later.SUPERVISED),
                        "teachers": evidence["teachers"],
                        "archive": {
                            "included": evidence["included"],
                            "failed_simulations": evidence["failed_simulations"],
                        },
                    },
                )
            if name == "vla_climb" and args[0] == "test":
                digest = self.hold
                policy = later.CLIMB / "policies" / f"{digest}.safetensors"
                policy.parent.mkdir(parents=True, exist_ok=True)
                policy.write_bytes(b"hold")
                write(
                    later.TEST / "report.json",
                    {
                        "results": {
                            variant: {"after_sha256": {"hold": digest}}
                            for variant in ("familiar", "unseen-1")
                        }
                    },
                )
            if name == "vla_evaluate":
                write(
                    args[args.index("--output") + 1],
                    {"group": "hold", "split": "test", "sha256": self.hold},
                )

        with (
            patch.object(later.vla_device, "training_device", return_value="cuda"),
            patch.object(later, "_run", simulate),
        ):
            self.assertEqual(later.main(["--device", "cuda"]), 0)
        self.assertEqual(
            [row[0] for row in calls],
            [
                "vla_validate",
                "vla_fit",
                "vla_climb",
                "vla_climb",
                "vla_fit",
                "vla_selection",
                "vla_evaluate",
                "vla_evaluate",
                "vla_evaluate",
                "vla_description_test",
                "vla_archive_test",
            ],
        )
        self.assertEqual(calls[1][-2:], ("--device", "cuda"))
        self.assertEqual(calls[2][1], "climb")
        self.assertEqual(calls[3][1], "test")
        self.assertEqual(sum("--interventions" in row for row in calls), 1)
        self.assertEqual(sum("--manifest" in row for row in calls), 2)
        self.assertEqual(later.inspect()[0]["supervised"], "verified")
        later.SUPERVISED.write_bytes(b"different")
        self.assertEqual(later.inspect()[0]["supervised"], "inconsistent")
        self.assertEqual(later.main(["--device", "cuda"]), 1)
        self.process.assert_not_called()
