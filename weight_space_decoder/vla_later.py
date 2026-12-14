"""On the coordinator, verify all individual studies before fitting and testing the generator."""

import argparse
import json
import os
import subprocess
import sys
from hashlib import file_digest, sha256
from pathlib import Path

from filelock import FileLock, Timeout

from . import (
    vla_archive,
    vla_archive_eval,
    vla_device,
    vla_encoder,
    vla_generator,
    vla_validate,
)
from .vla_cache import ALL, ROOT

FIRST = ROOT / "selected"
TEACHERS = ROOT / "fit-teachers"
ARCHIVE = ROOT / "archive"
SPECIALISTS = ARCHIVE / "selected"
SUPERVISED = ROOT / "supervised.pt"
CLIMB = ROOT / "climb"
TEST = CLIMB / "test-220000-64"
RANGES = Path(".runs/beta-extrapolation/manifest.jsonl")
# The reviewed set replaces these first-pass files with independently tested fits.
REVIEWED = {"box", "drawer", "screwdriver"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _assets():
    """Report missing inputs for restoration without downloading or creating anything."""
    paths = {
        vla_generator.SOURCE: vla_generator.SOURCE_SHA256,
        **{vla_encoder.DIRECTORY / name: digest for name, digest in vla_encoder.FILES.items()},
        RANGES: "a952925d6e74b57df095f7aa71e75abf7218f7e05ce6a89d69ab0e613308509a",
    }
    return [
        str(path) for path, digest in paths.items() if not path.is_file() or _digest(path) != digest
    ]


def _broad():
    selected, overrides, missing, invalid = {}, {}, [], []
    for group in ALL:
        teacher = TEACHERS / f"{group}.safetensors"
        reviewed = (
            group in REVIEWED
            or teacher.exists()
            or teacher.with_suffix(".json").exists()
            or teacher.with_suffix(".jsonl").exists()
            or (TEACHERS / "simulation" / f"{group}.json").exists()
        )
        try:
            first = vla_validate.accepted(FIRST, group)
            digest = vla_validate.accepted(TEACHERS, group) if reviewed else first
        except (KeyError, TypeError, ValueError):
            digest = None
        if not digest:
            (invalid if reviewed else missing).append(group)
        elif not reviewed and not (FIRST / f"{group}.jsonl").is_file():
            missing.append(group)
        else:
            selected[group] = digest
            if reviewed and first != digest:
                overrides[group] = digest
    return selected, overrides, missing, invalid


def _validate_fit(evidence):
    report = _read(SUPERVISED.with_suffix(".json"))
    if not (
        report["sha256"] == _digest(SUPERVISED)
        and report["teachers"] == evidence["teachers"]
        and report["archive"]["included"] == evidence["included"]
        and report["archive"]["failed_simulations"] == evidence["failed_simulations"]
    ):
        raise ValueError(
            "The saved generator does not match its supervised fit or individual trials"
        )


def inspect():
    """Read actual simulation evidence, including each failed specialist's three fits."""
    teachers, overrides, missing, invalid = _broad()
    included, failures, pending = {}, {}, []
    problems = _assets()
    try:
        records = vla_archive.records()  # Validates 592 settings and 29,600 distinct starts.
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        records = []
        problems.append(str(exc))
    for record in records:
        digest = vla_archive_eval.accepted(SPECIALISTS, record)
        if digest:
            included[record.id] = {"group": record.group, "sha256": digest}
        elif attempts := vla_archive_eval.failed_attempts(ARCHIVE, record):
            failures[record.id] = attempts
        else:
            pending.append(record.id)
    evidence = {"teachers": teachers, "included": included, "failed_simulations": failures}
    fit = "not started"
    if SUPERVISED.with_suffix(".json").is_file():
        try:
            _validate_fit(evidence)
            fit = "verified"
        except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
            problems.append(str(exc))
            fit = "inconsistent"
    elif SUPERVISED.is_file() or SUPERVISED.with_suffix(".jsonl").is_file():
        problems.append(
            "Partial supervised fit. Inspect supervised.pt and supervised.jsonl before retrying."
        )
        fit = "incomplete"
    summary = {
        "ready": bool(included) and not (problems or missing or invalid or pending),
        "broad_passed": len(teachers),
        "broad_required": len(ALL),
        "broad_missing": missing,
        "reviewed_missing_or_invalid": invalid,
        "overrides": overrides,
        "specialists_passed": len(included),
        "specialists_below_threshold": len(failures),
        "specialists_unfinished": len(pending) if records else None,
        "unfinished_examples": pending[:8],
        "missing_or_invalid_inputs": problems,
        "supervised": fit,
        "evidence_sha256": sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest(),
    }
    return summary, evidence


def _run(device, name, *args):
    command = [sys.executable, "-u", "-m", "weight_space_decoder." + name, *map(str, args)]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True, env={**os.environ, "WSD_VLA_DEVICE": device})


def _probes(device):
    """Retest the exact frozen files on shifted layouts and altered observations."""
    report = _read(TEST / "report.json")
    for name, row in report["results"].items():
        for group, digest in row["after_sha256"].items():
            policy = CLIMB / "policies" / f"{digest}.safetensors"
            if _digest(policy) != digest:
                raise ValueError(f"Changed exported VLA for {group}")
            probes = {}
            if name == "familiar":
                probes["interventions"] = ["--interventions", "--count", 8]
            probes["range"] = ["--manifest", RANGES]
            for probe, options in probes.items():
                path = TEST / name / probe / f"{group}.json"
                if not path.exists():
                    _run(
                        device,
                        "vla_evaluate",
                        "--group",
                        group,
                        "--policy",
                        policy,
                        "--split",
                        "test",
                        "--output",
                        path,
                        *options,
                    )
                result = _read(path)
                if (result["sha256"], result["group"], result["split"]) != (digest, group, "test"):
                    raise ValueError(f"Mismatched frozen trial in {path}")


def _stages(device, evidence):
    _run(device, "vla_validate", "--assemble", FIRST, "--teachers", TEACHERS)
    if _read(TEACHERS / "verified.json") != evidence["teachers"]:
        raise ValueError("The assembled policies differ from the verified broad studies")
    if not SUPERVISED.with_suffix(".json").exists():
        _run(
            device, "vla_fit", "--teachers", TEACHERS, "--archive", SPECIALISTS, "--device", device
        )
    _validate_fit(evidence)
    _run(device, "vla_climb", "climb")
    _run(device, "vla_climb", "test", "--teachers", TEACHERS)
    if not (TEST / "weight-errors.json").exists():
        _run(device, "vla_fit", "--teachers", TEACHERS, "--score-rollouts", TEST)
    if not (TEST / "scene-selection.json").exists():
        _run(device, "vla_selection", TEST)
    _probes(device)
    _run(device, "vla_description_test")
    _run(device, "vla_archive_test", "--archive", SPECIALISTS, "--count", 5)


def _legacy_running():
    # The original local coordinator predates the shared lock and waits in the background.
    script = ROOT / "resume" / "later.py"
    if os.name != "posix" or not script.is_file():
        return False
    commands = subprocess.check_output(["ps", "-ax", "-o", "command="], text=True)
    return any(line.strip().endswith(str(script)) for line in commands.splitlines())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--status", action="store_true", help="Read only. Check restored training evidence."
    )
    mode.add_argument(
        "--device",
        choices=("cuda", "mps", "cpu"),
        help="Run on one coordinator, using this device for fitting and encoding.",
    )
    args = parser.parse_args(argv)
    summary, evidence = inspect()
    print(json.dumps(summary, indent=2), flush=True)
    if args.status:
        return 0
    if not summary["ready"]:
        print("Individual studies or inputs are missing. No later stages started.", file=sys.stderr)
        return 1
    try:
        with FileLock(ROOT / "later.lock", timeout=0):
            if _legacy_running():
                print("The original later.py coordinator is already active.", file=sys.stderr)
                return 1
            device = str(vla_device.training_device(args.device))
            _stages(device, evidence)
    except Timeout:
        print("Another coordinator holds the later-stage lock.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
