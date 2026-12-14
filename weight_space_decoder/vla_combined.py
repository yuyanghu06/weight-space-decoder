"""Resume the six broad VLA fits that combine earlier demonstrations and corrections.

Run from the checkout with the copied .runs tree. The shared WSD_VLA_DEVICE
setting controls camera encoding and fitting. No generator or app is updated.
"""

import argparse
import gc
import json
import os
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock

from . import (
    vla_cache,
    vla_corrections,
    vla_evaluate,
    vla_expand,
    vla_train,
    vla_validate,
)

GROUPS = ("push", "rotate", "tool", "sort", "sort_three", "sort_boxes")
PADS = ("sort", "sort_three")
EXTRA = ("push", "sort_boxes")


def _clips(report):
    return {row["file"] for split in ("train", "guard") for row in report[split]}


def _fit(folder, group):
    path = folder / f"{group}.safetensors"
    fit = json.loads(path.with_suffix(".json").read_text())
    if not (
        fit["group"] == group
        and fit["converged"]
        and fit["sha256"] == sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError(f"Expected unchanged, converged weights in {path}")
    return fit


def _trials(path, group, digest, start, count):
    """A missing or mismatched screen cannot count as a failed attempt."""
    report = json.loads(path.read_text())
    rows = report["trials"]
    if not (
        report["group"] == group
        and report["split"] == "guard"
        and report["sha256"] == digest
        and len(rows) == count
        and all(
            row["condition"] == "normal"
            and row["sha256"] == digest
            and row["index"] == i
            and row["seed"] == vla_validate._seed(group, i)
            for i, row in enumerate(rows, start)
        )
    ):
        raise ValueError(f"Expected matching simulation results in {path}")


def _sources(group, root):
    initial = root / "extended"
    prior = _fit(initial, group)
    _trials(
        initial / "simulation" / f"{group}.json",
        group,
        prior["sha256"],
        vla_validate.START,
        vla_validate.COUNT,
    )
    if vla_validate.accepted(initial, group):
        raise ValueError(f"The extended {group} fit already passed its screen")
    practice = root / "practice"
    if (
        group == "sort_boxes"
        and not (practice / "refit/simulation/sort_boxes.json").is_file()
    ):
        raise FileNotFoundError(
            "Need the finished practice/refit/simulation/sort_boxes.json"
        )
    previous = json.loads((practice / "continue" / f"{group}.json").read_text())
    if not (
        previous["group"] == group
        and previous["converged"]
        and previous["previous_sha256"] == prior["sha256"]
        and previous["guard"] == prior["guard"]
    ):
        raise ValueError(
            f"Practice must use the same extended {group} fit and validation set"
        )
    return prior, _clips(prior) | _clips(previous)


def _require(required, features):
    available = {p.name for p in features.glob("*.pt")}
    if missing := required - available:
        raise ValueError(f"Missing original or practice recordings: {sorted(missing)}")


def _recoveries(group, digest):
    first = 512 if group in EXTRA else 128 if group in PADS else 192
    return {
        i: f"{group}-train-{i:05d}-correction-{digest[:12]}-4.pt"
        for i in range(first, first + 64)
    }


def _record_replays(group, root, scratch, digest, required):
    """A fresh rendering can lose or gain a recovery. Preserve both outcomes."""
    dense = scratch / "dense"
    attempts = []
    for index, name in _recoveries(group, digest).items():
        source = (dense / "corrections" / name).with_suffix(".json")
        attempt = json.loads(source.read_text())
        if not (
            attempt["group"] == group
            and attempt["split"] == "train"
            and attempt["starting_policy"] == digest
            and attempt["index"] == index
            and attempt["burst"] == 4
            and attempt["assisted"] is True
            and attempt["success"] is (dense / "features" / name).is_file()
        ):
            raise ValueError(
                f"Recovery result disagrees with its training recording: {source}"
            )
        attempts.append(dict(attempt, previous_success=name in required))
    report = {
        "previous_successes": sum(row["previous_success"] for row in attempts),
        "successes": sum(row["success"] for row in attempts),
        "lost": [
            r["index"] for r in attempts if r["previous_success"] and not r["success"]
        ],
        "gained": [
            r["index"] for r in attempts if not r["previous_success"] and r["success"]
        ],
        "attempts": attempts,
    }
    # Each new scratch directory has a unique name. Never overwrite the Mac
    # evidence or a previous retry, even when regenerating the same policy.
    directory = root / "combined" / "replays"
    directory.mkdir(exist_ok=True)
    with (directory / f"{scratch.name}.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(
        group,
        "assisted recoveries",
        report["previous_successes"],
        "->",
        report["successes"],
        "of 64",
        flush=True,
    )


def _expected(group, root, dense, digest, required):
    # Train reports store the original temporary path. Read both Windows and
    # POSIX separators when resuming a copied run after its views were removed.
    run = PureWindowsPath(dense).parent.name
    report = root / "combined" / "replays" / f"{run}.json"
    if not report.exists():
        return required  # Earlier Mac fits required all the original recordings.
    names = _recoveries(group, digest)
    rows = json.loads(report.read_text(encoding="utf-8"))["attempts"]
    if len(rows) != len(names) or any(
        row["starting_policy"] != digest
        or row["index"] != index
        or row["previous_success"] != (names[index] in required)
        for index, row in zip(names, rows)
    ):
        raise ValueError(f"Recovery report does not match the original fit: {report}")
    return (required - set(names.values())) | {
        names[r["index"]] for r in rows if r["success"]
    }


def _prepare(group, root, scratch, prior, required):
    dense = vla_expand._fill_recordings(group, root, scratch)
    features = dense / "features"
    _require(_clips(prior), features)
    start = min(_recoveries(group, prior["sha256"]))
    vla_corrections.collect(
        root / "extended" / f"{group}.safetensors",
        group,
        start,
        64,
        root=scratch,
        burst=4,
    )
    _record_replays(group, root, scratch, prior["sha256"], required)
    if group in EXTRA:
        vla_cache.prepare_dense(scratch, [group], "train", 512, 512, batch=48)
    expected = _expected(group, root, dense, prior["sha256"], required)
    _require(expected, features)
    print(group, "source clips verified", len(expected), flush=True)
    return dense


def _attempts(group, root, scratch, prior, required):
    work = root / "combined"
    dense = None
    for name in ("continue", "refit"):
        folder = work / name
        metadata = folder / f"{group}.json"
        if not metadata.exists():
            if dense is None:
                dense = _prepare(group, root, scratch, prior, required)
            torch.set_num_threads(1)
            options = (
                {"resume_from": root / "extended", "lr": 0.0003}
                if name == "continue"
                else {}
            )
            vla_train.train(
                group,
                root=dense,
                output=folder,
                label_pad_order=group in PADS,
                frame_balanced=True,
                motion_weight=64.0,
                **options,
            )
        fit = _fit(folder, group)
        expected = _expected(group, root, fit["root"], prior["sha256"], required)
        if not (
            expected <= _clips(fit)
            and fit["guard"] == prior["guard"]
            and fit["frame_balanced"]
            and fit["motion_weight"] == 64.0
            and fit["label_pad_order"] == (group in PADS)
            and fit.get("previous_sha256")
            == (prior["sha256"] if name == "continue" else None)
        ):
            raise ValueError(
                f"Unexpected combined training data or settings in {metadata}"
            )
        screen = folder / "simulation" / metadata.name
        if not screen.exists():
            print(group, name, vla_validate.check(folder, group), flush=True)
        _trials(screen, group, fit["sha256"], vla_validate.START, vla_validate.COUNT)
        if not vla_validate.accepted(folder, group):
            continue

        # These extra layouts measure repeatability. The original five decide selection.
        follow = work / f"{group}-additional.json"
        if not follow.exists():
            report = vla_evaluate.evaluate(
                metadata.with_suffix(".safetensors"),
                group,
                follow,
                split="guard",
                start=231_000,
                count=10,
            )
            print(group, name, report["summary"], flush=True)
        _trials(follow, group, fit["sha256"], 231_000, 10)
        with FileLock(root / "practice" / "collect.lock"):
            missing = vla_validate.assemble([folder], root / "selected")
            print("remaining", missing, flush=True)
        return


def run(groups=GROUPS, root=vla_cache.ROOT):
    for group in dict.fromkeys(groups):
        if vla_validate.accepted(root / "selected", group):
            print(group, "already verified", flush=True)
            continue
        prior, required = _sources(group, root)
        work = root / "combined"
        work.mkdir(exist_ok=True)
        # Hard links require the same volume as the source. Windows also keeps
        # mapped training files open until their tensor references are released.
        with TemporaryDirectory(
            dir=work, prefix=group + "-", ignore_cleanup_errors=os.name == "nt"
        ) as tmp:
            try:
                _attempts(group, root, Path(tmp), prior, required)
            finally:
                gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--root", type=Path, default=vla_cache.ROOT)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
