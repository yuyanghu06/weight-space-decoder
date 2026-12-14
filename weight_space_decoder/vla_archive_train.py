"""Re-render both views of archived training movements. Fit and test one VLA at a time."""

import argparse
import json
import shutil
from collections import defaultdict
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock, Timeout

from . import (
    vla_archive,
    vla_archive_eval,
    vla_cache,
    vla_contrast,
    vla_data,
    vla_train,
)
from .vla_encoder import SCHEMA

ROOT = vla_cache.ROOT / "archive"


def schedule(records):
    """Cover each available family once before revisiting any family."""
    groups = defaultdict(list)
    for row in records:
        groups[row.group].append(row)
    return [
        r for batch in zip_longest(*groups.values()) for r in batch if r is not None
    ]


@torch.inference_mode()
def render(record, directory, encoder, channels, digest):
    """Keep 10 of each setting's 50 original starts separate for validation loss."""
    features = directory / "features"
    features.mkdir(parents=True, exist_ok=True)
    order = tuple(record.task["colors"]) if record.group == "sort" else ()
    with ExitStack() as contexts:
        cameras = None
        for index, (seed, labels) in enumerate(
            zip(record.seeds, record.actions, strict=True)
        ):
            split = "train" if index < 40 else "guard"
            path = features / f"{record.group}-{split}-{index:05d}.pt"
            with vla_archive.scene(record, seed) as sim:
                if cameras is None:
                    cameras = contexts.enter_context(vla_data.Cameras(sim))
                ep = vla_data.record(
                    sim,
                    cameras,
                    labels.numpy(),
                    index,
                    "",
                    "",
                    settle=450 - len(labels),
                    dense=True,
                )
                success = (
                    vla_contrast.completed(sim.metrics(), order)
                    if order
                    else ep["success"]
                )
            images = vla_cache._encode(encoder, channels, ep["front"], ep["wrist"], 48)
            # Clone the slice so the saved file cannot retain an entire archive's storage.
            vla_cache._save(
                path,
                {
                    "images": images,
                    "actions": labels.clone(),
                    "steps": torch.arange(len(labels)),
                    "success": success,
                    "encoder": SCHEMA,
                    "channels_sha256": digest,
                    "order": order,
                    "seed": seed,
                    "archive_id": record.id,
                },
            )
            print(record.id, split, index, seed, len(images), success, flush=True)


def _retain(folder, destination, record):
    """Keep the complete original evidence for each qualifying setting."""
    digest = vla_archive_eval.accepted(folder, record)
    if not digest:
        return False
    (destination / "simulation").mkdir(parents=True, exist_ok=True)
    for suffix in (".safetensors", ".json", ".jsonl"):
        name = record.id + suffix
        shutil.copyfile(folder / name, destination / name)
    relative = Path("simulation") / f"{record.id}.json"
    shutil.copyfile(folder / relative, destination / relative)
    if vla_archive_eval.accepted(destination, record) != digest:
        raise ValueError("Copied specialist does not match its original trials")
    return True


def _available(records, output):
    """Keep each setting's fits and temporary views under one worker."""
    locks = output / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    for record in records:
        # The Mac's existing queue launches one child per setting. A local
        # reservation lets it pass Windows assignments without stopping a fit.
        remote = output / "reserved-windows.txt"
        if remote.is_file() and record.id in remote.read_text(encoding="utf-8").splitlines():
            print("Assigned to Windows", record.id, flush=True)
            continue
        lock = FileLock(locks / f"{record.id}.lock")
        try:
            lock.acquire(blocking=False)
        except Timeout:
            continue
        try:
            yield record
        finally:
            lock.release()


def run(records, output=ROOT, motion_weight=8.0):
    """Fit each variant to convergence, stopping after the first physical pass."""
    output.mkdir(parents=True, exist_ok=True)
    projection = vla_cache.ROOT / "dense" / "channels.pt"
    setup = None
    selected = output / "selected"
    for record in _available(records, output):
        if vla_archive_eval.accepted(selected, record):
            continue
        # Compare the joint loss alone and a stronger penalty for movement errors.
        attempts = [(output, motion_weight)]
        if motion_weight:
            attempts.extend(
                (output / name, value) for name, value in vla_archive_eval.RETRIES
                if value != motion_weight
            )
        with TemporaryDirectory(dir=output, prefix="views-") as scratch:
            for folder, weight in attempts:
                report = folder / f"{record.id}.json"
                if not report.exists():
                    if not (Path(scratch) / "features").exists():
                        if setup is None:
                            setup = vla_cache._setup(vla_cache.ROOT)
                        render(record, Path(scratch), *setup)
                    vla_train.train(
                        record.group,
                        root=Path(scratch),
                        channels=projection,
                        output=folder,
                        teacher_id=record.id,
                        motion_weight=weight,
                    )
                fit = json.loads(report.read_text())
                if not fit["converged"] or fit["motion_weight"] != weight:
                    raise ValueError(
                        f"Use a separate output location for this fit: {report}"
                    )
                if not (folder / "simulation" / report.name).exists():
                    wins = vla_archive_eval.check(folder, record)
                    print(record.id, folder, "simulation", wins, "of 5", flush=True)
                passed = _retain(folder, selected, record)
                print(record.id, folder, "accepted", passed, flush=True)
                if passed:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--motion-weight", type=float, default=8.0)
    args = parser.parse_args()
    records = schedule(vla_archive.records())
    if args.ids:
        by_id = {r.id: r for r in records}
        records = [by_id[key] for key in args.ids]
    run(records, args.output, args.motion_weight)
