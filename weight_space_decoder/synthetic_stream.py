"""Fit published SO-101 demonstration folders with one warm policy."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch

from .synthetic_baseline import BATCH_SIZE, DRAWS, PRODUCTION_EPISODES
from .synthetic_fit import digest, fit_tasks, write_manifest


def manifest(path):
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate task IDs in {path}")
    return result


def ready_tasks(tasks, episodes, expected, poll_seconds):
    """Yield complete folders as they arrive, regardless of task list order."""
    pending = {task["id"]: task for task in tasks}
    expected_files = {f"{index:03d}.npz" for index in range(expected)}
    while pending:
        found = False
        for name, task in list(pending.items()):
            folder = episodes / name
            log = folder / "episodes.jsonl"
            if not log.exists() or len(list(folder.glob("*.npz"))) < expected:
                continue
            try:
                attempts = [json.loads(line) for line in log.read_text().splitlines()]
            except json.JSONDecodeError:
                # A directly written folder can still be flushing its final line.
                continue
            saved = [row["file"] for row in attempts if row["metrics"]["success"]]
            if len(saved) < expected:
                continue
            if (set(saved) != expected_files or len(saved) != expected
                    or {p.name for p in folder.glob("*.npz")} != expected_files
                    or attempts[-1]["file"] != f"{expected - 1:03d}.npz"):
                raise ValueError(f"Inconsistent completed episodes for {name}")
            found = True
            del pending[name]
            yield task
        if pending and not found:
            time.sleep(poll_seconds)


def copy_result(row, source, destination):
    """Copy both artifacts before the destination manifest can expose the row."""
    for key in ("adapter", "stats"):
        path = row[key]
        expected = row[f"{key}_sha256"]
        target = destination / path
        if target.is_file() and digest(target) == expected:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".safetensors.tmp")
        shutil.copyfile(source / path, temporary)
        if digest(temporary) != expected:
            temporary.unlink()
            raise ValueError(f"Fit artifact digest disagrees with manifest: {source / path}")
        os.replace(temporary, target)


def run(tasks, episodes, output, shared, source, profile, draws, batch_size, device,
        expected, poll_seconds):
    rows = [json.loads(line) for line in tasks.read_text().splitlines() if line.strip()]
    ids = {row["id"] for row in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Need unique, nonempty task IDs")
    if expected < 1 or poll_seconds <= 0:
        raise ValueError("Need a positive episode count and poll interval")
    if output.resolve() == shared.resolve():
        raise ValueError("Use separate local and shared fit folders")
    for directory in (output, shared):
        directory.mkdir(parents=True, exist_ok=True)
    local_path = output / "manifest.jsonl"
    shared_path = shared / "manifest.jsonl"
    local_rows, shared_rows = manifest(local_path), manifest(shared_path)
    if (local_rows.keys() | shared_rows.keys()) - ids:
        raise ValueError("Fit output contains task IDs outside the supplied list")
    # Restore previously published work if the node's temporary disk was replaced.
    for name, row in shared_rows.items():
        if name in local_rows and local_rows[name] != row:
            raise ValueError(f"Local and shared fit manifests disagree for {name}")
        copy_result(row, shared, output)
        local_rows[name] = row
    if shared_rows:
        write_manifest(local_path, local_rows.values())

    def publish(row):
        copy_result(row, output, shared)
        if row["id"] not in shared_rows:
            shared_rows[row["id"]] = row
            write_manifest(shared_path, shared_rows.values())

    fit_tasks(
        ready_tasks(rows, episodes, expected, poll_seconds), episodes, output,
        source, profile, draws, batch_size, device, publish=publish,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("tasks", "episodes", "output", "shared"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    parser.add_argument("--episodes", dest="expected", type=int, default=PRODUCTION_EPISODES)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
