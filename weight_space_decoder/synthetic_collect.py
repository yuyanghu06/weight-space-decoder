"""Extend saved SO-101 collections on local disk and publish completed tasks."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .grasp_recovery import (
    DENSE_NORMAL_SEED_OFFSET,
    RECOVERY_SEED_OFFSET,
    RecoveryScene,
    run_dense_episode,
    run_recovery_episode,
)
from .synthetic_baseline import PILOT_EPISODES, PRODUCTION_EPISODES
from .synthetic_scene import SyntheticScene, _run_episode

SEEDS_PER_TASK = 1000
EVALUATION_SEED_START = 9_000_000


def _copy_original(source, folder, first_seed):
    """Keep original files and attempts byte-for-byte before extending the log."""
    log_path = source / "episodes.jsonl"
    log = log_path.read_bytes()
    if not log.endswith(b"\n"):
        raise ValueError(f"{log_path}: incomplete original log")
    saved = 0
    rows = log.splitlines()
    for index, line in enumerate(rows):
        row = json.loads(line)
        if row["seed"] != first_seed + index:
            raise ValueError(f"{log_path}: expected seed {first_seed + index}, got {row['seed']}")
        filename = f"{saved:03d}.npz" if row["metrics"]["success"] else None
        if row["file"] != filename:
            raise ValueError(f"{log_path}: file and success disagree at seed {row['seed']}")
        saved += int(filename is not None)
    filenames = {f"{index:03d}.npz" for index in range(saved)}
    if (saved != PILOT_EPISODES or not rows or not json.loads(rows[-1])["metrics"]["success"]
            or {path.name for path in source.glob("*.npz")} != filenames):
        raise ValueError(f"{source}: expected {PILOT_EPISODES} complete original episodes")
    folder.mkdir()
    (folder / "episodes.jsonl").write_bytes(log)
    for filename in sorted(filenames):
        shutil.copyfile(source / filename, folder / filename)
    return saved, len(rows)


def _extend_task(job):
    task, folder, destination, original, episodes, first_seed, recovery, stride = job
    if original is not None and original.exists():
        saved, attempt = _copy_original(original, folder, first_seed)
    else:
        folder.mkdir()
        saved, attempt = 0, 0

    if saved < episodes:
        scene = RecoveryScene if recovery else SyntheticScene
        with (folder / "episodes.jsonl").open("ab") as log, scene(task, first_seed + attempt) as sim:
            while saved < episodes and attempt < SEEDS_PER_TASK:
                seed = first_seed + attempt
                sim.reset_episode(seed)
                if recovery:
                    data, metrics = run_recovery_episode(sim, render=True, stride=stride)
                elif stride is not None:
                    data, metrics = run_dense_episode(sim, stride=stride)
                else:
                    data, metrics = _run_episode(sim, render=True)
                filename = None
                if metrics["success"]:
                    filename = f"{saved:03d}.npz"
                    np.savez_compressed(folder / filename, **data)
                    saved += 1
                row = {"seed": seed, "metrics": metrics, "file": filename}
                log.write((json.dumps(row) + "\n").encode())
                log.flush()
                attempt += 1
    if saved != episodes:
        raise RuntimeError(f"{task['id']}: saved {saved} of {episodes} episodes after {attempt} attempts")

    # The scratch directory and shared output may use different filesystems.
    # Copy to a hidden sibling first, so readers never see an incomplete task.
    with TemporaryDirectory(prefix=".publishing-", dir=destination.parent) as staging:
        staged_task = Path(staging) / folder.name
        shutil.copytree(folder, staged_task)
        staged_task.rename(destination)
    print(f"{task['id']}: published {saved} episodes from {attempt} attempts", flush=True)


def collect(tasks, output, *, scratch, original=None, episodes=PRODUCTION_EPISODES,
            workers=7, seed_offset=None, recovery=False, recovery_stride=None):
    task_ids = [task["id"] for task in tasks]
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("Expected a nonempty manifest with unique task IDs")
    if any(not name or name in {".", ".."} or Path(name).name != name for name in task_ids):
        raise ValueError("Task IDs must be single directory names")
    if recovery_stride not in (None, 10):
        raise ValueError("Dense recovery training uses a 10-action stride")
    dense_normal = recovery_stride is not None and not recovery
    minimum = RECOVERY_SEED_OFFSET if recovery else DENSE_NORMAL_SEED_OFFSET if dense_normal else 0
    if seed_offset is None:
        seed_offset = minimum
    if seed_offset < 0 or seed_offset + len(tasks) * SEEDS_PER_TASK >= EVALUATION_SEED_START:
        raise ValueError("Collection seeds must stay below 9000000, reserved for evaluation")
    if recovery or dense_normal:
        if original is not None or any(task.get("split") != "train" for task in tasks):
            raise ValueError("Recovery and dense normal recordings need separate training collections")
        if seed_offset < minimum or seed_offset + len(tasks) * SEEDS_PER_TASK > minimum + 1_000_000:
            raise ValueError("Collection seeds must stay within the recording mode's reserved range")
    if workers < 1 or not 1 <= episodes <= SEEDS_PER_TASK:
        raise ValueError("Expected positive workers and 1–1000 episodes")
    if original is not None:
        if not original.is_dir():
            raise ValueError(f"Original episode directory does not exist: {original}")
        if episodes < PILOT_EPISODES:
            raise ValueError(f"An extension must keep all {PILOT_EPISODES} original episodes")
    existing = next((output / name for name in task_ids if (output / name).exists()), None)
    if existing is not None:
        raise FileExistsError(f"Use a fresh output for this run. Task folder already exists: {existing}")
    scratch.mkdir(parents=True)
    output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (task, scratch / name, output / name, None if original is None else original / name,
         episodes, seed_offset + 1 + index * SEEDS_PER_TASK, recovery, recovery_stride)
        for index, (task, name) in enumerate(zip(tasks, task_ids))
    ]
    if workers == 1:
        for job in jobs:
            _extend_task(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_extend_task, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch", type=Path, required=True, help="fresh directory on node-local disk")
    parser.add_argument("--original", type=Path, help="existing 16-episode collection to preserve")
    parser.add_argument("--episodes", type=int, default=PRODUCTION_EPISODES)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--recovery", action="store_true",
                        help="record an off-axis wrist view and corrected grasp on training tasks")
    parser.add_argument("--recovery-stride", type=int, choices=(10,),
                        help="include wrist views every ten actions in normal or recovery recordings")
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    collect(tasks, args.output, scratch=args.scratch, original=args.original, episodes=args.episodes,
            workers=args.workers, seed_offset=args.seed_offset, recovery=args.recovery,
            recovery_stride=args.recovery_stride)


if __name__ == "__main__":
    main()
