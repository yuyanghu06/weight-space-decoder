"""Collect and verify 50 successful MuJoCo demonstrations per SO-101 skill."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .skill_scene import BEHAVIORS, family
from .synthetic_scene import FRAMES

ROOT = Path(".runs/skills")
DEMOS = 50
VARIANTS = 64
TRIALS = 5


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def task_list(behavior):
    tasks = family(behavior).tasks()
    if (len(tasks) != VARIANTS or len({t["id"] for t in tasks}) != VARIANTS
            or len({t["capability_description"] for t in tasks}) != VARIANTS
            or any(t["behavior"] != behavior or not re.fullmatch(r"[a-z0-9_-]+", t["id"])
                   or not t["command"] or not t["capability_description"] for t in tasks)):
        raise ValueError(f"Expected {VARIANTS} different tasks and descriptions for {behavior}")
    return tasks


def task_seed(behavior, index, evaluation=False):
    if not 0 <= index < VARIANTS:
        raise ValueError("Invalid variant number")
    base = 280_000_000 if evaluation else 240_000_000
    return base + (BEHAVIORS.index(behavior) * VARIANTS + index) * 1000


def record(scene):
    targets = np.asarray(scene.expert_targets(), dtype=np.float32)
    if targets.shape != (scene.horizon, 6) or scene.horizon not in (FRAMES, 2 * FRAMES):
        raise ValueError("Invalid expert command sequence")
    states = np.empty((scene.horizon + 1, scene.model.nq), dtype=np.float32)
    images = []
    for i, action in enumerate(targets):
        states[i] = scene.data.qpos
        if i % FRAMES == 0:
            images.append(scene.wrist_image().copy())
        scene.step(action)
    states[-1] = scene.data.qpos
    return dict(targets_rad=targets, qpos=states, wrist=np.stack(images)), scene.metrics()


def collect_one(root, behavior, index):
    task = task_list(behavior)[index]
    seed = task_seed(behavior, index)
    output = root / behavior / task["id"]
    output.mkdir(parents=True, exist_ok=True)
    demos, receipt = output / "demos.npz", output / "collection.json"
    source = digest(Path(family(behavior).__file__))
    if receipt.is_file():
        meta = json.loads(receipt.read_text())
        if (meta["demos_sha256"] != digest(demos) or meta["source_sha256"] != source
                or meta["task"] != task or meta["accepted"] != DEMOS):
            raise ValueError(f"Changed scene or demonstrations in {output}. Use a new run directory.")
        return task["id"], len(meta["attempts"])
    episodes, seeds, attempts = [], [], []
    with family(behavior).Scene(task, seed) as scene:
        for attempt in range(250):
            scene.reset_episode(seed + attempt)
            try:
                data, metrics = record(scene)
            except RuntimeError as error:
                if not str(error).startswith("Could not reach target point "):
                    raise
                attempts.append(dict(seed=scene.seed, success=False, reason=str(error)))
                continue
            attempts.append(dict(seed=scene.seed, **metrics))
            if metrics["success"]:
                episodes.append(data)
                seeds.append(scene.seed)
                if len(episodes) == DEMOS:
                    break
            if attempt == 9 and not seeds:
                break
    meta = dict(task=task, source_sha256=source, accepted=len(seeds), attempts=attempts)
    if len(seeds) != DEMOS:
        (output / "failed.json").write_text(json.dumps(meta, allow_nan=False))
        raise RuntimeError(f"{task['id']} collected {len(seeds)}/{DEMOS} in {len(attempts)} attempts")
    arrays = {k: np.stack([ep[k] for ep in episodes]) for k in episodes[0]}
    if len(np.unique(arrays["targets_rad"], axis=0)) != DEMOS:
        raise ValueError(f"Repeated demonstrations for {task['id']}")
    tmp = output / "collecting.npz"
    np.savez_compressed(tmp, seeds=np.asarray(seeds), **arrays)
    tmp.replace(demos)
    meta["demos_sha256"] = digest(demos)
    receipt.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
    return task["id"], len(attempts)


def jobs(args):
    for name in args.behaviors:
        for index in range(args.start, args.stop):
            yield args.output, name, index


def run(worker):
    parser = argparse.ArgumentParser(description=worker.__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--behaviors", nargs="+", choices=BEHAVIORS, default=BEHAVIORS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=VARIANTS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= VARIANTS or len(args.behaviors) != len(set(args.behaviors)):
        parser.error("Provide a valid variant range and no repeated behaviors")
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(worker, *job): job[1:] for job in jobs(args)}
        for i, future in enumerate(as_completed(pending), start=1):
            try:
                print(f"{i}/{len(pending)}", *future.result(), flush=True)
            except Exception as error:
                failures.append((pending[future], str(error)))
                print("FAILED", *failures[-1], flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} failed. First failure: {failures[0]}")


if __name__ == "__main__":
    run(collect_one)
