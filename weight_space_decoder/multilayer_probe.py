"""Record fresh scripted episodes to measure overfitting on training tasks."""

import argparse
from errno import EEXIST, ENOTEMPTY
from hashlib import file_digest
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .synthetic_baseline import PRODUCTION_EPISODES
from .synthetic_collect import EVALUATION_SEED_START, SEEDS_PER_TASK
from .synthetic_scene import _collect_task

PROBE_SEED_START = 30_000_000
MAX_ATTEMPTS = 250
STUDIES = ("study", "set0", "set1", "set2", "set3")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def original_seed_band(paths):
    if len(paths) != PRODUCTION_EPISODES:
        raise ValueError(f"Expected {PRODUCTION_EPISODES} original training episodes")
    seeds = []
    for path in paths:
        with np.load(path, allow_pickle=False) as episode:
            if not episode["success"].item():
                raise ValueError(f"Original training episode failed: {path}")
            seeds.append(int(episode["seed"].item()))
    bands = {(seed - 1) // SEEDS_PER_TASK for seed in seeds}
    if (
        len(set(seeds)) != len(seeds)
        or len(bands) != 1
        or not all(0 < seed < EVALUATION_SEED_START for seed in seeds)
    ):
        raise ValueError("Expected distinct original seeds from one training task's reserved range")
    return bands.pop(), sorted(seeds)


def episode_paths(folder, first_seed, count):
    """Return only files indexed by successful and in-range attempt records."""
    attempts = [
        json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()
    ]
    if not count <= len(attempts) <= MAX_ATTEMPTS:
        raise ValueError(f"Unexpected number of probe attempts: {folder}")
    kept = []
    for index, attempt in enumerate(attempts):
        seed = first_seed + index
        if attempt["seed"] != seed:
            raise ValueError(f"Unexpected probe seed in {folder}: {attempt['seed']}")
        if attempt["metrics"]["success"]:
            filename = f"{len(kept):03d}.npz"
            if attempt["file"] != filename:
                raise ValueError(f"Unexpected probe filename in {folder}: {attempt['file']}")
            path = folder / filename
            with np.load(path, allow_pickle=False) as episode:
                if not episode["success"].item() or episode["seed"].item() != seed:
                    raise ValueError(f"Probe contents disagree with attempt log: {path}")
            kept.append(path)
        elif attempt["file"] is not None:
            raise ValueError(f"A failed probe attempt refers to a saved episode: {folder}")
    if len(kept) != count or not attempts[-1]["metrics"]["success"]:
        raise ValueError(f"Expected {count} successful probe recordings: {folder}")
    if set(folder.glob("*.npz")) != set(kept):
        raise ValueError(f"Probe folder contains unlisted episodes: {folder}")
    return kept


def validation_episodes(task, original_paths, output, *, count=4) -> list[Path]:
    """Collect once, then reuse verified probe files for later training rounds."""
    name = task["id"]
    if task["split"] != "train" or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Probe recordings require a training task with a file-safe ID")
    if not 1 <= count <= MAX_ATTEMPTS:
        raise ValueError(f"Choose 1–{MAX_ATTEMPTS} probe recordings")
    band, original_seeds = original_seed_band(list(original_paths))
    # Each expanded task already has a distinct 1,000-seed training band.
    # Mirror that band above 30 million so probes cannot share training or evaluation seeds.
    first_seed = PROBE_SEED_START + band * SEEDS_PER_TASK + 1
    identity = {"task": task, "original_seeds": original_seeds, "first_seed": first_seed, "count": count}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / name
    if not destination.exists():
        with TemporaryDirectory(dir=output, prefix=".probe-") as temporary:
            staged = Path(temporary) / name
            _collect_task((task, staged, count, first_seed))
            paths = episode_paths(staged, first_seed, count)
            metadata = {**identity, "episode_sha256": {p.name: digest(p) for p in paths}}
            (staged / "probe.json").write_text(json.dumps(metadata, allow_nan=False) + "\n")
            try:
                staged.rename(destination)
            except OSError as error:
                # Another worker may publish the same probe while this one records.
                if error.errno not in (EEXIST, ENOTEMPTY) or not destination.is_dir():
                    raise
    paths = episode_paths(destination, first_seed, count)
    metadata = json.loads((destination / "probe.json").read_text())
    expected = {**identity, "episode_sha256": {p.name: digest(p) for p in paths}}
    if metadata != expected:
        raise ValueError(f"Saved probe does not match its task or recorded inputs: {destination}")
    return paths


def collect_pending(source_root, study, output):
    tasks = {}
    for line in (source_root / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            task = json.loads(line)
            if task["split"] == "train":
                tasks[task["id"]] = task

    pending = set()
    for name in STUDIES:
        for path in (study / name / "tasks").glob("*.json"):
            record = json.loads(path.read_text())
            outcome = record["multilayer"]
            if outcome["trials"] != 5 or not 0 <= outcome["successes"] <= 5:
                raise ValueError(f"Expected five original rollout starts: {path}")
            if record["id"] not in tasks or path.stem != record["id"]:
                raise ValueError(f"Unexpected original study task: {path}")
            if outcome["successes"] < 4:
                pending.add(record["id"])
    for name, task in tasks.items():
        if name in pending:
            original = sorted((source_root / "episodes" / name).glob("*.npz"))
            validation_episodes(task, original, output)
    return len(pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(".runs/expanded"))
    parser.add_argument("--study", type=Path, default=Path(".runs/full"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    count = collect_pending(args.source_root, args.study, args.output or args.study / "probe")
    print(f"Held-out probe recordings ready for {count} training tasks.")
