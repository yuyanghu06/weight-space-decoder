"""Train multilayer specialists and admit those that succeed on fresh simulations."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import file_digest
import json
from pathlib import Path

import torch

from .full_adapter import FullAdapterSwap
from .multilayer import BLOCKS, train
from .policy import Profile, SO101Policy
from .synthetic_baseline import NOISE_SEED, PRODUCTION_EPISODES
from .synthetic_fit import PROFILE_PATH
from .synthetic_rollout import DRAW_SEEDS, play
from .synthetic_scene import FPS, FRAMES, SyntheticScene

FRESH_START = 10_000_000
TRIALS = 5
MIN_SUCCESSES = 4
PREFERRED = {
    "place-in-container": "synth-purple-cube-white-bowl-left-checker",
    "place-on-target": "synth-red-block-white-target-left-plain",
    "grasp": "synth-red-toy-hold-left-plain",
}


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def indexed(rows):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate task IDs in input manifest")
    return result


def atomic_write(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def save_json(path, record):
    atomic_write(path, json.dumps(record, allow_nan=False) + "\n")


def select_tasks(rows):
    families = defaultdict(list)
    for index, row in enumerate(rows):
        if row["split"] == "train":
            families[row["group"]].append((index, row))
    if len(families) != 6 or any(len(group) != 40 for group in families.values()):
        raise ValueError("Expected 40 training tasks in each of the six expanded families")
    for name, group in families.items():
        if name in PREFERRED:
            group.sort(key=lambda entry: entry[1]["id"] != PREFERRED[name])
    return [entry for group in zip(*families.values(), strict=True) for entry in group]


def training_inputs(root, task, original_fit, profile_hash):
    name = task["id"]
    if any(original_fit.get(key) != value for key, value in task.items()):
        raise ValueError(f"Original fit manifest differs from the task: {name}")
    if original_fit["profile_sha256"] != profile_hash:
        raise ValueError(f"Profile differs from the original fit: {name}")
    relative = f"adapters/{name}.safetensors"
    if original_fit["adapter"] != relative or original_fit["episodes"] != PRODUCTION_EPISODES:
        raise ValueError(f"Expected the original 50-episode specialist: {name}")
    adapter = root / "fit" / relative
    if digest(adapter) != original_fit["adapter_sha256"]:
        raise ValueError(f"Original adapter hash changed: {name}")
    episodes = sorted((root / "episodes" / name).glob("*.npz"))
    names = [f"{index:03d}.npz" for index in range(PRODUCTION_EPISODES)]
    if [path.name for path in episodes] != names:
        raise ValueError(f"Expected exactly {PRODUCTION_EPISODES} numbered episodes: {name}")
    if {path.name: digest(path) for path in episodes} != original_fit["episode_sha256"]:
        raise ValueError(f"Episode hashes changed: {name}")
    return adapter, episodes


def _merged_coverage(swap, initial):
    changes = swap.merged_changes(initial)
    if len(changes) != 305:
        raise ValueError(f"Expected 305 merged SmolVLA weights, checked {len(changes)}")
    changed = sorted(name for name, differs in changes.items() if differs)
    changed_blocks = {}
    for stage, (prefix, count) in BLOCKS.items():
        names = {
            int(name.removeprefix(prefix + ".").split(".", 1)[0])
            for name in changed if name.startswith(prefix + ".")
        }
        if names != set(range(count)):
            raise ValueError(f"Incomplete merged {stage} coverage: changed blocks {sorted(names)}")
        changed_blocks[stage] = len(names)
    return {
        "initial_adapter_sha256": digest(initial),
        "checked_weights": len(changes),
        "changed_blocks": changed_blocks,
        "changed_weights": changed,
        "unchanged_weights": sorted(name for name, differs in changes.items() if not differs),
        "dtypes": sorted({str(swap.policy.get_submodule(name).weight.dtype) for name in changes}),
    }


def evaluate(runner, swap, task, path, seeds, output, label, *, initial=None):
    """Measure the requested adapter from fresh observations with paired start seeds."""
    try:
        swap.load(path)
        coverage = _merged_coverage(swap, initial) if initial is not None else None
        with ExitStack() as stack:
            scenes = [stack.enter_context(SyntheticScene(task, seed)) for seed in seeds]
            records = play(runner, task, scenes, frames=FRAMES)
    finally:
        swap.restore()
    if (
        [record["seed"] for record in records] != seeds
        or any(len(record[key]) != FRAMES
               for record in records for key in ("targets_rad", "states_rad", "object_xyz"))
    ):
        raise RuntimeError(f"Invalid {label} rollout records for {task['id']}")
    adapter_hash = digest(path)
    trace = output / "traces" / f"{task['id']}-{label}.json"
    save_json(trace, {
        "task": task,
        "adapter_sha256": adapter_hash,
        "frames": FRAMES,
        "fps": FPS,
        "records": records,
    })
    return {
        "adapter_sha256": adapter_hash,
        "successes": sum(bool(record["metrics"]["success"]) for record in records),
        "trials": len(records),
        "trace": trace.relative_to(output).as_posix(),
        "trace_sha256": digest(trace),
        **({"merged_coverage": coverage} if coverage is not None else {}),
    }


def verify_saved(result, inputs, output, name):
    coverage = result["multilayer"].get("merged_coverage", {})
    changed = set(coverage.get("changed_weights", ()))
    unchanged = set(coverage.get("unchanged_weights", ()))
    if (
        result["id"] != name
        or result["inputs"] != inputs
        or result["adapter"] != f"adapters/{name}.safetensors"
        or ("head_only" in result) != inputs["compare_head_only"]
        or coverage.get("initial_adapter_sha256") != inputs["original_adapter_sha256"]
        or coverage.get("checked_weights") != 305
        or len(changed | unchanged) != 305
        or changed & unchanged
        or coverage.get("changed_blocks") != {stage: count for stage, (_, count) in BLOCKS.items()}
    ):
        raise ValueError(f"Recorded inputs changed: {name}")
    for trial in (result["multilayer"], result.get("head_only")):
        if trial is not None and digest(output / trial["trace"]) != trial["trace_sha256"]:
            raise ValueError(f"Recorded trace changed: {name}")
    if digest(output / result["adapter"]) != result["multilayer"]["adapter_sha256"]:
        raise ValueError(f"Recorded multilayer adapter changed: {name}")


def publish(output, provenance, selected, completed, capabilities):
    summary = {
        **provenance,
        "selected_ids": [task["id"] for _, task in selected],
        "completed": len(completed),
        "accepted": 0,
        "results": [],
    }
    accepted = []
    for _, task in selected:
        name = task["id"]
        if name not in completed:
            continue
        result = completed[name]
        trial = result["multilayer"]
        row = {
            "id": name,
            "group": capabilities[name]["group"],
            "adapter": result["adapter"],
            "adapter_sha256": trial["adapter_sha256"],
            "successes": trial["successes"],
            "trials": trial["trials"],
            "trace": trial["trace"],
            "trace_sha256": trial["trace_sha256"],
            "head_only": result.get("head_only"),
            "result": f"tasks/{name}.json",
        }
        result_path = output / row["result"]
        summary["results"].append({**row, "result_sha256": digest(result_path)})
        if trial["successes"] >= MIN_SUCCESSES:
            accepted.append(dict(
                capabilities[name],
                adapter=row["adapter"],
                adapter_sha256=row["adapter_sha256"],
                successes=row["successes"],
                trials=row["trials"],
            ))
    summary["accepted"] = len(accepted)
    atomic_write(
        output / "accepted.jsonl",
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in accepted),
    )
    save_json(output / "summary.json", summary)
    return summary


def run(source_root, output, limit, device, profile, epochs, batch_size, draws, offset=0):
    if offset < 0 or limit < 1 or offset + limit > 240 or min(epochs, batch_size, draws) < 1:
        raise ValueError("Choose a range within the 240 training tasks and positive training parameters")
    tasks_path = source_root / "tasks.jsonl"
    caps_path = source_root / "capabilities.jsonl"
    fits_path = source_root / "fit" / "manifest.jsonl"
    rows = read_rows(tasks_path)
    indexed(rows)
    ordered = select_tasks(rows)
    capabilities = indexed(read_rows(caps_path))
    fits = indexed(read_rows(fits_path))
    selected = ordered[offset:offset + limit]
    if profile is None:
        profile = source_root / "profile.json"
        if not profile.is_file():
            profile = PROFILE_PATH
    settings = Profile.load(profile)
    if (list(settings.cameras) != ["wrist"] or settings.units != "radians"
            or settings.fps != FPS or settings.chunk_size != 50):
        raise ValueError("Expected a 30 Hz wrist camera profile with 50-step radian chunks")
    provenance = {
        "tasks_sha256": digest(tasks_path),
        "capabilities_sha256": digest(caps_path),
        "fit_manifest_sha256": digest(fits_path),
        "profile_sha256": digest(profile),
        "epochs": epochs,
        "batch_size": batch_size,
        "training_draws": draws,
        "training_noise_seed": NOISE_SEED,
        "device": device,
        "episode_count": PRODUCTION_EPISODES,
        "rollout_frames": FRAMES,
        "fps": FPS,
        "rollout_trials": TRIALS,
        "rollout_draw_seeds": list(DRAW_SEEDS),
        "minimum_successes": MIN_SUCCESSES,
    }
    for folder in ("adapters", "traces", "tasks"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    selected_ids = {task["id"] for _, task in selected}
    if {path.stem for path in (output / "tasks").glob("*.json")} - selected_ids:
        raise ValueError("This output already contains results outside the requested limit")

    completed = {}
    pending = []
    for position, (index, task) in enumerate(selected, start=offset):
        name = task["id"]
        capability = capabilities[name]
        if dict(task, capability_description=capability["capability_description"]) != capability:
            raise ValueError(f"Capability metadata differs from the training task: {name}")
        fit = fits[name]
        seeds = [FRESH_START + index * TRIALS + trial for trial in range(TRIALS)]
        inputs = {
            **provenance,
            "original_adapter_sha256": fit["adapter_sha256"],
            "episode_sha256": fit["episode_sha256"],
            "rollout_seeds": seeds,
            "compare_head_only": position < 6,
        }
        result_path = output / "tasks" / f"{name}.json"
        if result_path.exists():
            training_inputs(source_root, task, fit, provenance["profile_sha256"])
            result = json.loads(result_path.read_text())
            verify_saved(result, inputs, output, name)
            completed[name] = result
        else:
            pending.append((task, fit, inputs, result_path))
    summary = publish(output, provenance, selected, completed, capabilities)
    runner = None
    for task, fit, inputs, result_path in pending:
        name = task["id"]
        initial, episode_paths = training_inputs(source_root, task, fit, provenance["profile_sha256"])
        if runner is None:
            runner = SO101Policy(settings, device=device, num_steps=1)
            swap = FullAdapterSwap(runner.policy)
        adapter = output / "adapters" / f"{name}.safetensors"
        metrics = train(
            runner, task, episode_paths, initial, adapter, epochs=epochs,
            batch_size=batch_size, draws=draws, seed=NOISE_SEED,
        )
        seeds = inputs["rollout_seeds"]
        result = {
            "id": name,
            "adapter": adapter.relative_to(output).as_posix(),
            "inputs": inputs,
            "training": metrics,
            "multilayer": evaluate(
                runner, swap, task, adapter, seeds, output, "multilayer", initial=initial,
            ),
        }
        if inputs["compare_head_only"]:
            result["head_only"] = evaluate(runner, swap, task, initial, seeds, output, "head-only")
        save_json(result_path, result)
        completed[name] = result
        summary = publish(output, provenance, selected, completed, capabilities)
        count = result["multilayer"]["successes"]
        baseline = result.get("head_only")
        comparison = f", head-only {baseline['successes']}/{TRIALS}" if baseline else ""
        print(f"{name}: multilayer {count}/{TRIALS}{comparison}", flush=True)
    print(f"Accepted {summary['accepted']}/{summary['completed']}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(".runs/expanded"))
    parser.add_argument("--output", type=Path, default=Path(".runs/multi"))
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--offset", type=int, default=0, help="Skip this many tasks in the balanced training order")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--draws", type=int, default=1, help="noise draws per training observation")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
