"""Compare how much of a 50-action plan to retain on matched training scenes."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

from .adapters import validate_adapter_header
from .full_adapter import FullAdapterSwap
from .grasp_objective import GraspFocusScene
from .multilayer_evaluate import SEED_STRIDE, read_json, record_matches, safe_name, write_json
from .multilayer_study import MIN_SUCCESSES, TRIALS, digest, indexed, read_rows
from .policy import Profile, SO101Policy
from .synthetic_fit import PROFILE_PATH
from .synthetic_rollout import DRAW_SEEDS, play
from .synthetic_scene import FPS, FRAMES

SEED_BASE = 100_000_000


def select(tasks, source, task_ids, profile_hash):
    """Check selected pilot receipts or admitted specialists before loading SmolVLA."""
    rows = read_rows(tasks)
    by_id = indexed(rows)
    if not task_ids or len(set(task_ids)) != len(task_ids) or any(
        not safe_name(name) or by_id.get(name, {}).get("split") != "train" for name in task_ids
    ):
        raise ValueError("Choose distinct training task IDs only")
    accepted = None if source.is_dir() else indexed(read_rows(source))
    task_hash = digest(tasks)
    selected = []
    for index, task in enumerate(rows):
        name = task["id"]
        if name not in task_ids:
            continue
        if accepted is None:
            row = read_json(source / "tasks" / f"{name}.json")
            inputs = row["inputs"]
            if (row["id"] != name or row["adapter"] != f"adapters/{name}.safetensors"
                    or inputs["tasks_sha256"] != task_hash or inputs["profile_sha256"] != profile_hash):
                raise ValueError(f"Pilot task or profile differs for {name}")
            adapter = source / row["adapter"]
            checksum = row["multilayer"]["adapter_sha256"]
        else:
            row = accepted.get(name)
            # Admitted rows have plain descriptions in place of the original scene hints.
            if (not row or any(row.get(k) != v for k, v in task.items() if k != "capability_description")
                    or row["trials"] != TRIALS or not MIN_SUCCESSES <= row["successes"] <= TRIALS):
                raise ValueError(f"Missing or mismatched admitted specialist for {name}")
            adapter = source.parent / row["adapter"]
            checksum = row["adapter_sha256"]
        if digest(adapter) != checksum:
            raise ValueError(f"Adapter checksum mismatch for {name}")
        selected.append((index, task, adapter, checksum))
    return selected


def compare(runner, task, seeds, retention, retain_gripper, *, aligned_refresh=False):
    """Reset the same scenes and policy noise for every blend of the same weights."""
    results = []
    layouts = None
    refresh_options = {"aligned_refresh": True} if aligned_refresh else {}
    with ExitStack() as stack:
        scenes = [stack.enter_context(GraspFocusScene(task, seed)) for seed in seeds]
        for fraction in retention:
            for scene, seed in zip(scenes, seeds, strict=True):
                scene.reset_episode(seed)
            records = play(runner, task, scenes, frames=FRAMES, actions_per_observation=10,
                           plan_retention=fraction, retain_gripper=retain_gripper, **refresh_options)
            if not record_matches(records, seeds):
                raise ValueError(f"Incomplete or unpaired rollout for {task['id']}")
            starts = [(r["initial_rad"], r["object_xyz"][0], r["metrics"]["goal_xy_m"]) for r in records]
            if layouts is not None and layouts != starts:
                raise ValueError(f"Starting layouts changed for {task['id']}")
            layouts = starts
            results.append({
                "plan_retention": fraction,
                "successes": sum(r["metrics"]["success"] for r in records),
                "trials": len(records),
                "records": [{"seed": r["seed"], "metrics": r["metrics"],
                             "clipped_joint_values": r["clipped_joint_values"]} for r in records],
            })
    return results


def run(tasks, source, output, *, task_ids, retention=(0., .75, 1.), retain_gripper=False, aligned_refresh=False,
        starts=TRIALS, profile=PROFILE_PATH, device="cpu"):
    if (not 1 <= starts <= SEED_STRIDE or not retention or len(set(retention)) != len(retention)
            or any(not 0 <= r <= 1 for r in retention)):
        raise ValueError("Use 1–100 starts and distinct plan retention values from 0 to 1")
    destination = output / "summary.json"
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    settings = Profile.load(profile)
    if (list(settings.cameras) != ["wrist"] or settings.units != "radians"
            or settings.fps != FPS or settings.chunk_size != 50):
        raise ValueError("Expected a 30 Hz wrist profile with 50-step radian chunks")
    profile_hash = digest(profile)
    selected = select(tasks, source, task_ids, profile_hash)
    runner = SO101Policy(settings, device=device, num_steps=1)
    swap = FullAdapterSwap(runner.policy)
    if len(swap.schema.layers) != 305:
        raise ValueError("Expected the full 305-weight SmolVLA schema")
    refresh_options = {"aligned_refresh": True} if aligned_refresh else {}
    summary = {
        "split": "train", "tasks_sha256": digest(tasks), "profile_sha256": profile_hash,
        "source": str(source), "device": device, "actions_per_observation": 10,
        "retain_gripper": retain_gripper, "retention": list(retention), "frames": FRAMES,
        "draw_seeds": list(DRAW_SEEDS), "starts": starts, "results": [], **refresh_options,
    }
    totals = {r: 0 for r in retention}
    for index, task, adapter, checksum in selected:
        validate_adapter_header(adapter, swap.schema)
        first = SEED_BASE + index * SEED_STRIDE
        seeds = list(range(first, first + starts))
        try:
            swap.load(adapter)
            results = compare(runner, task, seeds, retention, retain_gripper, **refresh_options)
        finally:
            swap.restore()
        for item in results:
            totals[item["plan_retention"]] += item["successes"]
        summary["results"].append(dict(id=task["id"], adapter_sha256=checksum, seeds=seeds, blends=results))
        print(task["id"], *(f"{r['plan_retention']:g}={r['successes']}/{starts}" for r in results), flush=True)
    trials = starts * len(selected)
    summary["totals"] = [dict(plan_retention=r, successes=count, trials=trials) for r, count in totals.items()]
    write_json(destination, summary)
    print("Total", *(f"{r:g}={n}/{trials}" for r, n in totals.items()), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path, help="Original tasks.jsonl")
    parser.add_argument("source", type=Path, help="grasp_fit output directory or full accepted.jsonl")
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", dest="task_ids", nargs="+", required=True, metavar="ID")
    parser.add_argument("--retention", type=float, nargs="+", default=[0., .75, 1.])
    parser.add_argument("--retain-gripper", action="store_true")
    parser.add_argument("--aligned-refresh", action="store_true",
                        help="Take refreshed commands at the matching time within the 50-action plan")
    parser.add_argument("--starts", type=int, default=TRIALS)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
