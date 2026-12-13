"""Replay the original training starts using only reconstructions in one wider basis."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .adapters import save_adapter
from .full_adapter import FullAdapterSwap
from .grasp_compare import SEED_BASE, SEED_STRIDE, compare_task, select, totals
from .grasp_decode import GraspDecoder
from .multilayer_evaluate import read_json, record_matches, write_json
from .multilayer_generator import digest, make_space, read_accepted, read_inputs
from .policy import Profile, SO101Policy
from .study import rows
from .synthetic_rollout import DRAW_SEEDS
from .synthetic_scene import FPS, FRAMES

STARTS = 3
PER_FAMILY = 4


def layouts(records):
    return [(r["initial_rad"], r["object_xyz"][0], r["metrics"]["goal_xy_m"]) for r in records]


def paired_settings(reference, previous, admitted, indices, original, descriptions):
    """Pin the prior 24 tasks, 72 initial layouts and original observation cadence."""
    selected = select(admitted, PER_FAMILY)
    settings = []
    plan = dict(split="train", per_family=PER_FAMILY, starts=STARTS, seed_base=SEED_BASE,
                seed_stride=SEED_STRIDE, frames=FRAMES, fps=FPS, noise_seeds=list(DRAW_SEEDS),
                alignment_before_action=33, selected_ids=[admitted[i]["id"] for i in selected])
    if any(previous[key] != value for key, value in plan.items()) or 50 not in previous["actions_per_observation"]:
        raise ValueError("Expected the original 50-action training comparison plan")
    prior = [t for t in previous["trials"] if t["actions_per_observation"] == 50 and t["method"] == "reconstructed"]
    if len(prior) != STARTS * len(selected):
        raise ValueError("Incomplete reconstruction comparison")
    for i in selected:
        index = indices[i]
        task, plain = original[index], descriptions[index]
        if task["split"] != "train" or dict(task, capability_description=plain["capability_description"]) != plain:
            raise ValueError(f"Original training command or setting differs for {plain['id']}")
        start = SEED_BASE + index * SEED_STRIDE
        seeds = list(range(start, start + STARTS))
        name = task["id"]
        trials = [t for t in prior if t["id"] == name]
        path = reference / "traces" / "50" / "reconstructed" / f"{name}.json"
        checksum = digest(path)
        trace = read_json(path)
        if (trace["task"] != task or trace["seeds"] != seeds or trace["actions_per_observation"] != 50
                or [t["seed"] for t in trials] != seeds or not record_matches(trace["records"], seeds)
                or any(t["trace_sha256"] != checksum or t["adapter_sha256"] != trace["adapter_sha256"]
                       or t["success"] != r["metrics"]["success"]
                       for t, r in zip(trials, trace["records"], strict=True))):
            raise ValueError(f"Unpaired or changed reference reconstruction: {name}")
        settings.append((task, seeds, layouts(trace["records"]), trials))
    return plan, selected, settings


@torch.no_grad()
def run(accepted, source, reference, output, *, profile, width=64, device="cpu", scratch=None):
    previous = read_json(reference / "summary.json")
    files = dict(accepted=accepted, tasks=source / "tasks.jsonl", capabilities=source / "capabilities.jsonl",
                 vectors=source / "capabilities.pt", profile=profile)
    hashes = {key: digest(path) for key, path in files.items()}
    if any(previous["hashes"][key] != value for key, value in hashes.items()):
        raise ValueError("Training data or profile changed since the paired comparison")
    hashes["reference_summary"] = digest(reference / "summary.json")
    descriptions, _ = read_inputs(files["capabilities"], files["vectors"])
    admitted, indices, paths, schema = read_accepted(accepted, descriptions)
    if not 1 <= width < len(paths):
        raise ValueError("Choose a positive width below the number of admitted teachers")
    plan, selected, settings = paired_settings(
        reference, previous, admitted, indices, rows(files["tasks"]), descriptions,
    )
    output.mkdir(parents=True, exist_ok=False)
    scratch = scratch or output
    scratch.mkdir(parents=True, exist_ok=True)
    method = f"reconstructed_{width}"
    summary = dict(plan, hashes=hashes, width=width, teachers=len(paths), device=device,
                   actions_per_observation=[50], trials=[])
    with TemporaryDirectory(prefix="basis-", dir=scratch) as tmp:
        work = Path(tmp)
        _, checksums, _, objective = make_space(paths, schema, work, width, return_loss=True, per_layer=True)
        # The per-layer coordinates already correspond to the teacher rows.
        # The shared global scores returned first by make_space are different.
        scores = objective.coordinates[selected]
        if scores.shape[-1] != width or not scores.isfinite().all():
            raise ValueError("The training set cannot supply the requested basis width")
        loss = objective(objective.coordinates).item()
        if not math.isfinite(loss):
            raise ValueError("Nonfinite teacher reconstruction error")
        del objective
        summary.update(space_sha256=checksums, train_reconstruction_loss=loss)
        space = [work / "space" / f"{i:04d}.safetensors" for i in range(len(schema.layers))]
        decoder = GraspDecoder(schema, space)
        runner = SO101Policy(Profile.load(profile), device=device, num_steps=1)
        swap = FullAdapterSwap(runner.policy)
        adapter = work / "wide.safetensors"
        for score, (task, seeds, expected, prior) in zip(scores, settings, strict=True):
            save_adapter(adapter, decoder(score), schema=schema)
            trials = compare_task(runner, swap, task, seeds, {method: adapter}, [50], output)
            replay = read_json(output / trials[0]["trace"])
            if [t["seed"] for t in trials] != seeds or layouts(replay["records"]) != expected:
                raise ValueError(f"Starting layouts differ from the original comparison: {task['id']}")
            for trial, earlier in zip(trials, prior, strict=True):
                trial["reference_success"] = earlier["success"]
            summary["trials"].extend(trials)
            print(json.dumps({"id": task["id"], **totals(trials)}), flush=True)
        del decoder
    records = summary["trials"]
    summary["totals"] = {"50": {method: totals(records)}}
    summary["paired"] = dict(
        reference_successes=sum(t["reference_success"] for t in records),
        gained=sum(t["success"] and not t["reference_success"] for t in records),
        lost=sum(not t["success"] and t["reference_success"] for t in records),
    )
    write_json(output / "summary.json", summary)
    print(json.dumps({"width": width, **totals(records), **summary["paired"]}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "source", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
