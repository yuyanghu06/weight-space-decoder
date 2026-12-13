"""Compare specialists, their compressed reconstructions and prompt predictions on new training starts."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from .adapters import save_adapter
from .full_adapter import FullAdapterSwap
from .multilayer_evaluate import read_json, record_matches, safe_name, write_json
from .multilayer_generator import (
    HEAD, aligned_head, blocks, center, decode, digest, network_from_checkpoint,
    read_accepted, read_inputs, shared_basis,
)
from .policy import Profile, SO101Policy
from .study import rows
from .synthetic_rollout import DRAW_SEEDS, play
from .synthetic_scene import FPS, FRAMES, GRASP_POINT, SyntheticScene

SEED_BASE = 70_000_000
SEED_STRIDE = 100
METHODS = ("specialist", "reconstructed", "generated")


def select(admitted, per_family):
    """Choose the same settings regardless of admission order or previous success rate."""
    families = defaultdict(list)
    for i, row in enumerate(admitted):
        if row["split"] != "train" or not safe_name(row["id"]):
            raise ValueError("Comparison requires training settings with safe IDs")
        families[row["group"]].append(i)
    if per_family < 1 or len(families) != 6 or any(len(group) < per_family for group in families.values()):
        raise ValueError("Need enough admitted settings in each of six training families")
    groups = [
        sorted(families[name], key=lambda i: sha256(admitted[i]["id"].encode()).digest())[:per_family]
        for name in sorted(families)
    ]
    return [i for batch in zip(*groups, strict=True) for i in batch]


def fixed_coordinates(handles, layer, data):
    """Project a teacher's B into the saved directions under the norm of (B - mean) A."""
    a = shared_basis(handles, layer)
    if not torch.equal(a, data["a"]):
        raise ValueError(f"Teacher and saved basis use different A matrices for {layer.name}")
    metric = a.double() @ a.double().T
    basis = data["basis"]
    width = len(basis)
    gram = torch.zeros(width, width, dtype=torch.float64)
    rhs = torch.zeros(len(handles), width, dtype=torch.float64)
    for section, values in blocks(handles, layer, None):
        directions = basis[:, section].double()
        weighted = (directions.reshape(-1, layer.rank) @ metric).reshape_as(directions)
        gram.addmm_(directions, weighted.T)
        rhs.addmm_(values.double() - data["mean"][section], weighted.T)
    # Some saved layers have fewer independent directions than the requested width.
    return (rhs @ torch.linalg.pinv(gram, hermitian=True)).float()


def head_coordinates(handles, layer, data):
    """Recover the original action-head coordinates. Both A and B vary in this layer."""
    factors, targets = aligned_head(handles, layer)
    _, centered = center(targets.flatten(1))
    gram = centered @ centered.T
    values, vectors = torch.linalg.eigh(gram / gram.trace())
    basis = data["basis"].double()
    width = len(basis)
    valid = values[-width:] > values[-1] * 1e-10
    axes = (vectors[:, -width:] * valid).flip(1)
    _, centered_factors = center(factors)
    scale = math.sqrt(len(handles))
    rebuilt = axes.T @ centered_factors / scale
    # Eigensolvers can choose different signs or rotate degenerate axes. Match
    # the rebuilt factor directions to those actually used by the saved decoder.
    u, _, vh = torch.linalg.svd(rebuilt @ basis.T)
    rotate = u @ vh
    error = ((rotate.T @ rebuilt - basis).norm() / basis.norm()).item()
    if not math.isfinite(error) or error > 0.01:
        raise ValueError(f"Could not reproduce the saved action-head basis (relative error {error})")
    return (axes @ rotate * scale).float(), error


@torch.no_grad()
def reconstruct(paths, schema, space, selected, width):
    """Read all small action heads, then stream only the selected teachers' other layers."""
    scores = torch.zeros(len(selected), len(space), width)
    head = next(i for i, layer in enumerate(schema.layers) if layer.name == HEAD)
    data = load_file(space[head])
    residual = 0.0
    if "basis" in data:
        with ExitStack() as stack:
            handles = [stack.enter_context(safe_open(path, framework="pt")) for path in paths]
            coords, residual = head_coordinates(handles, schema.layers[head], data)
            scores[:, head] = coords[selected]
    with ExitStack() as stack:
        handles = [stack.enter_context(safe_open(paths[i], framework="pt")) for i in selected]
        for i, (layer, path) in enumerate(zip(schema.layers, space, strict=True)):
            if i != head:
                data = load_file(path)
                if "basis" in data:
                    scores[:, i] = fixed_coordinates(handles, layer, data)
    if not scores.isfinite().all():
        raise ValueError("Nonfinite reconstructed teacher coordinates")
    return scores, residual


@torch.no_grad()
def prepare(accepted, source, checkpoint, device, per_family):
    caps, vectors, tasks = (source / name for name in ("capabilities.jsonl", "capabilities.pt", "tasks.jsonl"))
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    files = {"accepted": accepted, "tasks": tasks, "capabilities": caps, "vectors": vectors}
    hashes = {key: digest(path) for key, path in files.items()}
    if any(saved["hashes"].get(key) != value for key, value in hashes.items()):
        raise ValueError("Training inputs do not match the checkpoint")
    descriptions, text = read_inputs(caps, vectors)
    admitted, indices, paths, schema = read_accepted(accepted, descriptions)
    if (saved["schema"] != schema.to_dict() or saved["train_ids"] != [row["id"] for row in admitted]
            or saved["teacher_sha256"] != {row["id"]: row["adapter_sha256"] for row in admitted}):
        raise ValueError("Checkpoint teachers or layer schema differ from the admitted training set")
    original = rows(tasks)
    selected = select(admitted, per_family)
    settings = []
    for i in selected:
        index = indices[i]
        task, plain = original[index], descriptions[index]
        if dict(task, capability_description=plain["capability_description"]) != plain:
            raise ValueError(f"Original command or task differs for {plain['id']}")
        settings.append((index, task, paths[i]))
    space = [checkpoint.parent / "space" / f"{i:04d}.safetensors" for i in range(len(schema.layers))]
    for path, expected in zip(space, saved["space_sha256"], strict=True):
        if digest(path) != expected:
            raise ValueError(f"Saved generator basis changed: {path}")
    reconstructed, error = reconstruct(paths, schema, space, selected, saved["output_width"])
    model = network_from_checkpoint(saved, device).eval()
    inputs = text[[indices[i] for i in selected]].to(device) * math.sqrt(saved["text_width"])
    generated = model.decode_plan(model(inputs)).cpu()
    if generated.shape != reconstructed.shape or not generated.isfinite().all():
        raise ValueError("Unexpected generated coordinates")
    hashes["checkpoint"] = digest(checkpoint)
    print(json.dumps({"admitted": len(paths), "selected": len(selected), "head_basis_error": error}), flush=True)
    return settings, schema, space, reconstructed, generated, hashes, error


def measure(scene, record):
    """Use the observed state immediately before the 33rd action, matching the original diagnostic."""
    data = scene.ik_data
    data.qpos[:6] = record["states_rad"][32]
    scene.mj.mj_kinematics(scene.model, data)
    jaw = data.body("gripper")
    delta = (jaw.xpos + jaw.xmat.reshape(3, 3) @ GRASP_POINT - record["object_xyz"][32]) * 1000
    metrics = record["metrics"]
    return {
        "seed": record["seed"],
        "horizontal_error_mm": float(np.linalg.norm(delta[:2])),
        "vertical_error_mm": float(delta[2]),
        "peak_lift_mm": metrics["peak_lift_m"] * 1000,
        "both_jaws_contact": metrics["both_jaws_contact"],
        "grasped_lift_3cm": metrics["grasped_lift_3cm"],
        "success": metrics["success"],
    }


def compare_task(runner, swap, task, seeds, adapters, intervals, output):
    """Reuse the same layouts and noise streams across all methods and camera intervals."""
    trials = []
    start_layouts = None
    with ExitStack() as stack:
        scenes = [stack.enter_context(SyntheticScene(task, seed)) for seed in seeds]
        for method, adapter in adapters.items():
            checksum = digest(adapter)
            try:
                swap.load(adapter)
                for interval in intervals:
                    trace = output / "traces" / str(interval) / method / f"{task['id']}.json"
                    identity = dict(task=task, seeds=seeds, adapter_sha256=checksum, actions_per_observation=interval)
                    if trace.exists():
                        saved = read_json(trace)
                        if any(saved[key] != value for key, value in identity.items()):
                            raise ValueError(f"Changed inputs for {trace}")
                        records = saved["records"]
                    else:
                        for scene, seed in zip(scenes, seeds, strict=True):
                            scene.reset_episode(seed)
                        records = play(runner, task, scenes, frames=FRAMES, actions_per_observation=interval)
                    if not record_matches(records, seeds):
                        raise ValueError(f"Incomplete or unpaired rollout for {trace}")
                    layouts = [(r["initial_rad"], r["object_xyz"][0], r["metrics"]["goal_xy_m"]) for r in records]
                    if start_layouts is not None and layouts != start_layouts:
                        raise ValueError(f"Starting layouts changed for {trace}")
                    start_layouts = layouts
                    if not trace.exists():
                        write_json(trace, dict(identity, records=records))
                    trace_hash = digest(trace)
                    for scene, record in zip(scenes, records, strict=True):
                        trials.append(dict(
                            id=task["id"], group=task["group"], method=method, actions_per_observation=interval,
                            adapter_sha256=checksum, trace=trace.relative_to(output).as_posix(),
                            trace_sha256=trace_hash, **measure(scene, record),
                        ))
            finally:
                swap.restore()
    return trials


def totals(records):
    return {
        "trials": len(records),
        "successes": sum(r["success"] for r in records),
        "contacts": sum(r["both_jaws_contact"] for r in records),
        "lifts": sum(r["grasped_lift_3cm"] for r in records),
        "median_horizontal_error_mm": median(r["horizontal_error_mm"] for r in records),
        "median_vertical_error_mm": median(r["vertical_error_mm"] for r in records),
        "median_peak_lift_mm": median(r["peak_lift_mm"] for r in records),
        "max_peak_lift_mm": max(r["peak_lift_mm"] for r in records),
    }


def run(accepted, source, checkpoint, output, *, profile, device="cpu", per_family=4,
        starts=3, actions_per_observation=(50, 10)):
    intervals = list(actions_per_observation)
    if (not 1 <= starts <= SEED_STRIDE or not intervals or not set(intervals) <= {10, 50}
            or len(set(intervals)) != len(intervals)):
        raise ValueError("Choose 1–100 starts and distinct observation intervals of 10 or 50")
    settings, schema, space, reconstructed, generated, hashes, error = prepare(
        accepted, source, checkpoint, device, per_family,
    )
    properties = Profile.load(profile)
    if (list(properties.cameras) != ["wrist"] or properties.units != "radians"
            or properties.fps != FPS or properties.chunk_size != 50):
        raise ValueError("Expected the 30 Hz wrist camera profile with 50-step radian chunks")
    hashes["profile"] = digest(profile)
    metadata = {
        "split": "train", "hashes": hashes, "device": device,
        "selected_ids": [task["id"] for _, task, _ in settings], "per_family": per_family,
        "starts": starts, "seed_base": SEED_BASE, "seed_stride": SEED_STRIDE,
        "frames": FRAMES, "fps": FPS, "actions_per_observation": intervals,
        "alignment_before_action": 33, "noise_seeds": list(DRAW_SEEDS),
    }
    manifest = output / "inputs.json"
    if manifest.exists() and read_json(manifest) != metadata:
        raise ValueError("Comparison inputs changed since previous run")
    write_json(manifest, metadata)
    runner = SO101Policy(properties, device=device, num_steps=1)
    swap = FullAdapterSwap(runner.policy)
    trials = []
    with TemporaryDirectory(dir=output) as tmp:
        for i, (index, task, specialist) in enumerate(settings):
            start = SEED_BASE + index * SEED_STRIDE
            seeds = list(range(start, start + starts))
            adapters = {"specialist": specialist}
            for label, scores in (("reconstructed", reconstructed[i]), ("generated", generated[i])):
                adapters[label] = Path(tmp) / f"{label}.safetensors"
                save_adapter(adapters[label], decode(scores, schema, space), schema=schema)
            result = compare_task(runner, swap, task, seeds, adapters, intervals, output)
            print(json.dumps({"id": task["id"], "trials": len(result)}), flush=True)
            trials.extend(result)
    summary = {
        **metadata, "head_basis_error": error, "trials": trials,
        "totals": {
            str(interval): {
                method: totals([r for r in trials if r["actions_per_observation"] == interval and r["method"] == method])
                for method in METHODS
            } for interval in intervals
        },
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary["totals"]), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "source", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--per-family", type=int, default=4)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--actions-per-observation", type=int, nargs="+", choices=(10, 50), default=[50, 10])
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
