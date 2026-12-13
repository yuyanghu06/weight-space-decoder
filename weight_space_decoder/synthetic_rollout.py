"""Measure closed-loop task completion for generated and reference SO-101 adapters."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .adapters import load_adapter, merge_adapter, validate_adapter_header
from .policy import HIGH, LOW, Profile, SO101Policy
from .smolvla import smolvla_schema
from .so101 import JOINTS
from .synthetic_baseline import ACTION_ROWS, ACTIONS_PER_VIEW
from .synthetic_fit import PROFILE_PATH, digest, observe
from .synthetic_scene import FPS, FRAMES, SyntheticScene

DRAW_SEEDS = tuple(17 + 1000 * i for i in range(8))


def _check_observation_interval(actions_per_observation):
    if type(actions_per_observation) is not int or not 1 <= actions_per_observation <= ACTIONS_PER_VIEW:
        raise ValueError(f"Actions per observation must be an integer from 1 to {ACTIONS_PER_VIEW}")


def _noise(streams):
    return torch.stack([torch.randn(ACTIONS_PER_VIEW, 32, generator=stream) for stream in streams])


class AdapterSwap:
    """Keep one frozen base in memory and always merge onto its original weights."""

    def __init__(self, policy, schema):
        self.policy = policy
        self.schema = schema
        self.originals = []
        for layer in schema.layers:
            weight = policy.get_submodule(layer.name).weight
            self.originals.append((weight, weight.detach().clone()))

    @torch.no_grad()
    def load(self, path):
        factors = load_adapter(path, self.schema)
        for weight, original in self.originals:
            weight.copy_(original)
        merge_adapter(self.policy, self.schema, factors)


def play(
    runner, task, scenes, *, frames=FRAMES, actions_per_observation=ACTIONS_PER_VIEW,
    plan_retention=0.0, retain_gripper=False, aligned_refresh=False, adjust_prediction=None,
):
    """Blend refreshed prefixes with the same times in the original 50-action plan.

    Plan retention is the original plan's fraction. Retaining the gripper
    keeps its original trajectory regardless of the blend on the arm joints.
    Aligned refresh uses the same time slice in both predictions.
    An optional camera experiment can adjust predicted actions using only
    the current observation, the frame index and the policy predictions.
    """
    _check_observation_interval(actions_per_observation)
    if not 0 <= plan_retention <= 1:
        raise ValueError("Plan retention must be between 0 and 1")
    retain_plan = bool(plan_retention or retain_gripper)
    if retain_plan and actions_per_observation != 10:
        raise ValueError("Plan retention requires a 10-action observation interval")
    if aligned_refresh and actions_per_observation != 10:
        raise ValueError("Aligned refresh requires a 10-action observation interval")
    if plan_retention == 1:
        # Fresh predictions cannot affect any control at full retention.
        actions_per_observation = ACTIONS_PER_VIEW
        retain_plan = False
    streams = [torch.Generator().manual_seed(seed) for seed in DRAW_SEEDS]
    # Keep the original draws at the original observation frames. Extra
    # observations get their own streams so they cannot shift these draws.
    original_noise = {frame: _noise(streams) for frame in range(0, frames, ACTIONS_PER_VIEW)}
    records = [
        {
            "seed": sim.seed,
            "initial_rad": sim.state.tolist(),
            "targets_rad": [],
            "states_rad": [],
            "object_xyz": [],
            "clipped_joint_values": 0,
        }
        for sim in scenes
    ]
    anchor = None
    for start in range(0, frames, actions_per_observation):
        wrist = torch.from_numpy(np.stack([sim.wrist_image() for sim in scenes]))
        state = torch.tensor(
            np.stack([sim.state for sim in scenes]), dtype=torch.float32
        )
        noise = original_noise.get(start)
        if noise is None:
            noise = _noise([
                torch.Generator().manual_seed(1_000_000 + start * 10_000 + seed)
                for seed in DRAW_SEEDS
            ])
        _, predictions = observe(
            runner, task["command"], state, wrist, noise.expand(len(scenes), -1, -1, -1)
        )
        if adjust_prediction is not None:
            predictions = adjust_prediction(start, state, wrist, predictions)
        chunks = predictions.mean(1).double().numpy()
        if chunks.shape != (len(scenes), ACTIONS_PER_VIEW, ACTION_ROWS) or not np.isfinite(chunks).all():
            raise ValueError("Expected finite chunks of 50 six-joint actions")
        length = min(actions_per_observation, frames - start)
        offset = start % ACTIONS_PER_VIEW
        fresh_start = offset if aligned_refresh else 0
        selected = chunks[:, fresh_start:fresh_start + length]
        if retain_plan:
            if offset == 0:
                anchor = chunks
            else:
                retained = anchor[:, offset:offset + length]
                if plan_retention:
                    selected = plan_retention * retained + (1 - plan_retention) * selected
                if retain_gripper:
                    selected[:, :, -1] = retained[:, :, -1]
        for sim, record, raw in zip(scenes, records, selected, strict=True):
            actions = np.clip(raw, LOW, HIGH)
            record["clipped_joint_values"] += int(np.count_nonzero(actions != raw))
            record["targets_rad"].extend(actions.tolist())
            for action in actions:
                record["states_rad"].append(sim.state.tolist())
                record["object_xyz"].append(sim.object_xyz.tolist())
                sim.step(action)
    for sim, record in zip(scenes, records, strict=True):
        record["metrics"] = sim.metrics()
    return records


def evaluate(
    tasks, adapter_root, output, starts, split, device, profile, *,
    actions_per_observation=ACTIONS_PER_VIEW,
):
    _check_observation_interval(actions_per_observation)
    rows = [json.loads(line) for line in tasks.read_text().splitlines() if line.strip()]
    selected = [(i, t) for i, t in enumerate(rows) if t["split"] == split]
    methods = sorted(folder for folder in adapter_root.iterdir() if folder.is_dir())
    if not selected or not methods or starts < 1:
        raise ValueError("Need at least one task, method, and starting pose")
    if len({task["id"] for _, task in selected}) != len(selected):
        raise ValueError("Each evaluation task needs a unique ID")
    schema = smolvla_schema(16, full=True)
    for _, task in selected:
        for folder in methods:
            validate_adapter_header(folder / f"{task['id']}.safetensors", schema)
    settings = Profile.load(profile)
    if (
        settings.units != "radians"
        or settings.fps != FPS
        or settings.chunk_size != 50
        or list(settings.cameras) != ["wrist"]
    ):
        raise ValueError(
            "Expected the 30 Hz wrist camera profile with 50-step radian chunks"
        )
    output.mkdir(parents=True, exist_ok=False)
    runner = SO101Policy(settings, device=device, num_steps=1)
    swap = AdapterSwap(runner.policy, schema)
    summary = {
        "split": split,
        "starts": starts,
        "device": device,
        "profile_sha256": digest(profile),
        "tasks_sha256": digest(tasks),
        "frames": FRAMES,
        "fps": FPS,
        "joint_names": JOINTS,
        "wrist_frames": tuple(range(0, FRAMES, actions_per_observation)),
        "draw_seeds": DRAW_SEEDS,
        "path_mse_rad2_definition": (
            "Squared difference between the 150 six-joint targets sent to the "
            "simulator and the scripted path for the same start, averaged over "
            "frames and joints. Each policy acts on its own wrist images."
        ),
        "methods": {
            folder.name: {"successes": 0, "trials": 0, "clipped_joint_values": 0}
            for folder in methods
        },
        "trials": [],
    }
    if actions_per_observation != ACTIONS_PER_VIEW:
        summary["actions_per_observation"] = actions_per_observation
    for index, task in selected:
        name = task["id"]
        seeds = [9_000_000 + index * starts + i for i in range(starts)]
        # Each method sees exactly these initial layouts. Every later observation
        # comes from its own previous commands, including unsuccessful grasps.
        with ExitStack() as stack:
            scenes = [stack.enter_context(SyntheticScene(task, seed)) for seed in seeds]
            # The script supplies reference labels only. Reset every scene before
            # prediction and never pass the reference to the policy.
            references = [np.stack(list(sim.expert_targets())) for sim in scenes]
            for folder in methods:
                adapter = folder / f"{name}.safetensors"
                swap.load(adapter)
                for sim, seed in zip(scenes, seeds, strict=True):
                    sim.reset_episode(seed)
                if actions_per_observation == ACTIONS_PER_VIEW:
                    records = play(runner, task, scenes)
                else:
                    records = play(runner, task, scenes, actions_per_observation=actions_per_observation)
                trace = output / folder.name / f"{name}.json"
                trace.parent.mkdir(exist_ok=True)
                evidence = {
                    "task": task,
                    "adapter_sha256": digest(adapter),
                    "records": records,
                }
                if actions_per_observation != ACTIONS_PER_VIEW:
                    evidence["actions_per_observation"] = actions_per_observation
                trace.write_text(json.dumps(evidence, allow_nan=False) + "\n")
                totals = summary["methods"][folder.name]
                for record, reference in zip(records, references, strict=True):
                    clip = record["clipped_joint_values"]
                    metrics = record["metrics"]
                    path_mse = np.square(record["targets_rad"] - reference).mean()
                    totals["successes"] += int(metrics["success"])
                    totals["trials"] += 1
                    totals["clipped_joint_values"] += clip
                    summary["trials"].append(
                        {
                            "method": folder.name,
                            "id": name,
                            "group": task["group"],
                            "seed": record["seed"],
                            "path_mse_rad2": float(path_mse),
                            "clipped_joint_values": clip,
                            "trace": str(trace.relative_to(output)),
                            "success": metrics["success"],
                            "metrics": metrics,
                        }
                    )
                count = sum(r["metrics"]["success"] for r in records)
                print(f"{folder.name} {name} {count}/{starts}", flush=True)
    for method, totals in summary["methods"].items():
        totals["path_mse_rad2"] = (
            sum(t["path_mse_rad2"] for t in summary["trials"] if t["method"] == method)
            / totals["trials"]
        )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary["methods"]), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tasks", "adapter_root", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument(
        "--actions-per-observation", type=int, default=ACTIONS_PER_VIEW,
        help="Number of actions to execute before rereading the wrist camera and joint state",
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    torch.set_num_threads(4)
    evaluate(**vars(parser.parse_args()))
