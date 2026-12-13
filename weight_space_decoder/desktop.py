"""Offline jobs for the desktop window. Each job runs in its own Python environment."""

import argparse
from contextlib import redirect_stdout
from functools import partial
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np

from .so101 import JOINTS, LIMITS, START, SO101Sim
from .synthetic_scene import FPS, FRAMES

MOVEMENT = "movement-v1"
GENERATED = "generated-movement-v2"
PROFILE = Path("examples/simulation-profile.json")
DESKTOP_ROOT = Path(".runs/desktop")
DESKTOP_FRAMES = 3 * FRAMES

# Heuristic from the local prompt checks. A low score means the selected
# scene may describe a different task, so withhold its pass/fail label.
SCORE_SIMILARITY = 0.92


def generate(directory):
    import torch

    from .desktop_environments import find_scene, movement_scene
    from .generated_movement import save_policy
    from .movement_generator import CHECKPOINT, load_generator
    from .movement_text import embed_prompts

    prompt = (directory / "prompt.txt").read_text().strip()
    text = embed_prompts([prompt])
    adapter = directory / "adapter.safetensors"
    model = load_generator(CHECKPOINT)
    if model.feedback is None:
        raise ValueError("The desktop movement generator requires feedback weights")
    with torch.inference_mode():
        save_policy(model(text)[0], adapter)

    # Only the simulator needs a layout. The policy is complete before retrieval.
    scene = movement_scene(find_scene(text))
    task = scene["task"]
    similarity = scene["similarity"]
    return {
        "id": directory.name,
        "model_kind": GENERATED,
        "skill": scene["skill"],
        "planned_steps": FRAMES,
        "simulation_steps": DESKTOP_FRAMES,
        "bytes": adapter.stat().st_size,
        "description": prompt,
        "checkpoint": str(CHECKPOINT),
        "scene_id": scene["id"],
        "similarity": similarity,
        "scene_description": scene["description"],
        "matched_description": scene["matched_description"],
        "scored": similarity >= SCORE_SIMILARITY and task["scored"],
        "task": task,
        "simulationError": None,
    }


def scene_parts(sim, skill):
    """Describe each visible prop in its own body's coordinates, using MuJoCo sizes."""
    task = (
        sim.task
        if skill == "direct"
        else {
            "object": "cube",
            "table": "checker",
            "destination": "hold" if skill == "hold" else "tray",
        }
    )
    parts = []
    model = sim.model
    for i in range(model.ngeom):
        body = model.body(model.geom_bodyid[i]).name
        if body not in ("block", "slot") or (body == "slot" and skill == "hold"):
            continue
        kind = sim.mj.mjtGeom(model.geom_type[i]).name.removeprefix("mjGEOM_").lower()
        parts.append(
            {
                "body": body,
                "type": kind,
                "size": model.geom_size[i].tolist(),
                "pos": model.geom_pos[i].tolist(),
                "quat": model.geom_quat[i].tolist(),
                "rgba": model.geom_rgba[i].tolist(),
            }
        )
    return {key: task[key] for key in ("table", "object", "destination")} | {
        "parts": parts
    }


def measured_trace(record, skill):
    """Replay the predicted targets, reading body poses after physics and contacts."""
    from .desktop_environments import simulation

    scene = (
        simulation(record["task"], record["seed"])
        if skill == "direct"
        else SO101Sim(fps=record["fps"], initial_rad=record["initial_rad"])
    )
    with scene as sim:
        names = [sim.model.body(i).name for i in range(1, sim.model.nbody)]

        def frame():
            return {
                name: sim.data.xpos[i].tolist() + sim.data.xquat[i].tolist()
                for i, name in enumerate(names, 1)
            }

        frames = [frame()]
        for action in record["targets_rad"]:
            sim.step(action)
            frames.append(frame())
        metrics = sim.metrics()
        if metrics != record["metrics"]:
            raise RuntimeError("The replay did not match the measured simulation.")
        success = None
        if skill == "hold":
            x, y, _ = metrics["cube_xyz_m"]
            success = bool(
                metrics["hold_seconds"] >= 1
                and (x - START[0]) ** 2 + (y - START[1]) ** 2 <= 0.04**2
            )
        elif skill == "place" or record["task"]["scored"]:
            success = metrics["success"]
        return {
            "fps": sim.fps,
            "frames": frames,
            "scene": scene_parts(sim, skill),
            "success": success if record.get("scored", True) else None,
            "liftCm": 100 * metrics["peak_lift_m"],
            "holdSeconds": metrics["hold_seconds"],
            "settledSeconds": metrics.get(
                "settled_seconds", metrics.get("settled_in_slot_s")
            ),
            "clipped": record["clipped_joint_values"],
        }


def _movement_record(generated, adapter):
    """Run the saved weights, including their own wrist correction after lifting."""
    from . import generated_movement
    from .desktop_environments import simulation
    from .grasp_aim import OBSERVE

    if generated["model_kind"] == GENERATED:
        weights = generated_movement.load_policy(adapter)
        if weights.numel() != generated_movement.flat_size(True):
            raise ValueError("Expected a generated movement with wrist correction.")
        plan = partial(generated_movement.plan, weights)
        adjust = partial(generated_movement.adjust, weights)
    else:
        # Only previously saved v0.2.0 runs have a direction-specific controller.
        from .movement import load_movement

        controller = load_movement(adapter)
        if controller.direction != generated["direction"] or controller.late != generated["late"]:
            raise ValueError("Movement weights do not match the selected task.")
        plan = controller.plan
        adjust = controller.adjust if controller.late else None

    seed = 9_000_000 + int(generated["id"]) % 2**32
    task = generated["task"]
    low, high = np.array(LIMITS).T
    with simulation(task, seed) as sim:
        initial = sim.state
        raw = plan(initial, sim.wrist_image())
        path = np.clip(raw, low, high)
        clipped = path != raw
        record = {
            "model_kind": generated["model_kind"], "seed": seed, "task": task, "command": task["command"],
            "joint_names": JOINTS, "fps": FPS, "initial_rad": initial.tolist(),
            "wrist_frames": [0], "planned_steps": FRAMES,
            "targets_rad": [], "states_rad": [], "object_xyz": [],
        }
        for frame in range(DESKTOP_FRAMES):
            if adjust is not None and frame == OBSERVE:
                raw = adjust(path, sim.state, sim.wrist_image())
                path = np.clip(raw, low, high)
                clipped[frame:] |= path[frame:] != raw[frame:]
                record["wrist_frames"].append(frame)
            # Keep the final target while MuJoCo continues checking for slips and settling.
            action = path[min(frame, FRAMES - 1)]
            record["targets_rad"].append(action.tolist())
            record["states_rad"].append(sim.state.tolist())
            record["object_xyz"].append(sim.object_xyz.tolist())
            sim.step(action)
        record["clipped_joint_values"] = int(np.count_nonzero(clipped))
        record["metrics"] = sim.metrics()
    return record


def _legacy_record(generated, adapter):
    """Recheck v3 LoRAs exported by earlier installations."""
    from .policy import Profile, SO101Policy, rollout
    from .sim_skills import COMMAND

    skill = generated["skill"]
    policy = SO101Policy(
        Profile.load(PROFILE),
        adapter,
        seed=17,
        num_steps=1,
        fixed_noise=True,
        draws=8,
    )
    if skill == "direct":
        from .desktop_environments import simulation
        from .synthetic_rollout import play

        task = generated["task"]
        seed = 9_000_000 + int(generated["id"]) % 2**32
        with simulation(task, seed) as sim:
            (record,) = play(policy, task, [sim], frames=DESKTOP_FRAMES)
        record.update(task=task, command=task["command"], joint_names=JOINTS, fps=FPS)
        return record
    return rollout(policy, COMMAND, frames=DESKTOP_FRAMES, replan=50)


def simulate(directory):
    generated = json.loads((directory / "generate.json").read_text())
    adapter = directory / "adapter.safetensors"
    if generated.get("model_kind") in (GENERATED, MOVEMENT):
        record = _movement_record(generated, adapter)
    elif "model_kind" not in generated:
        record = _legacy_record(generated, adapter)
    else:
        raise ValueError("Unsupported saved model format.")
    record["scored"] = generated["scored"]
    (directory / "targets.json").write_text(json.dumps(record, allow_nan=False))
    return measured_trace(record, generated["skill"])


def check_saved(run_id, saved_adapter):
    """Run a downloaded adapter in the same setting as its original desktop run."""
    if not run_id.isascii() or not run_id.isdecimal():
        raise ValueError("Run ID must contain only digits.")
    adapter = Path(saved_adapter)
    if not adapter.is_absolute():
        raise ValueError("Supply an absolute path to the saved adapter.")

    original = DESKTOP_ROOT / run_id
    metadata = (original / "generate.json").read_bytes()
    generated = json.loads(metadata)
    if generated["id"] != run_id:
        raise ValueError("The original generation record has a different run ID.")
    weights = adapter.read_bytes()
    if weights != (original / "adapter.safetensors").read_bytes():
        raise ValueError("The saved adapter does not match the selected run.")

    checks = DESKTOP_ROOT / "checks"
    checks.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{run_id}-", dir=checks)).resolve()
    (directory / "generate.json").write_bytes(metadata)
    (directory / "adapter.safetensors").write_bytes(weights)
    trace = simulate(directory)
    trace_path = directory / "simulate.json"
    trace_path.write_text(json.dumps(trace, allow_nan=False))
    targets_path = directory / "targets.json"
    targets = json.loads(targets_path.read_text())
    success = trace["success"]
    outcome = "unscored" if success is None else "success" if success else "failed"
    return {
        "run_id": run_id,
        "scene_id": generated["scene_id"],
        "outcome": outcome,
        "fps": trace["fps"],
        "steps": len(targets["targets_rad"]),
        "peak_lift_cm": trace["liftCm"],
        "targets_path": str(targets_path),
        "trace_path": str(trace_path),
    }


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="job", required=True)
    for job in ("generate", "simulate"):
        jobs.add_parser(job).add_argument("directory", type=Path)
    check = jobs.add_parser("check-saved", help="simulate a downloaded adapter again")
    check.add_argument("run_id")
    check.add_argument("saved_adapter", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.job == "check-saved":
        # Match the desktop launcher's local policy environment when invoked directly.
        local_mujoco = Path(".runs/policy-eval-mujoco")
        if find_spec("mujoco") is None and local_mujoco.is_dir():
            sys.path.insert(0, str(local_mujoco.resolve()))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        try:
            with redirect_stdout(sys.stderr):
                result = check_saved(args.run_id, args.saved_adapter)
            print(json.dumps(result, allow_nan=False))
        except (OSError, ValueError, RuntimeError) as error:
            check.error(str(error))
    else:
        run = generate if args.job == "generate" else simulate
        result = run(args.directory)
        (args.directory / f"{args.job}.json").write_text(
            json.dumps(result, allow_nan=False)
        )
