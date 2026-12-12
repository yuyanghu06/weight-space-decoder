"""Offline jobs for the desktop window. Each job runs in its own Python environment."""

import argparse
from contextlib import redirect_stdout
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

from .so101 import JOINTS, START, SO101Sim
from .synthetic_scene import FPS, FRAMES

CHECKPOINT = Path(".runs/hackathon/generator.pt")
PROFILE = Path("examples/simulation-profile.json")
DESKTOP_ROOT = Path(".runs/desktop")
DESKTOP_FRAMES = 3 * FRAMES

CANONICAL_SIMILARITY = 0.97
# Heuristic from the local prompt checks. A low score means the selected
# scene may describe a different task, so withhold its pass/fail label.
SCORE_SIMILARITY = 0.92


def generate(directory):
    from .demo import generate_embedded, load
    from .desktop_environments import find_scene
    from .study import embed
    from .text import TextConfig

    prompt = (directory / "prompt.txt").read_text().strip()
    net, saved = load(CHECKPOINT)
    text = embed([{"capability_description": prompt}], TextConfig(**saved["text"]))
    scene = find_scene(text)
    skill, task = scene["skill"], scene["task"]
    similarity = scene["similarity"]
    # A nearby scene supplies the setting for the test. Only close matches
    # to the original two demos use a trained description for generation.
    use_demo = skill in ("hold", "place") and similarity >= CANONICAL_SIMILARITY
    if use_demo:
        index = saved["ids"].index(f"sim-{skill}")
        text = saved["embeddings"][index : index + 1]
    adapter = directory / "adapter.safetensors"
    generate_embedded(net, saved, text, adapter, direct=True)
    return {
        "id": directory.name,
        "skill": skill,
        "bytes": adapter.stat().st_size,
        "description": prompt,
        "checkpoint": str(CHECKPOINT),
        "scene_id": scene["id"],
        "similarity": similarity,
        "scene_description": scene["description"],
        "matched_description": scene["matched_description"],
        "used_demo_embedding": use_demo,
        "scored": similarity >= SCORE_SIMILARITY and (task is None or task["scored"]),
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


def simulate(directory):
    from .policy import Profile, SO101Policy, rollout
    from .sim_skills import COMMAND

    generated = json.loads((directory / "generate.json").read_text())
    skill = generated["skill"]
    policy = SO101Policy(
        Profile.load(PROFILE),
        directory / "adapter.safetensors",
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
    else:
        record = rollout(policy, COMMAND, frames=DESKTOP_FRAMES, replan=50)
    record["scored"] = generated["scored"]
    (directory / "targets.json").write_text(json.dumps(record, allow_nan=False))
    return measured_trace(record, skill)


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
