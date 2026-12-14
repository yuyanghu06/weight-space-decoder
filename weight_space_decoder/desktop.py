"""Offline jobs for the desktop window. Each job runs in its own Python environment."""

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from .general_policy import KIND as GENERAL
from .so101 import JOINTS, LIMITS, START, SO101Sim
from .sorting_policy import KIND as SORTING
from .synthetic_scene import FPS, FRAMES

MOVEMENT = "movement-v1"
GENERATED = "generated-movement-v2"
RESEARCH = "generated-movement-103m"
VLA = "generated-vla-v1"
PROFILE = Path("examples/simulation-profile.json")
DESKTOP_ROOT = Path(".runs/desktop")
DESKTOP_FRAMES = 3 * FRAMES

# Heuristic from the local prompt checks. A low score means the selected
# scene may describe a different task, so withhold its pass/fail label.
SCORE_SIMILARITY = 0.92


def _generate_beta(prompt, adapter):
    from . import general_generator, general_policy, sorting_generator, sorting_policy
    from .desktop_research_scenes import select_scene
    from .expanded_generator import load_generator
    from .hybrid_text import embed_prompts
    from .paraphrase_generator import BASE

    writer = general_generator.load()
    kind, weights = general_generator.generate(load_generator(BASE), embed_prompts([prompt]), writer)
    overhead = kind == SORTING
    (sorting_policy if overhead else general_policy).save(adapter, weights)
    metadata = {
        "model_kind": kind, "checkpoint": str(BASE), "planned_steps": None,
        "writer_checkpoint": str(sorting_generator.BEST if overhead else general_generator.BEST),
    }
    return metadata, select_scene(prompt, overhead=overhead)


def _generate_103m(prompt, adapter):
    from . import sorting_generator, sorting_policy
    from .desktop_research_scenes import select_scene
    from .hybrid_text import embed_prompts
    from .paraphrase_generator import BASE, ROOT, load_generator
    from .skill_train import save_movements

    language = ROOT / "words.pt"
    model = load_generator(language)
    if sorting_generator.BEST.is_file():
        writer = sorting_generator.load()
        text = embed_prompts([prompt])
        if sorting_generator.continuation(text, writer).item() > 0:
            weights = sorting_generator.generate(model.movement, text, writer)
            sorting_policy.save(adapter, weights)
            metadata = {
                "model_kind": SORTING,
                "checkpoint": str(BASE),
                "writer_checkpoint": str(sorting_generator.BEST),
                "planned_steps": None,
            }
            return metadata, select_scene(prompt, overhead=True)

    ((weights, rewritten),) = model.generate_texts([prompt], include_descriptions=True)
    save_movements(adapter, weights)
    metadata = {
        "model_kind": RESEARCH,
        "checkpoint": str(BASE),
        "language_checkpoint": str(language),
        "rewritten_description": rewritten,
        "planned_steps": FRAMES * len(weights),
    }
    # Match the user's original request only after the generator has written the file.
    scene = select_scene(prompt)
    if scene["task"].get("behavior") == "sort_boxes":
        scene = select_scene(prompt, overhead=False)
    return metadata, scene


def _generate_release(prompt, adapter):
    import torch

    from .desktop_environments import find_scene, movement_scene
    from .generated_movement import save_policy
    from .movement_generator import CHECKPOINT, load_generator
    from .movement_text import embed_prompts

    text = embed_prompts([prompt])
    model = load_generator(CHECKPOINT)
    if model.feedback is None:
        raise ValueError("The desktop movement generator requires feedback weights")
    with torch.inference_mode():
        save_policy(model(text)[0], adapter)

    # Only the simulator needs a layout. The policy is complete before retrieval.
    metadata = {"model_kind": GENERATED, "checkpoint": str(CHECKPOINT), "planned_steps": FRAMES}
    return metadata, movement_scene(find_scene(text))


def _generate_vla(prompt, adapter):
    from . import vla_generator, vla_policy
    from .desktop_research_scenes import select_scene

    checkpoint = Path(".runs/vla/climb/best.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No trained development VLA generator at {checkpoint}")
    writer = vla_generator.load(checkpoint)
    weights, = vla_generator.generate(writer, [prompt])
    vla_policy.save(weights, adapter)
    # The desktop's scene search sees the prompt only after the file is complete.
    metadata = dict(model_kind=VLA, checkpoint=str(checkpoint),
                    system=os.environ.get("WSD_VLA_SYSTEM", vla_policy.DEFAULT_SYSTEM),
                    instruction=os.environ.get("WSD_VLA_INSTRUCTION", prompt))
    return metadata, select_scene(prompt)


def generate(directory):
    prompt = (directory / "prompt.txt").read_text().strip()
    adapter = directory / "adapter.safetensors"
    writers = {"beta": _generate_beta, "103m": _generate_103m, "vla": _generate_vla}
    writer = writers.get(os.environ.get("WSD_GENERATOR"), _generate_release)
    metadata, scene = writer(prompt, adapter)
    task = scene["task"]
    if task.get("behavior") == "sort_boxes":
        from .sorting_layouts import layout

        task = {**task, **layout("demo", int(directory.name), demo=scene.get("demo"))}
        scene = dict(scene, id=task["id"])
    similarity = scene["similarity"]
    steps = None if metadata["model_kind"] == SORTING else DESKTOP_FRAMES
    if metadata["model_kind"] == VLA:
        if task.get("behavior") == "sort_boxes":
            steps = len(task["items"]) * FRAMES + FPS
        metadata["planned_steps"] = (len(task.get("colors", ())) or len(task.get("items", ())) or 1) * FRAMES
    return {
        "id": directory.name,
        **metadata,
        "skill": scene["skill"],
        "simulation_steps": steps,
        "bytes": adapter.stat().st_size,
        "description": prompt,
        "scene_id": scene["id"],
        "similarity": similarity,
        "scene_description": scene["description"],
        "matched_description": scene["matched_description"],
        "scored": similarity >= SCORE_SIMILARITY and task["scored"],
        "task": task,
        "simulationError": None,
    }


_SKILL_LABELS = {
    "ball": ("ball", "square"),
    "sort_three": ("three cubes", "matching pads"),
    "sort_boxes": ("color sorting", "boxes"),
    "stack": ("block", "support"),
    "sort": ("two cubes", "matching pads"),
    "push": ("tile", "square"),
    "pull": ("puck", "mark"),
    "rotate": ("dial", "gold mark"),
    "drawer": ("drawer", "open"),
    "tool": ("plunger", "button"),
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
    if "behavior" in task:
        item, destination = _SKILL_LABELS[task["behavior"]]
        labels = {
            "table": task.get("table", "plain"),
            "object": task.get("object", item),
            "destination": destination,
        }
    else:
        labels = {key: task[key] for key in ("table", "object", "destination")}
    for i in range(model.ngeom):
        body_id = model.geom_bodyid[i]
        body = model.body(body_id).name
        if "behavior" in task:
            # The viewer supplies the arm and tabletop. Keep the fixed pull mark
            # as well as every moving part, including nested joints like the dial.
            if model.body_rootid[body_id] == model.body("base").id or model.geom(i).name == "table":
                continue
        elif body not in ("block", "slot") or (body == "slot" and skill == "hold"):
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
    return dict(labels, parts=parts)


def _vla_scene(task, seed):
    from . import general_layouts, vla_boxes

    if task.get("behavior") == "sort_boxes":
        return vla_boxes.simulation(task, seed)
    return general_layouts.scene(task, seed)


def _vla_record(generated, adapter):
    from . import vla_policy, vla_runtime
    from .general_layouts import _ORIGINAL

    task = generated["task"]
    seed = task["seed"] if task.get("behavior") == "sort_boxes" else 9_000_000 + int(generated["id"]) % 2**32
    if not task.get("behavior"):
        group = next(g for g, label in _ORIGINAL.items() if label == task["group"])
        task = dict(task, family=group)
    with _vla_scene(task, seed) as sim:
        record = dict(model_kind=VLA, seed=seed, task=task, command=task["command"],
                      joint_names=JOINTS, fps=sim.fps, initial_rad=sim.state.tolist())
        vla_runtime.rollout(sim, vla_policy.load(adapter), generated["instruction"],
                            generated["system"], record)
    return record


def measured_trace(record, skill):
    """Replay the predicted targets, reading body poses after physics and contacts."""
    from .desktop_environments import simulation

    make_scene = _vla_scene if record.get("model_kind") == VLA else simulation
    scene = (
        make_scene(record["task"], record["seed"])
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
        if record.get("model_kind") == GENERAL:
            from .general_policy import measure

            metrics = measure(sim, ordered=record["ordered"])
        elif record.get("model_kind") == VLA:
            from .vla_runtime import _result

            task = record["task"]
            order = record["metrics"].get("requested_order", ())
            metrics = _result(task.get("behavior", task.get("family")), sim.metrics(), order)["metrics"]
        else:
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
        objects = metrics.get("objects", [metrics])
        return {
            "fps": sim.fps,
            "frames": frames,
            "scene": scene_parts(sim, skill),
            "success": success if record.get("scored", True) else None,
            "liftCm": 100 * max(obj.get("peak_lift_m", 0.) for obj in objects),
            "holdSeconds": metrics.get("hold_seconds", 0.),
            "settledSeconds": min(obj.get("settled_seconds", obj.get("settled_in_slot_s", 0.))
                                  for obj in objects),
            "clipped": record["clipped_joint_values"],
        }


def _controllers(generated, adapter):
    """Use the format recorded at download time, independently of the active generator."""
    from . import generated_movement

    if generated["model_kind"] == MOVEMENT:
        # Only previously saved v0.2.0 runs have a direction-specific controller.
        from .movement import load_movement

        controller = load_movement(adapter)
        if controller.direction != generated["direction"] or controller.late != generated["late"]:
            raise ValueError("Movement weights do not match the selected task.")
        return [(controller.plan, controller.adjust if controller.late else None)]

    if generated["model_kind"] == RESEARCH:
        from .skill_train import load_movements

        rows = load_movements(adapter)
        if generated["planned_steps"] != len(rows) * FRAMES:
            raise ValueError("Saved movement count differs from the original run.")
    else:
        rows = generated_movement.load_policy(adapter)[None]
    if rows.shape[1] != generated_movement.flat_size(True):
        raise ValueError("Expected a generated movement with wrist correction.")
    return [(partial(generated_movement.plan, row), partial(generated_movement.adjust, row))
            for row in rows]


def _movement_record(generated, adapter):
    """Read the wrist and arm again for each movement without resetting the scene."""
    from .desktop_environments import simulation
    from .grasp_aim import OBSERVE

    controllers = _controllers(generated, adapter)
    seed = 9_000_000 + int(generated["id"]) % 2**32
    task = generated["task"]
    low, high = np.array(LIMITS).T
    with simulation(task, seed) as sim:
        record = {
            "model_kind": generated["model_kind"], "seed": seed, "task": task, "command": task["command"],
            "joint_names": JOINTS, "fps": FPS, "initial_rad": sim.state.tolist(),
            "wrist_frames": [], "planned_steps": FRAMES * len(controllers),
            "targets_rad": [], "states_rad": [], "clipped_joint_values": 0,
        }
        if "behavior" not in task:
            record["object_xyz"] = []

        def step(action):
            record["targets_rad"].append(action.tolist())
            record["states_rad"].append(sim.state.tolist())
            if "object_xyz" in record:
                record["object_xyz"].append(sim.object_xyz.tolist())
            sim.step(action)

        for index, (plan, adjust) in enumerate(controllers):
            record["wrist_frames"].append(index * FRAMES)
            raw = plan(sim.state, sim.wrist_image())
            path = np.clip(raw, low, high)
            clipped = path != raw
            for frame in range(FRAMES):
                if adjust is not None and frame == OBSERVE:
                    raw = adjust(path, sim.state, sim.wrist_image())
                    path = np.clip(raw, low, high)
                    clipped[frame:] |= path[frame:] != raw[frame:]
                    record["wrist_frames"].append(index * FRAMES + frame)
                step(path[frame])
            record["clipped_joint_values"] += int(np.count_nonzero(clipped))
        # Hold only after the last generated movement, keeping the 15-second preview.
        for _ in range(record["planned_steps"], DESKTOP_FRAMES):
            step(path[-1])
        record["metrics"] = sim.metrics()
    return record


def _tracking_record(generated, adapter):
    from . import general_policy, sorting_policy
    from .desktop_environments import simulation

    overhead = generated["model_kind"] == SORTING
    policy = sorting_policy if overhead else general_policy
    weights = policy.load(adapter)
    task = generated["task"]
    seed = task["seed"] if overhead else 9_000_000 + int(generated["id"]) % 2**32
    with simulation(task, seed) as sim:
        record = {
            "model_kind": generated["model_kind"],
            "seed": seed,
            "task": task,
            "command": task["command"],
            "joint_names": JOINTS,
            "fps": sim.fps,
            "initial_rad": sim.state.tolist(),
        }
        record["metrics"] = policy.rollout(sim, weights, record)
        # Broad pad requests allow any pickup order. Explicit sequences must
        # also satisfy the selected scene's order to receive a passing score.
        if not overhead and task.get("behavior") in ("sort", "sort_three"):
            request = generated.get("description", "").lower()
            if any(cue in request for cue in ("first", "starting with", "in that order", "then ")):
                record["ordered"] = True
                record["metrics"] = general_policy.measure(sim, ordered=True)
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
    if generated.get("model_kind") == VLA:
        record = _vla_record(generated, adapter)
    elif generated.get("model_kind") in (SORTING, GENERAL):
        record = _tracking_record(generated, adapter)
    elif generated.get("model_kind") in (RESEARCH, GENERATED, MOVEMENT):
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
