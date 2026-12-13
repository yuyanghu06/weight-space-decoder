"""Fit rank-32 policies on normal grasps and measured corrections after a miss."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .full_adapter import FullAdapterSwap
from .full_inject import full_inject
from .grasp_objective import GraspFocusScene, grasp_mse
from .grasp_recovery import RECOVERY_FRAME
from .multilayer import LEARNING_RATE, coverage, predict
from .multilayer_study import (
    MIN_SUCCESSES, TRIALS, _merged_coverage, digest, indexed, publish,
    read_rows, save_json, select_tasks, verify_saved,
)
from .policy import Profile, SO101Policy
from .synthetic_baseline import ACTION_ROWS, ACTIONS_PER_VIEW, NOISE_SEED
from .synthetic_fit import PROFILE_PATH
from .synthetic_rollout import DRAW_SEEDS, play
from .synthetic_scene import FPS, FRAMES

FRESH_START = 80_000_000


@dataclass
class Views:
    states: torch.Tensor
    targets: torch.Tensor
    images: torch.Tensor
    rows: torch.Tensor
    recovery: torch.Tensor
    seeds: list[int]


def read_views(normal, corrections, actions_per_observation):
    """Match action prefixes to the wrist and state immediately before execution."""
    stride = actions_per_observation
    if stride not in (10, 50) or not normal or not corrections:
        raise ValueError("Need normal and correction episodes and a 10- or 50-action interval")
    frames = np.arange(0, FRAMES, stride)
    states, targets, images, rows, recovery, seeds = [], [], [], [], [], []
    for correcting, paths in ((False, normal), (True, corrections)):
        # The deliberately wrong approach is context only. Copying it would
        # teach the controller to create the miss it is supposed to correct.
        first = RECOVERY_FRAME // stride if correcting else 0
        for path in paths:
            with np.load(path, allow_pickle=False) as episode:
                if not episode["success"].item() or ("recovery_frame" in episode) != correcting:
                    raise ValueError(f"Failed or misclassified recording: {path}")
                if correcting and int(episode["recovery_frame"].item()) != RECOVERY_FRAME:
                    raise ValueError(f"Wrong correction frame: {path}")
                if stride == ACTIONS_PER_VIEW:
                    wrist = episode["wrist"]
                else:
                    if "wrist_dense" not in episode or not np.array_equal(episode["wrist_dense_frames"], frames):
                        raise ValueError(f"Expected a recorded wrist image every {stride} actions: {path}")
                    wrist = episode["wrist_dense"]
                state, target = episode["states_rad"], episode["targets_rad"]
                if (state.shape != (FRAMES, ACTION_ROWS) or target.shape != state.shape
                        or not np.isfinite(state).all() or not np.isfinite(target).all()
                        or wrist.shape != (len(frames), 256, 256, 3) or wrist.dtype != np.uint8):
                    raise ValueError(f"Invalid wrist or six-joint demonstration: {path}")
                states.append(state[frames[first:]])
                targets.append(target.reshape(len(frames), stride, ACTION_ROWS)[first:])
                images.append(wrist[first:])
                rows.append(len(seeds) * len(frames) + np.arange(first, len(frames)))
                recovery.append(np.full(len(frames) - first, correcting))
                seeds.append(int(episode["seed"].item()))
    if len(seeds) != len(set(seeds)) or not all(0 < seed < 9_000_000 for seed in seeds):
        raise ValueError("Expected distinct recording seeds below the evaluation range")
    return Views(
        torch.from_numpy(np.concatenate(states)).float(),
        torch.from_numpy(np.concatenate(targets)).float(),
        torch.from_numpy(np.concatenate(images)),
        torch.from_numpy(np.concatenate(rows)),
        torch.from_numpy(np.concatenate(recovery)),
        seeds,
    )


def train(runner, task, normal, corrections, initial, adapter, *, epochs, batch_size, focus,
          actions_per_observation, learning_rate=LEARNING_RATE, epoch_offset=0):
    """Keep SmolVLA's 50-action output, supervising only the executed prefix."""
    started = time.monotonic()
    cfg = runner.policy.config
    if cfg.num_steps != 1 or runner.profile.units != "radians":
        raise ValueError("Expected single-step SmolVLA in radians")
    stride = actions_per_observation
    views = read_views(normal, corrections, stride)
    count = len(views.rows)
    rng = torch.Generator().manual_seed(NOISE_SEED)

    def batches():
        for indices in torch.randperm(count, generator=rng).split(batch_size):
            yield indices, torch.randn(len(indices), ACTIONS_PER_VIEW, cfg.max_action_dim, generator=rng)

    # Resume the shuffle and noise sequence without forwarding old examples.
    for _ in range(epoch_offset):
        for _ in batches():
            pass

    def forward(indices, noise):
        return predict(runner, task["command"], views.states[indices], views.images[indices], noise)

    # Reuse the same noise before and after training on one complete example
    # of each kind. These diagnostics do not decide which adapters pass.
    probe_indices = torch.cat([
        torch.arange(FRAMES // stride),
        torch.where(views.recovery)[0][:(FRAMES - RECOVERY_FRAME) // stride],
    ])
    probe_noise = torch.randn(len(probe_indices), ACTIONS_PER_VIEW, cfg.max_action_dim,
                              generator=torch.Generator().manual_seed(NOISE_SEED + 1))

    @torch.no_grad()
    def probe():
        predictions = torch.cat([
            forward(indices, noise)[:, :stride].cpu()
            for indices, noise in zip(probe_indices.split(batch_size), probe_noise.split(batch_size), strict=True)
        ])
        error = (predictions - views.targets[probe_indices]).square().mean().item()
        if not math.isfinite(error):
            raise ValueError("Nonfinite probe error")
        return error

    steps = 0
    losses, errors = [], []
    with full_inject(runner.policy, initial, seed=NOISE_SEED) as layers:
        parameters = layers.parameters()
        optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        before = probe()
        for _ in range(epochs):
            total = torch.zeros(2, device=cfg.device)
            for indices, noise in batches():
                optimizer.zero_grad(set_to_none=True)
                prediction = forward(indices, noise)
                target = views.targets[indices].to(cfg.device)
                loss = grasp_mse(prediction, target, views.rows[indices], focus,
                                 actions_per_observation=stride, recovery=views.recovery[indices])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                total[0] += loss.detach() * len(indices)
                total[1] += (prediction.detach()[:, :stride] - target).square().mean() * len(indices)
                steps += 1
            losses.append(total[0].item() / count)
            errors.append(total[1].item() / count)
        after = probe()
        changes = coverage(layers.coverage())
        layers.save(adapter)
    return {
        "epochs": epochs, "batch_size": batch_size, "draws": 1, "seed": NOISE_SEED,
        "episodes": len(views.seeds), "normal_episodes": len(normal), "recovery_episodes": len(corrections),
        "views_per_epoch": count, "steps": steps, "actions_per_observation": stride,
        "recovery_start": RECOVERY_FRAME, "focus": focus, "learning_rate": learning_rate,
        **({"epoch_offset": epoch_offset, "optimizer_reset": True} if epoch_offset else {}),
        "epoch_train_mse_rad2": errors, "epoch_weighted_mse_rad2": losses,
        "probe_views": len(probe_indices), "probe_draws": 1, "probe_seed": NOISE_SEED + 1,
        "initial_mse_rad2": before, "final_mse_rad2": after,
        "seconds": time.monotonic() - started, **changes,
    }


def evaluate(runner, swap, task, adapter, initial, seeds, output, stride):
    """Measure grasp alignment as well as the standard five closed-loop trials."""
    try:
        swap.load(adapter)
        merged = _merged_coverage(swap, initial)
        with ExitStack() as stack:
            scenes = [stack.enter_context(GraspFocusScene(task, seed)) for seed in seeds]
            records = play(runner, task, scenes, frames=FRAMES, actions_per_observation=stride)
    finally:
        swap.restore()
    if ([r["seed"] for r in records] != seeds or any(
            len(r[key]) != FRAMES for r in records for key in ("states_rad", "targets_rad", "object_xyz"))):
        raise RuntimeError(f"Incomplete evaluation: {task['id']}")
    checksum = digest(adapter)
    trace = output / "traces" / f"{task['id']}-multilayer.json"
    save_json(trace, {
        "task": task, "adapter_sha256": checksum, "frames": FRAMES, "fps": FPS,
        "actions_per_observation": stride, "records": records,
    })
    return {
        "adapter_sha256": checksum, "successes": sum(bool(r["metrics"]["success"]) for r in records),
        "trials": len(records), "trace": trace.relative_to(output).as_posix(),
        "trace_sha256": digest(trace), "merged_coverage": merged,
    }


def starting_adapter(task, capability, fit, source_root, profile_hash, prior, initial_manifest):
    """Use a verified passing full adapter when available, otherwise the original fit."""
    name = task["id"]
    if name in prior:
        row = prior[name]
        if (any(row.get(key) != value for key, value in capability.items())
                or row["trials"] != TRIALS or not MIN_SUCCESSES <= row["successes"] <= TRIALS):
            raise ValueError(f"Invalid previous specialist for {name}")
        path = initial_manifest.parent / row["adapter"]
    else:
        row = fit
        if (any(row.get(key) != value for key, value in task.items())
                or row["profile_sha256"] != profile_hash or row["adapter"] != f"adapters/{name}.safetensors"):
            raise ValueError(f"Invalid original fit for {name}")
        path = source_root / "fit" / row["adapter"]
    if digest(path) != row["adapter_sha256"]:
        raise ValueError(f"Adapter checksum mismatch: {name}")
    return path, row["adapter_sha256"]


def screen_seeds(index, round_number):
    # Leave room for all 252 manifest positions, independent of the selected subset.
    first = FRESH_START + round_number * 10_000 + index * TRIALS
    return list(range(first, first + TRIALS))


def continuation(previous, output, selected, provenance, weak_only, task_ids, learning_rate):
    """Match the original protocol. Only round length and learning rate may change."""
    if previous.resolve() == output.resolve():
        raise ValueError("Choose a separate output for the continuation")
    path = previous / "summary.json"
    summary = json.loads(path.read_text())
    if provenance["initial_manifest_sha256"] is None:
        provenance["initial_manifest_sha256"] = summary["initial_manifest_sha256"]
    for key, value in provenance.items():
        if key != "epochs" and summary.get(key) != value:
            raise ValueError(f"Previous grasp settings differ: {key}")
    prior_rate = summary.get("learning_rate", LEARNING_RATE)
    rate = prior_rate if learning_rate is None else learning_rate
    if not math.isfinite(rate) or not 0 < rate <= prior_rate:
        raise ValueError("Use a positive learning rate no greater than the previous round's")
    results = indexed(summary["results"])
    available = {task["id"] for _, task in selected} & results.keys()
    if (not available or len(results) != summary["completed"]
            or (task_ids and set(task_ids) - available)):
        raise ValueError("Missing previous grasp results for the requested training range or task IDs")
    if task_ids:
        available = set(task_ids)
    selected = [(i, t) for i, t in selected if t["id"] in available
                and (not weak_only or results[t["id"]]["successes"] < MIN_SUCCESSES)]
    provenance.update(
        previous_summary_sha256=digest(path), round=summary.get("round", 0) + 1,
        epoch_offset=summary.get("epoch_offset", 0) + summary["epochs"], learning_rate=rate,
    )
    current = output / "summary.json"
    if current.is_file():
        existing = json.loads(current.read_text())
        if any(existing.get(key) != value for key, value in provenance.items()):
            raise FileExistsError("Continuation output belongs to a different run")
    elif output.exists() and any(p.is_file() for p in output.rglob("*")):
        raise FileExistsError("Continuation output already contains unverified files")
    return summary, results, selected


def previous_adapter(previous, summary, row, index, task, recordings):
    """Verify the prior training and simulation evidence, including weak adapters."""
    name = task["id"]
    path = previous / "tasks" / f"{name}.json"
    if row["result"] != f"tasks/{name}.json" or digest(path) != row["result_sha256"]:
        raise ValueError(f"Previous task record changed: {name}")
    result = json.loads(path.read_text())
    inputs = result["inputs"]
    trial = result["multilayer"]
    training = result["training"]
    expected = {key: value for key, value in summary.items()
                if key not in ("selected_ids", "completed", "accepted", "results")}
    expected.update(recordings, rollout_seeds=screen_seeds(index, summary.get("round", 0)), compare_head_only=False)
    if (any(inputs.get(key) != value for key, value in expected.items())
            or any(training[key] != summary[key] for key in ("epochs", "batch_size", "focus", "actions_per_observation"))
            or training["learning_rate"] != summary.get("learning_rate", LEARNING_RATE)
            or training.get("epoch_offset", 0) != summary.get("epoch_offset", 0)
            or training["changed_layers"] != 300 or trial["trials"] != TRIALS
            or any(row[key] != trial[key] for key in ("adapter_sha256", "successes", "trials", "trace_sha256"))):
        raise ValueError(f"Previous training evidence differs: {name}")
    verify_saved(result, inputs, previous, name)
    trace = json.loads((previous / trial["trace"]).read_text())
    if (trace["task"] != task or trace["actions_per_observation"] != summary["actions_per_observation"]
            or trace["adapter_sha256"] != trial["adapter_sha256"]
            or [r["seed"] for r in trace["records"]] != expected["rollout_seeds"]
            or sum(bool(r["metrics"]["success"]) for r in trace["records"]) != trial["successes"]):
        raise ValueError(f"Previous simulation evidence differs: {name}")
    return previous / result["adapter"], trial["adapter_sha256"]


def run(source_root, normal_root, recovery_root, output, profile, initial_manifest,
        offset, limit, device, epochs, batch_size, focus, actions_per_observation, *,
        continue_from=None, weak_only=False, task_ids=None, learning_rate=None):
    rows = read_rows(source_root / "tasks.jsonl")
    indexed(rows)
    ordered = select_tasks(rows)
    if (offset < 0 or offset + limit > len(ordered) or min(limit, epochs, batch_size) < 1
            or not math.isfinite(focus) or focus < 1):
        raise ValueError("Choose a nonempty training range, positive epochs and batch size, and focus >= 1")
    selected = ordered[offset:offset + limit]
    capabilities = indexed(read_rows(source_root / "capabilities.jsonl"))
    manifest = source_root / "fit" / "manifest.jsonl"
    fits = indexed(read_rows(manifest))
    prior = indexed(read_rows(initial_manifest)) if initial_manifest and not continue_from else {}
    settings = Profile.load(profile)
    if (list(settings.cameras) != ["wrist"] or settings.units != "radians"
            or settings.fps != FPS or settings.chunk_size != ACTIONS_PER_VIEW):
        raise ValueError("Expected a 30 Hz wrist profile with 50-step radian chunks")
    provenance = {
        "tasks_sha256": digest(source_root / "tasks.jsonl"),
        "capabilities_sha256": digest(source_root / "capabilities.jsonl"),
        "fit_manifest_sha256": digest(manifest), "profile_sha256": digest(profile),
        "initial_manifest_sha256": digest(initial_manifest) if initial_manifest else None,
        "epochs": epochs, "batch_size": batch_size, "training_draws": 1,
        "training_noise_seed": NOISE_SEED, "device": device, "focus": focus,
        "actions_per_observation": actions_per_observation, "recovery_start": RECOVERY_FRAME,
        "rollout_frames": FRAMES, "fps": FPS, "rollout_trials": TRIALS,
        "rollout_draw_seeds": list(DRAW_SEEDS), "minimum_successes": MIN_SUCCESSES,
    }
    options = {}
    if continue_from:
        previous, results, selected = continuation(
            continue_from, output, selected, provenance, weak_only, task_ids, learning_rate,
        )
        options = {key: provenance[key] for key in ("epoch_offset", "learning_rate")}
    elif weak_only or task_ids or learning_rate is not None:
        raise ValueError("Retry options require --continue-from")
    for folder in ("adapters", "traces", "tasks"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    selected_ids = {task["id"] for _, task in selected}
    if {path.stem for path in (output / "tasks").glob("*.json")} - selected_ids:
        raise ValueError("Output contains results from a different training range")
    completed = {}
    runner = None
    for index, task in selected:
        name = task["id"]
        cap = capabilities[name]
        if cap != dict(task, capability_description=cap["capability_description"]):
            raise ValueError(f"Capability differs from the training task: {name}")
        normal = sorted((normal_root / name).glob("*.npz"))
        corrections = sorted((recovery_root / name).glob("*.npz"))
        if not normal or not corrections:
            raise ValueError(f"Missing normal or correction recordings: {name}")
        recordings = {
            "episode_sha256": {path.name: digest(path) for path in normal},
            "recovery_sha256": {path.name: digest(path) for path in corrections},
        }
        if continue_from:
            initial, initial_hash = previous_adapter(
                continue_from, previous, results[name], index, task, recordings,
            )
            origin = {"initial_source": "previous_grasp_fit",
                      "previous_result_sha256": results[name]["result_sha256"],
                      "previous_successes": results[name]["successes"]}
        else:
            initial, initial_hash = starting_adapter(
                task, cap, fits[name], source_root, provenance["profile_sha256"], prior, initial_manifest,
            )
            origin = {"initial_source": "accepted" if name in prior else "fit"}
        seeds = screen_seeds(index, provenance.get("round", 0))
        inputs = {
            **provenance, **recordings, **origin, "original_adapter_sha256": initial_hash,
            "rollout_seeds": seeds, "compare_head_only": False,
        }
        result_path = output / "tasks" / f"{name}.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            verify_saved(result, inputs, output, name)
            completed[name] = result
            continue
        adapter = output / "adapters" / f"{name}.safetensors"
        if continue_from and (adapter.exists() or (output / "traces" / f"{name}-multilayer.json").exists()):
            raise FileExistsError(f"Unverified continuation outputs already exist for {name}")
        if runner is None:
            runner = SO101Policy(settings, device=device, num_steps=1)
            swap = FullAdapterSwap(runner.policy)
        metrics = train(runner, task, normal, corrections, initial, adapter,
                        epochs=epochs, batch_size=batch_size, focus=focus,
                        actions_per_observation=actions_per_observation, **options)
        result = {
            "id": name, "adapter": adapter.relative_to(output).as_posix(), "inputs": inputs,
            "training": metrics, "multilayer": evaluate(
                runner, swap, task, adapter, initial, seeds, output, actions_per_observation,
            ),
        }
        save_json(result_path, result)
        completed[name] = result
        publish(output, provenance, selected, completed, capabilities)
        print(f"{name}: {result['multilayer']['successes']}/{TRIALS}, "
              f"{metrics['steps']} steps starting from {inputs['initial_source']}", flush=True)
    return publish(output, provenance, selected, completed, capabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(".runs/expanded"))
    parser.add_argument("--normal-root", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--initial-manifest", type=Path, help="Prior accepted.jsonl, falling back to original fits")
    parser.add_argument("--continue-from", type=Path, help="Continue weights from a previous grasp_fit output")
    parser.add_argument("--weak-only", action="store_true", help="Only continue specialists below four of five")
    parser.add_argument("--task-ids", nargs="+", help="Restrict continuation to these IDs in the selected range")
    parser.add_argument("--learning-rate", type=float, help="Lower or retain the previous round's Adam learning rate")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--focus", type=float, default=2.0)
    parser.add_argument("--actions-per-observation", type=int, choices=(10, 50), default=10)
    torch.set_num_threads(4)
    summary = run(**vars(parser.parse_args()))
    print(f"Accepted {summary['accepted']}/{summary['completed']}", flush=True)


if __name__ == "__main__":
    main()
