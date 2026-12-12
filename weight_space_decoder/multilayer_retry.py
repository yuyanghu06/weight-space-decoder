"""Continue weak full-policy specialists and admit them only after fresh rollouts."""

import argparse
import json
import math
from os.path import relpath
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import torch

from .full_adapter import FullAdapterSwap
from .multilayer import train
from .multilayer_study import (
    MIN_SUCCESSES, TRIALS, atomic_write, digest, evaluate, indexed, read_rows, save_json,
    training_inputs, verify_saved,
)
from .policy import Profile, SO101Policy
from .synthetic_fit import PROFILE_PATH
from .synthetic_scene import FPS

BATCH_SIZE = 10
PROBE_EPISODES = 4
RETRY_SEED_BASE = 40_000_000
SEEDS_PER_ROUND = 1_000_000


def read_json(path):
    return json.loads(path.read_text())


def decision(metrics, successes, streak):
    """Keep failed specialists eligible unless two successive epochs overfit."""
    before, after, val_before, val_after = (
        metrics[key] for key in (
            "initial_mse_rad2", "final_mse_rad2",
            "initial_validation_mse_rad2", "final_validation_mse_rad2",
        )
    )
    if not all(math.isfinite(value) and value >= 0 for value in (before, after, val_before, val_after)):
        raise ValueError("Expected finite, nonnegative training and held-out angle errors")
    if type(successes) is not int or not 0 <= successes <= TRIALS:
        raise ValueError("Invalid retry completion count")
    if successes >= MIN_SUCCESSES:
        return "accepted", 0
    streak = streak + 1 if after < before and val_after > val_before else 0
    return ("retired" if streak >= 2 else "pending"), streak


def read_retry(folder, name, original_hash, starting_hash, streak):
    path = folder / "tasks" / f"{name}.json"
    record = read_json(path)
    inputs = record["inputs"]
    trial = record["multilayer"]
    status, new_streak = decision(record["training"], trial["successes"], streak)
    if (
        record["id"] != name or inputs["original_result_sha256"] != original_hash
        or inputs["starting_adapter_sha256"] != starting_hash
        or record["status"] != status or record["overfit_streak"] != new_streak
        or trial["trials"] != TRIALS
        or digest(folder / record["adapter"]) != trial["adapter_sha256"]
        or digest(folder / trial["trace"]) != trial["trace_sha256"]
    ):
        raise ValueError(f"Saved retry evidence changed: {path}")
    return record


def resume_training(folder, name, inputs):
    receipt = folder / "training" / f"{name}.json"
    if receipt.exists():
        saved = read_json(receipt)
        adapter = folder / saved["adapter"]
        if saved["inputs"] != inputs or digest(adapter) != saved["adapter_sha256"]:
            raise ValueError(f"Saved retry training changed: {receipt}")
        return saved
    return None


def summarize(folder, round_number, outcomes, waiting, already_finished, accepted):
    counts = {
        status: sum(record["status"] == status for record in outcomes)
        for status in ("accepted", "pending", "retired")
    }
    summary = {
        "round": round_number,
        "completed": len(outcomes),
        **counts,
        "accepted_snapshot_count": len(accepted),
        "waiting_previous_round": waiting,
        "finished_in_earlier_rounds": already_finished,
        "results": [
            {
                "id": record["id"], "status": record["status"],
                "successes": record["multilayer"]["successes"], "trials": TRIALS,
                "result": f"tasks/{record['id']}.json",
                "result_sha256": digest(folder / "tasks" / f"{record['id']}.json"),
            }
            for record in outcomes
        ],
    }
    atomic_write(
        folder / "accepted.jsonl",
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in accepted),
    )
    save_json(folder / "summary.json", summary)
    return summary


def run(source_root, study, output, probes, device, profile, round_number):
    from .multilayer_probe import validation_episodes

    if round_number < 1:
        raise ValueError("Choose a positive retry round")
    tasks_path = source_root / "tasks.jsonl"
    caps_path = source_root / "capabilities.jsonl"
    fits_path = source_root / "fit" / "manifest.jsonl"
    tasks = read_rows(tasks_path)
    positions = {task["id"]: index for index, task in enumerate(tasks)}
    by_id = indexed(tasks)
    capabilities = indexed(read_rows(caps_path))
    fits = indexed(read_rows(fits_path))
    if profile is None:
        profile = source_root / "profile.json"
        if not profile.is_file():
            profile = PROFILE_PATH
    settings = Profile.load(profile)
    if (settings.units != "radians" or settings.fps != FPS or settings.chunk_size != 50
            or list(settings.cameras) != ["wrist"]):
        raise ValueError("Expected a 30 Hz wrist camera profile with 50-step radian chunks")

    original_summary = read_json(study / "summary.json")
    profile_hash = digest(profile)
    study_inputs = {
        "tasks_sha256": digest(tasks_path),
        "capabilities_sha256": digest(caps_path),
        "fit_manifest_sha256": digest(fits_path),
        "profile_sha256": profile_hash,
    }
    if any(original_summary[key] != value for key, value in study_inputs.items()):
        raise ValueError("Original study used a different task manifest, fit manifest or policy profile")
    originals = indexed(original_summary["results"])
    folder = output.resolve() / f"round-{round_number}"
    for name in ("adapters", "traces", "tasks", "training"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    if {path.stem for path in (folder / "tasks").glob("*.json")} - originals.keys():
        raise ValueError(f"Retry output already contains results from a different shard: {folder}")

    outcomes, waiting, finished, accepted = [], [], [], []

    def accept(name, adapter, trial):
        if digest(adapter) != trial["adapter_sha256"]:
            raise ValueError(f"Accepted adapter checksum disagrees: {adapter}")
        accepted.append(dict(
            capabilities[name], adapter=relpath(adapter, folder),
            adapter_sha256=trial["adapter_sha256"], successes=trial["successes"],
            trials=trial["trials"],
        ))

    runner = None
    for name, row in originals.items():
        original_path = study / "tasks" / f"{name}.json"
        original_hash = row["result_sha256"]
        if row["result"] != f"tasks/{name}.json" or digest(original_path) != original_hash:
            raise ValueError(f"Original study result changed: {name}")
        original = read_json(original_path)
        score = original["multilayer"]["successes"]
        if (row["successes"], row["trials"], original["multilayer"]["trials"]) != (score, TRIALS, TRIALS):
            raise ValueError(f"Invalid original rollout summary: {name}")
        if score >= MIN_SUCCESSES:
            accept(name, study / original["adapter"], original["multilayer"])
            continue
        task = by_id[name]
        original_inputs = original["inputs"]
        if task["split"] != "train" or original_inputs["epochs"] != 2:
            raise ValueError(f"Expected a two-epoch original training specialist: {name}")
        starting = study / original["adapter"]
        starting_hash = original["multilayer"]["adapter_sha256"]
        streak = 0
        status = "pending"
        for earlier in range(1, round_number):
            prior = output / f"round-{earlier}"
            if not (prior / "tasks" / f"{name}.json").exists():
                status = "waiting"
                break
            last = read_retry(prior, name, original_hash, starting_hash, streak)
            starting = prior / last["adapter"]
            starting_hash = last["multilayer"]["adapter_sha256"]
            status, streak = last["status"], last["overfit_streak"]
            if status != "pending":
                break
        if status == "waiting":
            waiting.append(name)
            continue
        if status != "pending":
            finished.append({"id": name, "status": status, "round": earlier})
            if status == "accepted":
                accept(name, starting, last["multilayer"])
            continue

        legacy, episodes = training_inputs(source_root, task, fits[name], profile_hash)
        verify_saved(original, original_inputs, study, name)
        held_out = validation_episodes(task, episodes, probes, count=PROBE_EPISODES)
        first_seed = RETRY_SEED_BASE + (round_number - 1) * SEEDS_PER_ROUND + positions[name] * TRIALS
        seeds = list(range(first_seed, first_seed + TRIALS))
        inputs = {
            **study_inputs,
            "round": round_number, "epoch_offset": round_number + 1, "epochs": 1,
            "batch_size": BATCH_SIZE, "training_draws": original_inputs["training_draws"],
            "training_noise_seed": original_inputs["training_noise_seed"], "device": device,
            "original_result_sha256": original_hash, "starting_adapter_sha256": starting_hash,
            "original_adapter_sha256": fits[name]["adapter_sha256"],
            "episode_sha256": fits[name]["episode_sha256"],
            "validation_sha256": {path.name: digest(path) for path in held_out},
            "rollout_seeds": seeds,
        }
        result_path = folder / "tasks" / f"{name}.json"
        if result_path.exists():
            result = read_retry(folder, name, original_hash, starting_hash, streak)
            if result["inputs"] != inputs:
                raise ValueError(f"Retry inputs changed: {name}")
        else:
            if runner is None:
                runner = SO101Policy(settings, device=device, num_steps=1)
                swap = FullAdapterSwap(runner.policy)
            saved = resume_training(folder, name, inputs)
            if saved is None:
                attempt = Path(mkdtemp(prefix=f"{name}-", dir=folder / "adapters"))
                adapter = attempt / f"{name}.safetensors"
                metrics = train(
                    runner, task, episodes, starting, adapter, epochs=1, batch_size=BATCH_SIZE,
                    draws=inputs["training_draws"], seed=inputs["training_noise_seed"],
                    epoch_offset=inputs["epoch_offset"], validation_paths=held_out,
                )
                saved = {
                    "inputs": inputs, "adapter": adapter.relative_to(folder).as_posix(),
                    "adapter_sha256": digest(adapter), "training": metrics,
                }
                save_json(folder / "training" / f"{name}.json", saved)
            metrics = saved["training"]
            adapter = folder / saved["adapter"]
            trial = evaluate(
                runner, swap, task, adapter, seeds, folder, f"retry-{uuid4().hex[:10]}", initial=legacy
            )
            if trial["trials"] != TRIALS or trial["adapter_sha256"] != saved["adapter_sha256"]:
                raise ValueError(f"Retry rollout evidence disagrees with its trained adapter: {name}")
            status, new_streak = decision(metrics, trial["successes"], streak)
            result = {
                "id": name, "adapter": saved["adapter"], "inputs": inputs,
                "training": metrics, "multilayer": trial,
                "status": status, "overfit_streak": new_streak,
            }
            save_json(result_path, result)
            print(
                f"{name}: {trial['successes']}/{TRIALS} {status}; "
                f"train {metrics['initial_mse_rad2']:.5g} -> {metrics['final_mse_rad2']:.5g}; "
                f"held out {metrics['initial_validation_mse_rad2']:.5g} -> "
                f"{metrics['final_validation_mse_rad2']:.5g}",
                flush=True,
            )
        outcomes.append(result)
        if result["status"] == "accepted":
            accept(name, folder / result["adapter"], result["multilayer"])
    summary = summarize(folder, round_number, outcomes, waiting, finished, accepted)
    print(f"Round {round_number}: {summary['accepted']} accepted, {summary['retired']} retired, "
          f"{summary['pending']} pending, {len(waiting)} awaiting a previous round", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(".runs/expanded"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--round", type=int, required=True, dest="round_number")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
