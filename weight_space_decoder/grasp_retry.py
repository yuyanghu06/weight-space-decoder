"""Continue pending grasp_scale specialists and measure rescues on paired starts."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from safetensors import safe_open
from safetensors.torch import load_file
import torch

from .full_adapter import FullAdapterSwap
from .grasp_fit import train
from .grasp_objective import GraspFocusScene
from .grasp_scale import compact, read_pool, rebuild, record, verify_rounds, write_bytes
from .multilayer import LEARNING_RATE
from .multilayer_evaluate import record_matches
from .multilayer_study import (
    MIN_SUCCESSES, TRIALS, _merged_coverage, atomic_write, digest, indexed, read_rows, save_json,
)
from .policy import Profile, SO101Policy
from .synthetic_baseline import NOISE_SEED
from .synthetic_fit import PROFILE_PATH
from .synthetic_rollout import DRAW_SEEDS, play
from .synthetic_scene import FPS, FRAMES


@dataclass
class Candidate:
    task: dict
    row: dict
    previous: dict
    receipt_sha256: str

    @property
    def initialization(self):
        return dict(type="pending", adapter_sha256=self.row["adapter_sha256"],
                    pending_round=self.row["pending_round"], successes=self.row["successes"])


def fresh_starts(index, admission=False):
    # The original two training screens used 81,000,000 and 81,100,000.
    first = (82_100_000 if admission else 82_000_000) + index * TRIALS
    return list(range(first, first + TRIALS))


def prioritize(candidates):
    """Try one per family before a second, ranking by the latest training screen."""
    def priority(candidate):
        latest = candidate.previous.get("rounds", [candidate.previous])[-1]
        return (-candidate.row["successes"], latest["training"]["final_mse_rad2"],
                candidate.task["diversity_index"])

    # Keep the original ranking among families at each depth.
    seen = Counter()
    passes = []
    for candidate in sorted(candidates, key=priority):
        group = candidate.task["group"]
        if seen[group] == len(passes):
            passes.append([])
        passes[seen[group]].append(candidate)
        seen[group] += 1
    return [candidate for group in passes for candidate in group]


def read_prior(prior, pool, profile):
    """Check the original training settings, latest weights and screen receipts."""
    tasks, caps = read_pool(pool)
    by_id = indexed(tasks)
    config = json.loads((prior / "config.json").read_text())
    if (not config.get("keep_pending") or config["actions_per_observation"] not in (10, 50)
            or digest(profile) != config["profile_sha256"]
            or digest(pool / "tasks.jsonl") != config["tasks_sha256"]
            or digest(pool / "capabilities.jsonl") != config["capabilities_sha256"]):
        raise ValueError("Expected the same training pool, wrist profile and pending grasp_scale batch")
    rows = indexed(read_rows(prior / "pending.jsonl"))
    if not rows or len(rows) != json.loads((prior / "summary.json").read_text())["pending"]:
        raise ValueError("Missing or incomplete pending manifest")
    common = digest(prior / "shared.safetensors")
    candidates = []
    for name, row in rows.items():
        task = by_id[name]
        receipt = prior / "tasks" / f"{name}.json"
        previous = json.loads(receipt.read_text())
        verify_rounds(previous, task, prior, config)
        rounds = previous.get("rounds", [previous])
        latest = rounds[-1]["multilayer"]
        if (previous["status"] != "pending" or row["part"] != f"parts/{name}.safetensors.gz"
                or row["shared_sha256"] != common or row != dict(
                    caps[name], **previous["pending"], status="pending", pending_round=len(rounds),
                    successes=latest["successes"], trials=TRIALS)):
            raise ValueError(f"Pending weights disagree with the latest training receipt: {name}")
        for entry in rounds:
            training = entry["training"]
            if (training["batch_size"] != config["batch_size"] or training["focus"] != config["focus"]
                    or training["normal_episodes"] != config["normal"]
                    or training["recovery_episodes"] != config["recovery"]
                    or training["seed"] != NOISE_SEED or not math.isfinite(training["final_mse_rad2"])):
                raise ValueError(f"Training settings changed: {name}")
        candidates.append(Candidate(task, row, previous, digest(receipt)))
    return config, caps, prioritize(candidates)


def checked_part(folder, row):
    part = folder / row["part"]
    if digest(part) != row["part_sha256"] or part.stat().st_size != row["bytes"]:
        raise ValueError(f"Changed compact weights: {part}")
    return part


def restore_one(prior, row, work):
    """Reconstruct only the most recent pending file, even if an earlier score was higher."""
    common = prior / "shared.safetensors"
    part = checked_part(prior, row)
    with safe_open(common, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    data = rebuild(load_file(common, device="cpu"), metadata, part.read_bytes(), row["adapter_sha256"])
    path = work / "prior.safetensors"
    write_bytes(path, data)
    return path


def regenerate(candidate, work, config):
    """Use the original seed ranges and accept only byte-identical demonstrations."""
    paths = []
    for key in ("normal", "recovery"):
        files, observed = record(
            candidate.task, candidate.task["diversity_index"], work / key, config[key],
            key == "recovery", config["actions_per_observation"],
        )
        if len(files) != config[key] or observed != candidate.previous[key]:
            raise ValueError(f"Regenerated {key} recordings differ from the original: {candidate.row['id']}")
        paths.append(files)
    return paths


def screen(runner, task, checksum, seeds, output, label, stride):
    with ExitStack() as stack:
        scenes = [stack.enter_context(GraspFocusScene(task, seed)) for seed in seeds]
        records = play(runner, task, scenes, frames=FRAMES, actions_per_observation=stride)
    if not record_matches(records, seeds):
        raise ValueError(f"Incomplete {label} screen: {task['id']}")
    data = dict(task=task, adapter_sha256=checksum, frames=FRAMES, fps=FPS,
                actions_per_observation=stride, records=records)
    trace = output / "traces" / f"{task['id']}-{label}.json.gz"
    write_bytes(trace, gzip.compress(json.dumps(data, allow_nan=False).encode(), compresslevel=1, mtime=0))
    return dict(adapter_sha256=checksum, trials=TRIALS, successes=sum(r["metrics"]["success"] for r in records),
                trace=trace.relative_to(output).as_posix(), trace_sha256=digest(trace))


def compare(runner, swap, task, initial, adapter, output, stride):
    """The before/after starts match exactly. Only the independent screen admits weights."""
    paired = fresh_starts(task["diversity_index"])
    admission = fresh_starts(task["diversity_index"], True)
    try:
        swap.load(initial)
        before = screen(runner, task, digest(initial), paired, output, "before", stride)
        swap.load(adapter)
        checksum = digest(adapter)
        merged = _merged_coverage(swap, initial)
        after = screen(runner, task, checksum, paired, output, "after", stride)
        trial = screen(runner, task, checksum, admission, output, "admission", stride)
    finally:
        swap.restore()
    trial["merged_coverage"] = merged
    return dict(paired=dict(seeds=paired, before=before, after=after), rollout_seeds=admission, multilayer=trial)


def outcome(result):
    before = result["paired"]["before"]["successes"]
    after = result["paired"]["after"]["successes"]
    accepted = result["multilayer"]["successes"] >= MIN_SUCCESSES
    metrics = result["training"]
    # A drop on new starts despite lower training error is a warning, not proof.
    regression = after < before and metrics["final_mse_rad2"] < metrics["initial_mse_rad2"]
    return dict(status="accepted" if accepted else "pending",
                verified_rescue=accepted and before < MIN_SUCCESSES <= after,
                possible_overfit=regression)


def verify_result(result, candidate, output, config):
    """Recheck both policies' traces and the distinct admission trial on resume."""
    task, row = candidate.task, candidate.row
    name, index = task["id"], task["diversity_index"]
    paired = result["paired"]
    trial = result["multilayer"]
    metrics = result["training"]
    part = result["compact" if result["status"] == "accepted" else "pending"]
    if (result["id"] != name or result["index"] != index
            or result["prior_receipt_sha256"] != candidate.receipt_sha256
            or result["initialization"] != candidate.initialization
            or result["normal"] != candidate.previous["normal"] or result["recovery"] != candidate.previous["recovery"]
            or paired["seeds"] != fresh_starts(index) or result["rollout_seeds"] != fresh_starts(index, True)
            or any(result[key] != value for key, value in outcome(result).items())
            or trial["merged_coverage"]["initial_adapter_sha256"] != row["adapter_sha256"]
            or metrics["changed_layers"] != 300 or metrics["seed"] != NOISE_SEED or not metrics["optimizer_reset"]
            or metrics["normal_episodes"] != config["normal"] or metrics["recovery_episodes"] != config["recovery"]
            or any(metrics[key] != config[key] for key in (
                "epochs", "epoch_offset", "learning_rate", "batch_size", "focus", "actions_per_observation"))
            or part["part"] != f"parts/{name}.safetensors.gz"
            or part["shared_sha256"] != row["shared_sha256"]
            or digest(output / "shared.safetensors") != part["shared_sha256"]
            or part["adapter_sha256"] == row["adapter_sha256"]):
        raise ValueError(f"Changed retry settings, weights or outcome: {name}")
    checked_part(output, part)
    layouts = []
    for label, trial, seeds, checksum in (
        ("before", paired["before"], paired["seeds"], row["adapter_sha256"]),
        ("after", paired["after"], paired["seeds"], part["adapter_sha256"]),
        ("admission", trial, result["rollout_seeds"], part["adapter_sha256"]),
    ):
        trace = output / "traces" / f"{name}-{label}.json.gz"
        evidence = json.loads(gzip.decompress(trace.read_bytes()))
        records = evidence["records"]
        if (trial["trace"] != trace.relative_to(output).as_posix() or trial["trace_sha256"] != digest(trace)
                or evidence["task"] != task or evidence["actions_per_observation"] != config["actions_per_observation"]
                or evidence["adapter_sha256"] != checksum or trial["adapter_sha256"] != checksum
                or trial["trials"] != TRIALS or not record_matches(records, seeds)
                or trial["successes"] != sum(r["metrics"]["success"] for r in records)):
            raise ValueError(f"Changed {label} trial: {name}")
        layouts.append([(r["initial_rad"], r["object_xyz"][0], r["metrics"]["goal_xy_m"]) for r in records])
    if layouts[0] != layouts[1]:
        raise ValueError(f"Paired starting layouts differ: {name}")


def publish(output, results, caps, config, reason):
    accepted, pending, outcomes = [], [], []
    for result in results:
        name = result["id"]
        trial = result["multilayer"]
        paired = result["paired"]
        score = dict(successes=trial["successes"], trials=trial["trials"])
        if result["status"] == "accepted":
            accepted.append(dict(caps[name], **result["compact"], **score))
        else:
            pending.append(dict(caps[name], **result["pending"], **score, status="pending",
                                pending_round=result["initialization"]["pending_round"] + 1))
        outcomes.append(dict(
            id=name, group=caps[name]["group"], before=paired["before"]["successes"],
            after=paired["after"]["successes"], **score, **outcome(result),
            result=f"tasks/{name}.json", result_sha256=digest(output / "tasks" / f"{name}.json"),
        ))
    for filename, rows in (("compact.jsonl", accepted), ("pending.jsonl", pending)):
        atomic_write(output / filename, "".join(json.dumps(row) + "\n" for row in rows))
    summary = dict(
        completed=len(results), available=len(config["order"]), accepted=len(accepted), pending=len(pending),
        reason=reason, verified_rescues=sum(r["verified_rescue"] for r in outcomes),
        possible_overfits=sum(r["possible_overfit"] for r in outcomes), results=outcomes,
        paired_before=sum(r["before"] for r in outcomes), paired_after=sum(r["after"] for r in outcomes),
        admission_successes=sum(r["successes"] for r in outcomes), trials_per_screen=len(outcomes) * TRIALS,
        bytes=sum(p.stat().st_size for p in output.rglob("*") if p.is_file() and p.name != "summary.json"),
    )
    save_json(output / "summary.json", summary)
    return summary


def run(prior, pool, output, scratch, *, profile=PROFILE_PATH, epochs=4, lr=1e-6, limit=None, device="cuda"):
    if output.resolve().is_relative_to(prior.resolve()) or prior.resolve().is_relative_to(output.resolve()):
        raise ValueError("Choose a separate output directory for the retry")
    previous, caps, candidates = read_prior(prior, pool, profile)
    if (epochs < 1 or (limit is not None and limit < 1)
            or not 0 < lr < previous.get("retry_lr", LEARNING_RATE)):
        raise ValueError("Use positive epochs and limit, with a lower learning rate than the last fit")
    settings = Profile.load(profile)
    if (list(settings.cameras) != ["wrist"] or settings.units != "radians"
            or settings.fps != FPS or settings.chunk_size != 50):
        raise ValueError("Expected a 30 Hz wrist profile with 50-step radian chunks")
    options = dict(
        batch_size=previous["batch_size"], focus=previous["focus"],
        actions_per_observation=previous["actions_per_observation"], epochs=epochs, learning_rate=lr,
        epoch_offset=previous["epochs"] + previous.get("retry_epochs", 0),
    )
    config = dict(
        **options, normal=previous["normal"], recovery=previous["recovery"], device=device,
        tasks_sha256=previous["tasks_sha256"], capabilities_sha256=previous["capabilities_sha256"],
        profile_sha256=previous["profile_sha256"], prior_config_sha256=digest(prior / "config.json"),
        pending_sha256=digest(prior / "pending.jsonl"), draw_seeds=list(DRAW_SEEDS), training_noise_seed=NOISE_SEED,
        order=[c.row["id"] for c in candidates], prior_receipts={c.row["id"]: c.receipt_sha256 for c in candidates},
    )
    selected = candidates[:limit]
    setup = output / "config.json"
    if setup.exists():
        if (json.loads(setup.read_text()) != config
                or {p.stem for p in (output / "tasks").glob("*.json")} - set(config["order"][:limit])):
            raise ValueError("Changed retry inputs or shorter limit. Choose a separate output directory")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new output directory")
    for folder in (output / "tasks", output / "traces", output / "parts", scratch):
        folder.mkdir(parents=True, exist_ok=True)
    save_json(setup, config)

    runner = None
    results = []
    for candidate in selected:
        task, row = candidate.task, candidate.row
        name = task["id"]
        receipt = output / "tasks" / f"{name}.json"
        resumed = receipt.exists()
        if resumed:
            checked_part(prior, row)
            result = json.loads(receipt.read_text())
            verify_result(result, candidate, output, config)
        else:
            started = time.monotonic()
            print(f"Continuing {name} from epoch {options['epoch_offset']}", flush=True)
            with TemporaryDirectory(dir=scratch, prefix="retry-") as temp:
                work = Path(temp)
                initial = restore_one(prior, row, work)
                normal, fixes = regenerate(candidate, work, config)
                if runner is None:
                    runner = SO101Policy(settings, device=device, num_steps=1)
                    swap = FullAdapterSwap(runner.policy)
                adapter = work / f"{name}.safetensors"
                metrics = train(runner, task, normal, fixes, initial, adapter, **options)
                trials = compare(runner, swap, task, initial, adapter, output, options["actions_per_observation"])
                result = dict(
                    id=name, index=task["diversity_index"], prior_receipt_sha256=candidate.receipt_sha256,
                    initialization=candidate.initialization,
                    normal=candidate.previous["normal"], recovery=candidate.previous["recovery"],
                    training=metrics, **trials,
                )
                result.update(outcome(result))
                result["compact" if result["status"] == "accepted" else "pending"] = compact(adapter, output)
                result["seconds"] = time.monotonic() - started
                verify_result(result, candidate, output, config)
                save_json(receipt, result)
        results.append(result)
        # Never replace the previous full manifest with a partially checked prefix.
        if resumed and len(results) < len(selected):
            continue
        reason = "running" if len(results) < len(selected) else (
            "limit" if len(selected) < len(candidates) else "complete")
        summary = publish(output, results, caps, config, reason)
        print(json.dumps(summary["results"][-1]), flush=True)
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True, help="Complete grasp_scale batch with pending.jsonl")
    parser.add_argument("--pool", type=Path, required=True, help="Matching diversity tasks and capabilities")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--epochs", type=int, default=4, help="Additional epochs after the last saved fit")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--limit", type=int, help="Maximum tasks, including any resumed tasks")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
