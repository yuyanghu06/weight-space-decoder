"""Hill climb a supervised VLA generator on paired simulations, then freeze and test it."""

import argparse
import json
import math
import shutil
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import fmean
from time import monotonic

import torch
from safetensors.torch import load, save

from . import vla_generator, vla_language, vla_runtime
from .general_layouts import GROUPS, seed_for
from .vla_boxes import task_for as box_task
from .vla_policy import DEFAULT_SYSTEM

ROOT = Path(".runs/vla")
FAMILIES = (*GROUPS, "sort_boxes")
STAGES = tuple(FAMILIES[i : i + 3] for i in range(0, len(FAMILIES), 3))
START = {"train": 200_000, "guard": 210_000, "test": 220_000}


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write(path, value, *, replace=False):
    """Only the index is mutable. Trial files and decisions are append-only."""
    if path.exists() and not replace:
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Run settings or results changed at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    pending.replace(path)


def _archive(folder, tensors):
    """Keep each exact export or generator update under its content hash."""
    data = save(tensors)
    digest = sha256(data).hexdigest()
    path = folder / (digest + ".safetensors")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".tmp")
        pending.write_bytes(data)
        pending.replace(path)
    if _digest(path) != digest:
        raise ValueError(f"Changed weights at {path}")
    return digest


def _requests(groups, split, number):
    requests = {}
    for group in groups:
        phrases = vla_language.prompts(group, split)
        requests[group] = phrases[number % len(phrases)]
    return requests


def compare(before, after):
    """Compare identical starts and wording. Count each lost success separately."""
    for a, b in zip(before, after, strict=True):
        if any(
            a[k] != b[k] for k in ("group", "split", "index", "seed", "prompt", "instruction", "system")
        ):
            raise ValueError("Mismatched simulation layouts or text")
    return {
        "count": len(before),
        "before_successes": sum(a["success"] for a in before),
        "after_successes": sum(b["success"] for b in after),
        "losses": sum(a["success"] and not b["success"] for a, b in zip(before, after)),
        "wins": sum(not a["success"] and b["success"] for a, b in zip(before, after)),
        "before_reward": fmean(r["reward"] for r in before),
        "after_reward": fmean(r["reward"] for r in after),
        "gain": fmean(b["reward"] - a["reward"] for a, b in zip(before, after)),
    }


def _distance(metrics):
    if "objects" in metrics:
        return fmean(item["final_distance_m"] for item in metrics["objects"])
    if "object_xyz_m" in metrics and metrics.get("goal_xy_m") is not None:
        return math.dist(metrics["object_xyz_m"][:2], metrics["goal_xy_m"])
    for key in ("goal_distance_m", "final_distance_m", "center_error_m"):
        if key in metrics:
            return metrics[key]
    return None


def _review(before, after):
    result = compare(before, after)
    groups = {}
    for group in FAMILIES:
        pair = [[r for r in rows if r["group"] == group] for rows in (before, after)]
        groups[group] = compare(*pair)
        for side, rows in zip(("before", "after"), pair, strict=True):
            distances = [_distance(r["metrics"]) for r in rows]
            if None not in distances:
                groups[group][f"{side}_distance_m"] = fmean(distances)
    # A gain in another behavior must never compensate for a regression.
    clean = not result["losses"] and all(g["gain"] >= 0 for g in groups.values())
    return dict(**result, groups=groups, no_regressions=clean)


class _Run:
    def __init__(self, output, config, source=None):
        self.output = output
        self.config = config
        self.source = output / "initial.pt"
        self.initial = vla_generator.load(source or self.source)
        if not self.initial.converged:
            raise ValueError("Finish supervised generator validation before hill climbing")
        if source is not None:
            _write(output / "config.json", config)
            if not self.source.exists():
                shutil.copyfile(source, output / "initial.tmp")
                (output / "initial.tmp").replace(self.source)
        if _digest(self.source) != config["source_sha256"]:
            raise ValueError("Changed supervised baseline")

    def checkpoint(self, writer):
        # Store the exact changed tensors relative to initial.pt, not hundreds
        # of identical copies of the 100M planner and decoder.
        base = self.initial.state_dict()
        changed = {
            k: v
            for k, v in writer.state_dict().items()
            if v.data_ptr() != base[k].data_ptr() and not torch.equal(v, base[k])
        }
        return _archive(self.output / "updates", changed) if changed else None

    def restore(self, checkpoint):
        if checkpoint is None:
            return self.initial
        path = self.output / "updates" / (checkpoint + ".safetensors")
        data = path.read_bytes()
        if sha256(data).hexdigest() != checkpoint:
            raise ValueError(f"Changed generator update at {path}")
        writer = vla_generator.load(self.source)
        writer.load_state_dict({**writer.state_dict(), **load(data)}, strict=True)
        return writer

    def export(self, writer, requests):
        """Generate from text alone. Every layout loads the same saved policy bytes."""
        packed = vla_generator.generate(writer, list(requests.values()))
        folder = self.output / "policies"
        exports = {}
        for group, tensors in zip(requests, packed, strict=True):
            digest = _archive(folder, tensors)
            weights = load((folder / (digest + ".safetensors")).read_bytes())
            exports[group] = requests[group], digest, weights
        return exports

    def pair(self, name, incumbent, candidate, requests, split, start, count):
        """Freeze both sides before sampling a single table."""
        before = self.export(incumbent, requests)
        after = self.export(candidate, requests)
        return (
            self.measure(f"{name}/before", before, split, start, count),
            self.measure(f"{name}/after", after, split, start, count),
        )

    def measure(self, name, exports, split, start, count):
        """Resume only identical batches."""
        jobs, keys = [], []
        for group, (prompt, digest, weights) in exports.items():
            instruction = self.config["instructions"][group]
            for i in range(start, start + count):
                seed = (
                    box_task(split, i)["seed"] if group == "sort_boxes" else seed_for(group, split, i)
                )
                keys.append(
                    {
                        "group": group,
                        "split": split,
                        "index": i,
                        "seed": seed,
                        "system": self.config["system"],
                        "prompt": prompt,
                        "instruction": instruction,
                        "sha256": digest,
                    }
                )
                jobs.append((group, split, i, weights, instruction))
        rows = []
        for n in range(0, len(jobs), 16):
            path = self.output / name / f"{n:05d}.json"
            batch = keys[n : n + 16]
            if path.exists():
                records = json.loads(path.read_text())
            else:
                started = monotonic()
                results = vla_runtime.evaluate(jobs[n : n + 16], system=self.config["system"])
                records = [{**key, **res} for key, res in zip(batch, results, strict=True)]
                print(
                    name,
                    f"{n + len(batch)}/{len(jobs)}",
                    "batch seconds",
                    round(monotonic() - started, 2),
                    flush=True,
                )
            for key, row in zip(batch, records, strict=True):
                if any(row[k] != v for k, v in key.items()):
                    raise ValueError(f"Trial does not match frozen file, layout or wording in {path}")
                reward = row["reward"]
                if not math.isfinite(reward) or (reward <= 0 if row["success"] else reward >= 0):
                    raise ValueError(
                        "Expected finite positive successes and strictly negative failures"
                    )
            _write(path, records)
            rows.extend(records)
        return rows

    def guard(self, name, writer, *, larger=False):
        count = self.config["confirm"] if larger else self.config["guard"]
        start = START["guard"] + (self.config["guard"] if larger else 0)
        # The larger validation uses different wording and disjoint layouts.
        prompts = _requests(FAMILIES, "tune", int(larger))
        return self.measure(name, self.export(writer, prompts), "guard", start, count)

    def stage(self, writer, reference, sweep, stage, scale):
        groups = STAGES[stage]
        folder = f"sweep-{sweep + 1:03d}/group-{stage + 1}"
        rounds = self.config["rounds"]
        batch = self.config["batch"]
        candidate = writer
        decisions = []
        for j in range(rounds):
            step = (sweep * len(STAGES) + stage) * rounds + j
            start = START["train"] + step * batch
            seed = self.config["seed"] + step
            prompts = _requests(groups, "train", sweep * rounds + j)
            trial = vla_generator.propose(candidate, list(prompts.values()), seed, scale)
            pair = f"{folder}/round-{j + 1:03d}"
            before, after = self.pair(pair, candidate, trial, prompts, "train", start, batch)
            delta = compare(before, after)
            keep = not delta["losses"] and delta["gain"] > 0
            if keep:
                candidate = trial
            decision = {
                "seed": seed,
                "scale": scale,
                "prompts": prompts,
                "comparison": delta,
                "accepted": keep,
            }
            _write(self.output / pair / "decision.json", decision)
            decisions.append(keep)
            print(pair, "gain", delta["gain"], "accepted", keep, flush=True)

        # Run all sixteen again even if every proposal was rejected in training.
        guard = f"{folder}/guard"
        observed = self.guard(guard, candidate)
        review = _review(reference, observed)
        keep = any(decisions) and review["no_regressions"]
        result = {
            "groups": list(groups),
            "guard": guard,
            "rounds": decisions,
            "candidate": self.checkpoint(candidate),
            "comparison": review,
            "accepted": keep,
        }
        _write(self.output / folder / "decision.json", result)
        print(folder, "accepted", keep, "lost successes", review["losses"], flush=True)
        return result, (candidate, observed) if keep else (writer, reference)


def climb(
    source=ROOT / "supervised.pt",
    output=ROOT / "climb",
    *,
    rounds=12,
    batch=8,
    guard=16,
    confirm=64,
    seed=801745,
    scale=0.003,
    patience=3,
    min_gain=1e-6,
    max_sweeps=None,
    system=DEFAULT_SYSTEM,
):
    """Stop on a validation plateau. A sweep limit only pauses a resumable run."""
    if min(rounds, batch, guard, patience) < 1 or confirm <= guard:
        raise ValueError("Expected positive counts and a larger confirmation set")
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(min_gain) or min_gain < 0:
        raise ValueError("Expected positive proposal scale and nonnegative validation tolerance")
    torch.set_num_threads(1)
    config = {
        "source_sha256": _digest(source),
        "starts": START,
        "rounds": rounds,
        "batch": batch,
        "guard": guard,
        "confirm": confirm,
        "seed": seed,
        "scale": scale,
        "patience": patience,
        "min_gain": min_gain,
        "system": system,
        "instructions": {g: vla_language.commands(g)[0] for g in FAMILIES},
        "prompts": {
            s: {g: list(vla_language.prompts(g, s)) for g in FAMILIES} for s in ("train", "tune")
        },
    }
    if output.exists() and not (output / "config.json").exists() and any(output.iterdir()):
        raise ValueError("Choose a fresh VLA output folder")
    run = _Run(output, config, source)
    index = output / "history.json"
    history = (
        json.loads(index.read_text())
        if index.exists()
        else {"stages": [], "sweeps": [], "stalled": 0, "converged": False}
    )
    if history["converged"]:
        if _digest(output / "best.pt") != history["best_sha256"]:
            raise ValueError("Changed final generator")
        return history

    initial = {"checkpoint": None, "guard": "initial/guard", "confirm": "initial/confirm"}
    baseline = run.guard(initial["confirm"], run.initial, larger=True)
    selected = history["sweeps"][-1]["selected"] if history["sweeps"] else initial
    confirmed = (
        baseline
        if selected == initial
        else run.guard(selected["confirm"], run.restore(selected["checkpoint"]), larger=True)
    )
    partial_sweep = len(history["stages"]) > len(history["sweeps"]) * len(STAGES)
    current = history["stages"][-1]["selected"] if partial_sweep else selected
    writer = run.restore(current["checkpoint"])
    reference = run.guard(current["guard"], writer)

    while history["stalled"] < patience:
        sweep = len(history["sweeps"])
        if max_sweeps is not None and sweep >= max_sweeps:
            _write(index, history, replace=True)
            return history
        size = scale * 0.5 ** history["stalled"]
        completed = len(history["stages"]) - sweep * len(STAGES)
        for stage in range(completed, len(STAGES)):
            result, (writer, reference) = run.stage(writer, reference, sweep, stage, size)
            if result["accepted"]:
                current = {"checkpoint": result["candidate"], "guard": result["guard"]}
            history["stages"].append(dict(**result, selected=current))
            _write(index, history, replace=True)

        # The full sweep must survive a larger comparison against both the
        # previous retained generator and the original supervised checkpoint.
        folder = f"sweep-{sweep + 1:03d}"
        check = f"{folder}/confirm"
        observed = run.guard(check, writer, larger=True)
        prior, original = _review(confirmed, observed), _review(baseline, observed)
        improved = bool(prior["wins"]) or prior["gain"] > min_gain
        keep = improved and prior["no_regressions"] and original["no_regressions"]
        if keep:
            current = selected = {**current, "confirm": check}
            confirmed = observed
            history["stalled"] = 0
        else:
            current = selected
            writer = run.restore(selected["checkpoint"])
            reference = run.guard(selected["guard"], writer)
            history["stalled"] += 1
        result = {
            "accepted": keep,
            "selected": selected,
            "prior": prior,
            "original": original,
            "stalled": history["stalled"],
        }
        _write(output / folder / "decision.json", result)
        history["sweeps"].append(result)
        _write(index, history, replace=True)
        print(folder, "retained", keep, "stalled", history["stalled"], flush=True)

    best = output / "best.pt"
    vla_generator.save(writer, best)
    frozen = vla_generator.load(best)
    run.guard(selected["guard"], frozen)  # Verify regenerated policy hashes against the saved trials.
    history.update(converged=True, best_sha256=_digest(best))
    _write(index, history, replace=True)
    return history


def _individual_comparison(run, folder, start, count, trials, teachers, fit_report):
    """Test original policies once on exactly the same tables and live instructions."""
    from .vla_fit import verified_teachers

    _, _, hashes = verified_teachers(teachers)
    fit = json.loads(fit_report.read_text())
    if fit["sha256"] != run.config["source_sha256"] or fit["teachers"] != hashes:
        raise ValueError("Expected the original teachers used for this supervised generator")
    exports = {}
    for group in FAMILIES:
        data = (teachers / f"{group}.safetensors").read_bytes()
        if sha256(data).hexdigest() != hashes[group]:
            raise ValueError(f"Changed individual policy for {group}")
        exports[group] = (None, hashes[group], load(data))
    reference = run.measure(f"{folder}/individual", exports, "test", start, count)
    report = {"teachers": hashes, "results": {}}
    for name, pair in trials.items():
        # Only the generator has a capability prompt. The live instruction,
        # system prompt, layout, seed and order must still match exactly.
        report["results"][name] = {
            stage: _review(reference, [dict(row, prompt=None) for row in rows])
            for stage, rows in zip(("supervised", "hill_climbed"), pair, strict=True)
        }
    _write(run.output / folder / "individual-comparison.json", report)
    return report


def test(output=ROOT / "climb", *, count=64, offset=0, teachers=None,
         fit_report=ROOT / "supervised.json"):
    """Compare before and after on fresh layouts with familiar and unseen descriptions."""
    if count < 1 or offset < 0:
        raise ValueError("Expected a positive test count and nonnegative offset")
    torch.set_num_threads(1)
    history = json.loads((output / "history.json").read_text())
    if not history["converged"]:
        raise ValueError("Complete validation convergence before opening the test split")
    best = output / "best.pt"
    if _digest(best) != history["best_sha256"]:
        raise ValueError("Changed final generator")
    config = json.loads((output / "config.json").read_text())
    run = _Run(output, config)
    final = vla_generator.load(best)
    start = START["test"] + offset
    folder = f"test-{start}-{count}"
    report = {"source": config["source_sha256"], "final": history["best_sha256"], "results": {}}
    variants = [("train", 0), *(("test", i) for i in range(len(vla_language.prompts("ball", "test"))))]
    trials = {}
    for split, i in variants:
        name = "familiar" if split == "train" else f"unseen-{i + 1}"
        requests = _requests(FAMILIES, split, i)
        before, after = run.pair(f"{folder}/{name}", run.initial, final, requests, "test", start, count)
        if teachers is not None:
            trials[name] = before, after
        report["results"][name] = {
            "prompts": requests,
            "before_sha256": {r["group"]: r["sha256"] for r in before},
            "after_sha256": {r["group"]: r["sha256"] for r in after},
            "comparison": _review(before, after),
        }
        print(name, compare(before, after), flush=True)
    _write(output / folder / "report.json", report)
    if teachers is not None:
        _individual_comparison(run, folder, start, count, trials, teachers, fit_report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("climb")
    train.add_argument("--source", type=Path, default=ROOT / "supervised.pt")
    train.add_argument("--rounds", type=int, default=12)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--guard", type=int, default=16)
    train.add_argument("--confirm", type=int, default=64)
    train.add_argument("--seed", type=int, default=801745)
    train.add_argument("--scale", type=float, default=0.003)
    train.add_argument("--patience", type=int, default=3)
    train.add_argument("--min-gain", type=float, default=1e-6)
    train.add_argument("--max-sweeps", type=int)
    train.add_argument("--system", default=DEFAULT_SYSTEM)
    check = commands.add_parser("test")
    check.add_argument("--count", type=int, default=64)
    check.add_argument("--offset", type=int, default=0)
    check.add_argument("--teachers", type=Path, help="Compare the original broad policies after testing the generator")
    check.add_argument("--fit-report", type=Path, default=ROOT / "supervised.json")
    for command in (train, check):
        command.add_argument("--output", type=Path, default=ROOT / "climb")
    args = vars(parser.parse_args())
    action = args.pop("command")
    (climb if action == "climb" else test)(**args)
