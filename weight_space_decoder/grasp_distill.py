"""Fit a compact decoder to verified per-task action-optimized scores.

Paired training probes determine the score targets. Independent validation
rollouts still determine which checkpoint to keep.
"""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .multilayer_evaluate import record_matches, safe_name, write_json
from .multilayer_generator import digest, network_from_checkpoint
from .multilayer_reinforce import frozen_inputs, save_checkpoint
from .multilayer_validation import Validation

MIN_GAIN = .01
TRIALS = 18


def probe_outcomes(probe, report, names, admitted, original):
    """Validate the paired training rollouts before choosing imitation targets."""
    starts, stride, base = report["starts"], report["seed_stride"], report["seed_base"]
    if type(starts) is not int or not 1 <= starts <= stride:
        raise ValueError("Invalid paired start count in grasp probe")
    methods = ("generated", "optimized")
    by_task = {(name, method): [] for name in names for method in methods}
    for row in report["trials"]:
        key = (row["id"], row["method"])
        if key not in by_task:
            raise ValueError("Unexpected task or method in grasp probe trials")
        by_task[key].append(row)

    outcomes = {}
    cadence = report["actions_per_observation"]
    for name in names:
        task = original[admitted[name]]
        first_seed = base + admitted[name] * stride
        seeds = list(range(first_seed, first_seed + starts))
        evidence = {}
        for method in methods:
            trials = by_task[name, method]
            if [trial["seed"] for trial in trials] != seeds:
                raise ValueError(f"Wrong number or order of paired probe starts for {name}/{method}")
            relative = f"traces/{cadence}/{method}/{name}.json"
            path = probe / relative
            checksum = digest(path)
            if any(
                trial["trace"] != relative or trial["trace_sha256"] != checksum
                or trial["actions_per_observation"] != cadence or trial["group"] != task["group"]
                for trial in trials
            ):
                raise ValueError(f"Probe trial or trace checksum differs for {name}/{method}")
            trace = json.loads(path.read_text())
            records = trace["records"]
            if (trace["task"] != task or task["split"] != "train"
                    or trace["actions_per_observation"] != cadence or trace["seeds"] != seeds
                    or not record_matches(records, seeds)):
                raise ValueError(f"Invalid verified training trace for {name}/{method}")
            if any(
                type(trial["success"]) is not bool or trial["success"] != record["metrics"]["success"]
                or trial["adapter_sha256"] != trace["adapter_sha256"]
                for trial, record in zip(trials, records, strict=True)
            ):
                raise ValueError(f"Probe outcomes differ from recorded physics for {name}/{method}")
            evidence[method] = {
                "successes": sum(trial["success"] for trial in trials),
                "trace_sha256": checksum,
                "layouts": [(r["initial_rad"], r["object_xyz"][0], r["metrics"]["goal_xy_m"])
                            for r in records],
            }
        generated, optimized = (evidence[method] for method in methods)
        if generated.pop("layouts") != optimized.pop("layouts"):
            raise ValueError(f"Probe methods used different starting layouts for {name}")
        entry = report["training"][name]
        before, after = entry["before_mse_rad2"], entry["after_mse_rad2"]
        if not all(math.isfinite(v) and v >= 0 for v in (before, after)):
            raise ValueError(f"Invalid recorded movement error for {name}")
        accept = after < before and optimized["successes"] >= generated["successes"]
        outcomes[name] = dict(
            use_optimized=accept, before_mse_rad2=before, after_mse_rad2=after,
            starts=starts, generated=generated, optimized=optimized,
        )
    return outcomes


def load_probe(probe, parent_sha, hashes, profile_sha, admitted, original, shape):
    """Read only the verified tensor files for every selected training task."""
    report_path = probe / "summary.json"
    report = json.loads(report_path.read_text())
    expected = dict(hashes, checkpoint=parent_sha, profile=profile_sha)
    if report["split"] != "train" or any(report["hashes"].get(k) != v for k, v in expected.items()):
        raise ValueError("Probe does not match the training checkpoint, manifests and profile")
    names = report["selected_ids"]
    if (
        not names or len(set(names)) != len(names) or set(names) != report["training"].keys()
        or any(not safe_name(name) or name not in admitted for name in names)
    ):
        raise ValueError("Probe must contain one result per selected admitted training task")
    pairs, checksums = [], {}
    for name in names:
        path = probe / f"{name}.pt"
        checksum = digest(path)
        if checksum != report["training"][name]["scores_sha256"]:
            raise ValueError(f"Probe score checksum differs for {name}")
        pair = torch.load(path, map_location="cpu", weights_only=True)
        if pair.keys() != {"generated", "optimized"} or any(
            not isinstance(tensor, torch.Tensor) or tensor.shape != shape
            or not tensor.is_floating_point() or not tensor.isfinite().all()
            for tensor in pair.values()
        ):
            raise ValueError(f"Invalid probe coordinates for {name}")
        pairs.append(pair)
        checksums[name] = checksum
    outcomes = probe_outcomes(probe, report, names, admitted, original)
    return names, pairs, checksums, outcomes, digest(report_path), report["actions_per_observation"]


def trainable_decoder(model):
    """Use the existing decoder, projection and score writers as the only parameters."""
    model.eval().requires_grad_(False)
    prefixes = ("plan_projection.", "decoder.", "score_weight", "score_bias")
    parameters = [p.requires_grad_(True) for name, p in model.named_parameters()
                  if name.startswith(prefixes)]
    if not parameters:
        raise ValueError("Checkpoint has no compact decoder parameters")
    return parameters


def score_loss(model, plans, targets, batch_size, *, scale=0.):
    """Compute the mean across all examples, releasing each batch's activations."""
    if len(plans) == 0:
        return 0.
    values = []
    for plan, target in zip(plans.split(batch_size), targets.split(batch_size), strict=True):
        loss = F.mse_loss(model.decode_plan(plan), target)
        fraction = len(plan) / len(plans)
        if scale:
            (scale * fraction * loss).backward()
        values.append(fraction * loss.detach())
    return torch.stack(values).sum().item()


def run(accepted, source, checkpoint, probe, output, *, profile, scratch, device="cpu",
        deadline=None, regularizer=.1, lr=.001, batch_size=16, check_every=25, patience=3):
    """Distill measured improvements and select by the paired validation simulator."""
    if (min(batch_size, check_every, patience) < 1 or not math.isfinite(lr) or lr <= 0
            or not math.isfinite(regularizer) or regularizer < 0
            or deadline is not None and not math.isfinite(deadline)):
        raise ValueError("Choose positive learning rate and intervals, and a nonnegative regularizer")
    report_path = output.with_suffix(".json")
    if (output.suffix != ".pt" or output.parent.resolve() != checkpoint.parent.resolve()
            or output.exists() or report_path.exists()):
        raise ValueError("Choose a new .pt file beside the parent checkpoint and its space directory")
    if deadline is not None and time.time() >= deadline:
        raise ValueError("Distillation deadline has already passed; no validation or checkpoint was produced")

    tasks = source / "tasks.jsonl"
    capabilities, vectors = source / "capabilities.jsonl", source / "capabilities.pt"
    saved, schema, space, original, text, grouped, hashes = frozen_inputs(
        checkpoint, accepted, capabilities, vectors, tasks,
    )
    if saved.get("size") != "billion" or "behavior_step" in saved:
        raise ValueError("Use the billion generator that produced the grasp probe")
    admitted = {original[i]["id"]: i for indices in grouped.values() for i in indices}
    parent_sha, profile_sha = digest(checkpoint), digest(profile)
    names, pairs, checksums, outcomes, probe_sha, cadence = load_probe(
        probe, parent_sha, hashes, profile_sha, admitted, original,
        (len(schema.layers), saved["output_width"]),
    )
    optimized_ids = [name for name in names if outcomes[name]["use_optimized"]]
    retained = [name for name in saved["train_ids"] if name not in checksums]
    config = dict(
        parent_sha256=parent_sha, probe_sha256=probe_sha, score_sha256=checksums, hashes=hashes,
        profile_sha256=profile_sha, selected_ids=names, optimized_target_ids=optimized_ids,
        original_target_ids=[name for name in names if not outcomes[name]["use_optimized"]],
        target_evidence=outcomes, retention_ids=retained, regularizer=regularizer,
        lr=lr, batch_size=batch_size, check_every=check_every, patience=patience,
        min_gain=MIN_GAIN, actions_per_observation=cadence,
    )
    summary = dict(stage="distillation", **config, best_step=None, checks=[], stop_reason=None)
    print(json.dumps({
        "stage": "training_targets", "optimized_target_ids": optimized_ids,
        "original_target_ids": config["original_target_ids"],
    }), flush=True)
    if deadline is not None and time.time() >= deadline:
        return budget_stop(summary, report_path)
    model = network_from_checkpoint(saved, device)
    del saved["state"]
    parameters = trainable_decoder(model)
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0)
    prompts = text[[admitted[name] for name in names + retained]].to(device) * math.sqrt(saved["text_width"])
    with torch.no_grad():
        plans = torch.cat([model(batch) for batch in prompts.split(batch_size)])
        baseline = torch.cat([model.decode_plan(batch) for batch in plans.split(batch_size)])
    for name, pair, regenerated in zip(names, pairs, baseline[:len(names)], strict=True):
        if not torch.allclose(regenerated, pair["generated"].to(regenerated), rtol=5e-4, atol=1e-4):
            raise ValueError(f"Could not reproduce the parent coordinates for {name}")
    wanted = torch.stack([
        pair["optimized" if outcomes[name]["use_optimized"] else "generated"]
        for name, pair in zip(names, pairs, strict=True)
    ]).to(baseline)
    selected, other = plans.split((len(names), len(retained)))
    keep = baseline[len(names):]
    if deadline is not None and time.time() >= deadline:
        return budget_stop(summary, report_path)
    validator = Validation(tasks, capabilities, vectors, profile, device, scratch,
                           actions_per_observation=cadence)
    best = None
    stale = 0
    step = 0
    while deadline is None or time.time() < deadline:
        if step % check_every == 0:
            with torch.no_grad():
                target_mse = score_loss(model, selected, wanted, batch_size)
                retention_mse = score_loss(model, other, keep, batch_size)
            trial = validator.evaluate(model, schema, space)
            successes, score = trial["successes"], trial["mean_reward"]
            if (trial["trials"] != TRIALS or not 0 <= successes <= TRIALS
                    or not all(math.isfinite(v) for v in (score, target_mse, retention_mse))):
                raise ValueError("Expected 18 paired validation trials and finite losses")
            improved = best is None or successes > best[0] or (
                successes == best[0] and score >= best[1] + MIN_GAIN
            )
            if improved:
                save_checkpoint(output, dict(saved, state=model.state_dict(),
                                             distill_config=config, distill_step=step))
                best = successes, score
                summary["best_step"] = step
                stale = 0
            else:
                stale += 1
            check = dict(trial, step=step, target_score_mse=target_mse, retention_score_mse=retention_mse,
                         improved=improved, stale=stale)
            summary["checks"].append(check)
            print(json.dumps({k: v for k, v in check.items() if k != "records"}, allow_nan=False), flush=True)
            if not optimized_ids:
                summary["stop_reason"] = "no_qualifying_corrections"
            elif stale >= patience:
                summary["stop_reason"] = "plateau"
            write_json(report_path, summary)
            if summary["stop_reason"]:
                return summary
        if deadline is not None and time.time() >= deadline:
            break
        optimizer.zero_grad(set_to_none=True)
        score_loss(model, selected, wanted, batch_size, scale=1.)
        if regularizer:
            score_loss(model, other, keep, batch_size, scale=regularizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        step += 1
    return budget_stop(summary, report_path)


def budget_stop(summary, report_path):
    summary["stop_reason"] = "budget"
    if summary["best_step"] is None:
        summary["message"] = "Deadline reached before the first validation. No checkpoint was produced."
        print(summary["message"], flush=True)
    write_json(report_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "source", "checkpoint", "probe", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--deadline", type=float, help="Unix time after which no update or check starts")
    parser.add_argument("--regularizer", type=float, default=.1)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--check-every", type=int, default=25)
    parser.add_argument("--patience", type=int, default=3)
    torch.set_num_threads(3)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
