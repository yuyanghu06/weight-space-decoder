"""Train a supervised or prior imitation generator on demonstrated actions and teacher weights."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
from random import Random
import time

import numpy as np
import torch

from .adapters import load_adapter
from .full_adapter import FullAdapterSwap
from .grasp_behavior import NOISE_DRAWS, NORMAL_CLOSE_FRAME, behavior_loss, load_batch
from .grasp_decode import GraspDecoder
from .grasp_recovery import RECOVERY_FRAME
from .multilayer_evaluate import observation_options, write_json
from .multilayer_generator import HEAD, digest, network_from_checkpoint, peak_memory, reuse_export
from .multilayer_reinforce import frozen_inputs, save_checkpoint, scheduled_index
from .multilayer_validation import Validation
from .policy import SO101Policy
from .study import rows
from .synthetic_baseline import ACTIONS_PER_VIEW
from .synthetic_fit import PROFILE_PATH
from .synthetic_scene import WRIST_FRAMES


def weight_loss(generated, teacher, variances, count):
    """Single-task contribution to the supervised generator's mean relative BA error."""
    losses = []
    for name, (a, b) in generated.items():
        if not variances[name]:
            continue
        ta, tb = teacher[name]
        tb = tb.to(b, non_blocking=True)
        if name == HEAD:
            # The teacher's action head can use a different factorization.
            error = (b @ a - tb @ ta.to(a, non_blocking=True)).square().sum()
        else:
            # The verified supervised basis and teachers share A exactly.
            # This computes ||(B-B_teacher)A||² without dense policy weights.
            delta = b - tb
            error = ((delta.T @ delta) * (a @ a.T)).sum()
        losses.append(error * (count / variances[name]))
    return torch.stack(losses).mean()


def anchor_batches(episode, batch, *, seed, noise_draws):
    """Train each full recorded plan, skipping the deliberate miss in a correction."""
    first = RECOVERY_FRAME if batch.recovery[0] else 0
    count = sum(frame >= first for frame in WRIST_FRAMES)
    anchors = load_batch(episode, seed=seed, actions_per_observation=ACTIONS_PER_VIEW,
                         view_count=count, noise_draws=noise_draws)
    if anchors.episode_seed != batch.episode_seed or anchors.recovery[0] != batch.recovery[0]:
        raise ValueError("Anchor and refreshed plans must come from the same recording")
    # Limit the number of simultaneous policy views to the original batch size.
    size = len(batch.rows)
    fields = ("states", "images", "targets", "noise", "rows", "recovery")
    return [replace(anchors, **{key: getattr(anchors, key)[i:i + size] for key in fields})
            for i in range(0, count, size)]


def paired_batch(episode, paths, *, seed, noise_draws=1):
    """Pair a recording with the largest change in demonstrated base angle at closure."""
    angles = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as demo:
            if ("recovery_frame" in demo or not demo["success"].item()
                    or not 0 < demo["seed"].item() < 9_000_000):
                raise ValueError(f"Paired reach requires ordinary successful training demonstrations: {path}")
            angles[path] = float(demo["targets_rad"][NORMAL_CLOSE_FRAME, 0])
    if episode not in angles or len(angles) < 2:
        raise ValueError("Paired reach requires at least two ordinary recordings per task")
    base = angles.pop(episode)
    other = min(angles, key=lambda path: (-abs(angles[path] - base), path.name))

    # Identical sampling seeds give the two different views the same noise for every draw.
    options = dict(seed=seed, actions_per_observation=ACTIONS_PER_VIEW, view_count=1,
                   grasp_views=True, noise_draws=noise_draws)
    first, second = load_batch(episode, **options), load_batch(other, **options)
    if first.episode_seed == second.episode_seed or torch.equal(first.images, second.images):
        raise ValueError("Paired reach requires distinct demonstration seeds and first wrist views")
    fields = ("states", "images", "targets", "noise", "rows", "recovery")
    batch = replace(first, **{key: torch.cat((getattr(first, key), getattr(second, key))) for key in fields})
    return batch, dict(paired_episode=other.name, paired_episode_sha256=digest(other),
                       paired_episode_seed=second.episode_seed)


def backward(scores, basis, teacher, variances, count, runner, task, batch, *,
             actions_per_observation, focus, behavior_weight, anchors=(), anchor_weight=0.,
             aligned_refresh=False, tasks_per_update=1, paired_reach_weight=0.):
    """Release both large loss graphs before the billion-parameter backward pass."""
    weights = weight_loss(basis(scores), teacher, variances, count)
    weight_grad, = torch.autograd.grad(weights, scores)
    options = {"aligned_refresh": True} if aligned_refresh else {}
    if paired_reach_weight:
        options["paired_reach_weight"] = paired_reach_weight
    actions = behavior_loss(scores, basis, runner, task, batch,
                            actions_per_observation=actions_per_observation, focus=focus, **options)
    action_grad, = torch.autograd.grad(actions, scores)
    refreshed = actions.detach()
    retained = refreshed.new_zeros(())
    if anchors:
        total = sum(len(part.rows) for part in anchors)
        for part in anchors:
            fraction = len(part.rows) / total
            loss = behavior_loss(scores, basis, runner, task, part,
                                 actions_per_observation=ACTIONS_PER_VIEW, focus=focus)
            grad, = torch.autograd.grad(loss, scores)
            retained.add_(loss.detach(), alpha=fraction)
            action_grad = action_grad + (anchor_weight * fraction) * grad
        actions = refreshed + anchor_weight * retained
    combined = weight_grad + behavior_weight * action_grad
    diagnostics = torch.stack((
        weights.detach(), actions.detach(), weight_grad.norm(), action_grad.norm(), combined.norm(),
        (weight_grad * action_grad).sum(), refreshed, retained,
    )).tolist()
    if not all(math.isfinite(value) for value in diagnostics):
        raise FloatingPointError("Nonfinite action or weight loss or gradient")
    # Scale only the gradient sent into the generator. Per-example losses
    # and score diagnostics retain their original units.
    scores.backward(combined if tasks_per_update == 1 else combined / tasks_per_update)
    weight, action, wn, an, _, dot, short_error, anchor_error = diagnostics
    # Both gradients are measured on the layer scores. Apply the actual
    # behavior scale to the ratio. Zero vectors have no defined direction.
    return dict(weight_loss=weight, action_mse_rad2=action, loss=weight + behavior_weight * action,
                refreshed_mse_rad2=short_error if anchors else None,
                anchor_mse_rad2=anchor_error if anchors else None,
                weight_score_grad_norm=wn, action_score_grad_norm=an,
                score_grad_cosine=max(-1., min(1., dot / (wn * an))) if wn and an else None,
                weighted_action_to_weight_grad_ratio=behavior_weight * an / wn if wn else None)


def demonstrations(original, grouped, normal_root, recovery_root):
    """Restrict sampling to admitted training tasks with available recordings."""
    families, recordings = [], {}
    for family, indices in grouped.items():
        eligible = []
        for index in indices:
            name = original[index]["id"]
            normal = sorted((normal_root / name).glob("*.npz"))
            corrections = sorted((recovery_root / name).glob("*.npz")) if recovery_root else []
            if not normal or (recovery_root and not corrections):
                continue
            eligible.append(index)
            recordings[index] = normal, corrections
        if not eligible:
            raise ValueError(f"No eligible training demonstrations for {family}")
        families.append(eligible)
    return families, recordings


def run(accepted, source, checkpoint, output, *, profile, scratch, device="cpu", normal_root=None,
        recovery_root=None, actions_per_observation=50, view_count=1, grasp_views=False, noise_draws=1,
        focus=2., behavior_weight=40., plan_retention=0., retain_gripper=False, anchor_weight=0.,
        aligned_refresh=False, tasks_per_update=1, paired_reach_weight=0.,
        lr=.00003, check_every=48, patience=3, deadline=None, seed=17):
    if type(tasks_per_update) is not int or tasks_per_update < 1 or check_every % tasks_per_update:
        raise ValueError("Use a positive tasks-per-update that evenly divides check-every")
    validation_options = observation_options(actions_per_observation, plan_retention, retain_gripper, aligned_refresh)
    if not math.isfinite(anchor_weight) or anchor_weight < 0 or (anchor_weight and actions_per_observation != 10):
        raise ValueError("Use a nonnegative anchor weight, enabled only with 10 actions per observation")
    if not math.isfinite(paired_reach_weight) or paired_reach_weight < 0:
        raise ValueError("Paired reach weight must be finite and nonnegative")
    if paired_reach_weight and (
        actions_per_observation != ACTIONS_PER_VIEW or view_count != 1 or not grasp_views or recovery_root is not None
    ):
        raise ValueError("Paired reach requires 50 actions, one grasp view and no recovery recordings")
    if noise_draws not in NOISE_DRAWS:
        raise ValueError("Choose 1, 2, 4 or 8 noise draws per view")
    if (min(view_count, check_every, patience) < 1
            or not all(math.isfinite(v) for v in (focus, behavior_weight, lr))
            or focus < 1 or min(behavior_weight, lr) <= 0):
        raise ValueError("Use positive training settings, focus >= 1 and a 10- or 50-action interval")
    report = output.with_suffix(".json")
    if (output.parent.resolve() != checkpoint.parent.resolve() or output.suffix != ".pt"
            or output.exists() or report.exists()):
        raise ValueError("Choose a new .pt file beside the input checkpoint and its space directory")
    if actions_per_observation == 10 and normal_root is None:
        raise ValueError("Pass --normal-root with wrist recordings every 10 actions")
    normal_root = normal_root or source / "episodes"
    tasks = source / "tasks.jsonl"
    capabilities, vectors = source / "capabilities.jsonl", source / "capabilities.pt"
    saved, schema, space, original, text, grouped, hashes = frozen_inputs(
        checkpoint, accepted, capabilities, vectors, tasks,
    )
    if saved.get("size") != "billion":
        raise ValueError("Start imitation from a supervised or imitation billion-parameter generator")
    parent_hash = digest(checkpoint)
    history = list(saved.get("behavior_history", []))
    if "behavior_step" in saved:
        if saved.get("behavior_config", {}).get("hashes") != hashes:
            raise ValueError("The previous imitation run used different teacher or description inputs")
        history.append(dict(sha256=parent_hash, step=saved["behavior_step"], config=saved["behavior_config"]))
    families, recordings = demonstrations(original, grouped, normal_root, recovery_root)
    if paired_reach_weight and any(len(normal) < 2 for normal, _ in recordings.values()):
        raise ValueError("Paired reach requires at least two ordinary recordings per task")
    teachers = {row["id"]: accepted.parent / row["adapter"] for row in rows(accepted)}
    config = dict(
        parent_sha256=parent_hash, parent_name=checkpoint.name, fresh_optimizer=True,
        hashes=hashes, profile_sha256=digest(profile), actions_per_observation=actions_per_observation,
        plan_retention=plan_retention, retain_gripper=retain_gripper, anchor_weight=anchor_weight,
        aligned_refresh=aligned_refresh, tasks_per_update=tasks_per_update,
        view_count=view_count, grasp_views=grasp_views, noise_draws=noise_draws,
        normal_root=str(normal_root), recovery_root=str(recovery_root) if recovery_root else None,
        eligible_ids=[original[i]["id"] for i in recordings], focus=focus, behavior_weight=behavior_weight,
        lr=lr, seed=seed, check_every=check_every, patience=patience, min_gain=.01,
    )
    if paired_reach_weight:
        config["paired_reach_weight"] = paired_reach_weight
    torch.manual_seed(seed)
    device = torch.device(device)
    validator = Validation(tasks, capabilities, vectors, profile, device, scratch, **validation_options)
    runner = SO101Policy(validator.profile, device=str(device), num_steps=1)
    runner.policy.eval().requires_grad_(False)
    swap = FullAdapterSwap(runner.policy)
    model = network_from_checkpoint(saved, device).train()
    del saved["state"]
    basis = GraspDecoder(schema, space, device=device)
    compact = [p for name, p in model.named_parameters() if not name.startswith("conditioner.")]
    optimizers = [
        torch.optim.Adafactor(model.conditioner.parameters(), lr=lr, foreach=False, eps=(1e-16, 1e-3)),
        torch.optim.AdamW(compact, lr=lr, weight_decay=0),
    ]
    summary = dict(stage="imitation", **config, behavior_history=history,
                   checks=[], steps=[], optimizer_updates=0, best_step=None, stop_reason=None)
    best = None
    stale = 0
    visits = Counter()
    step = 0

    while True:
        if step % check_every == 0 and (deadline is None or time.time() < deadline):
            trial = validator.evaluate(model, schema, space, runner=runner, swap=swap)
            successes, reward = trial["successes"], trial["mean_reward"]
            if trial["trials"] != 18 or not 0 <= successes <= 18 or not math.isfinite(reward):
                raise ValueError("Expected all 18 paired validation trials with finite reward")
            improved = best is None or successes > best[0] or (
                successes == best[0] and reward >= best[1] + config["min_gain"]
            )
            if improved:
                if step:
                    save_checkpoint(output, dict(
                        saved, state=model.state_dict(), behavior_step=step, behavior_config=config,
                        behavior_history=history,
                    ))
                else:
                    reuse_export(checkpoint, output)
                best = successes, reward
                stale = 0
                summary["best_step"] = step
            else:
                stale += 1
            check = dict(trial, step=step, optimizer_updates=summary["optimizer_updates"], improved=improved, stale=stale,
                         peak_memory_bytes=peak_memory(device))
            if step:
                recent = summary["steps"][-check_every:]
                for key in ("weight_loss", "action_mse_rad2", "refreshed_mse_rad2", "anchor_mse_rad2",
                            "loss", "weight_score_grad_norm",
                            "action_score_grad_norm", "score_grad_cosine", "weighted_action_to_weight_grad_ratio"):
                    values = [r[key] for r in recent if r[key] is not None]
                    check[key] = math.fsum(values) / len(values) if values else None
            summary["checks"].append(check)
            if stale >= patience:
                summary["stop_reason"] = "plateau"
            write_json(report, summary)
            print(json.dumps({k: v for k, v in check.items() if k != "records"}), flush=True)
            if summary["stop_reason"]:
                return summary
        if deadline is not None and time.time() >= deadline:
            if step % tasks_per_update:
                summary["discarded_examples"] = step % tasks_per_update
                model.zero_grad(set_to_none=True)
            summary["stop_reason"] = "budget"
            write_json(report, summary)
            return summary

        step += 1
        index = scheduled_index(families, step, seed)
        task = original[index]
        name = task["id"]
        normal, corrections = recordings[index]
        # Stagger the first corrections, then alternate for each setting.
        correction = bool(corrections) and (visits[index] + index + seed) % 2 == 1
        visits[index] += 1
        episode = Random(seed + step).choice(corrections if correction else normal)
        pair_info = {}
        if paired_reach_weight:
            batch, pair_info = paired_batch(episode, normal, seed=seed + step, noise_draws=noise_draws)
        else:
            batch = load_batch(episode, seed=seed + step, actions_per_observation=actions_per_observation,
                               view_count=view_count, grasp_views=grasp_views, noise_draws=noise_draws)
        if bool(batch.recovery[0]) != correction:
            raise ValueError(f"Normal and recovery recordings were mixed up: {episode}")
        anchors = anchor_batches(episode, batch, seed=seed + step, noise_draws=noise_draws) if anchor_weight else []
        scores = model.decode_plan(model(text[index].to(device) * math.sqrt(text.size(1))))
        metrics = backward(
            scores, basis, load_adapter(teachers[name], schema), saved["layer_training_variance"],
            len(teachers), runner, task, batch, actions_per_observation=actions_per_observation,
            focus=focus, behavior_weight=behavior_weight, anchors=anchors, anchor_weight=anchor_weight,
            aligned_refresh=aligned_refresh, tasks_per_update=tasks_per_update, paired_reach_weight=paired_reach_weight,
        )
        del scores
        if step % tasks_per_update == 0:
            torch.nn.utils.clip_grad_norm_(compact, 1., error_if_nonfinite=True)
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            summary["optimizer_updates"] += 1
        summary["steps"].append(dict(
            step=step, id=name, episode=episode.name, episode_sha256=digest(episode),
            episode_seed=batch.episode_seed, recovery=correction, rows=batch.rows.tolist(),
            anchor_rows=[row for part in anchors for row in part.rows.tolist()], **pair_info, **metrics,
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "source", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--normal-root", type=Path)
    parser.add_argument("--recovery-root", type=Path)
    parser.add_argument("--actions-per-observation", type=int, choices=(10, 50), default=50)
    parser.add_argument("--aligned-refresh", action="store_true",
                        help="Train and validate 10-action updates at their offset in each 50-action plan")
    parser.add_argument("--plan-retention", type=float, default=0.,
                        help="Fraction of the original 50-action plan used in 10-action validation")
    parser.add_argument("--retain-gripper", action="store_true",
                        help="Follow the original gripper plan in 10-action validation")
    parser.add_argument("--anchor-weight", type=float, default=0.,
                        help="Add this times the mean full-plan error to the 10-action training loss")
    parser.add_argument("--view-count", type=int, default=1)
    parser.add_argument("--grasp-views", action="store_true",
                        help="Include the camera view used for jaw closure in every batch")
    parser.add_argument("--noise-draws", type=int, choices=NOISE_DRAWS, default=1,
                        help="Average this many action predictions per camera view before measuring error")
    parser.add_argument("--focus", type=float, default=2.)
    parser.add_argument("--behavior-weight", type=float, default=40.)
    parser.add_argument("--paired-reach-weight", type=float, default=0.,
                        help="Add this times the error in how the arm reach changes between two first wrist views")
    parser.add_argument("--tasks-per-update", type=int, default=1,
                        help="Average gradients over this many successive examples before each optimizer update")
    parser.add_argument("--lr", type=float, default=.00003)
    parser.add_argument("--check-every", type=int, default=48,
                        help="Validate after this many examples, a multiple of tasks per update")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--deadline", type=float, help="Stop training by this Unix time")
    parser.add_argument("--seed", type=int, default=17)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
