"""Fine-tune the text encoder with paired rewards from generated SO-101 policies."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from .generated_movement import PICKUP_FRAMES, predict
from .movement_generator import load_generator, save_generator
from .movement_trials import evaluate_group


def _inputs(root):
    vectors = torch.load(root / "text/embeddings.pt", map_location="cpu", weights_only=True)
    seen_ids, seen_texts = set(), set()
    tables = []
    for split in ("fit", "tune"):
        data = torch.load(root / f"data/{split}.pt", map_location="cpu", weights_only=True)
        if not data["ids"]:
            raise ValueError(f"Empty {split} set")
        for name, text, task in zip(data["ids"], data["texts"], data["tasks"], strict=True):
            if (task["id"] != name or task["capability_description"] != text
                    or name in seen_ids or text in seen_texts):
                raise ValueError("Expected matching, disjoint fit and tune tasks and descriptions")
            seen_ids.add(name)
            seen_texts.add(text)
        data["embeddings"] = torch.stack([vectors[text] for text in data["texts"]])
        tables.append(data)
    return tables


def paired_loss(mean, noise, sigma, rewards):
    """Negative REINFORCE gradient, averaging the two opposite Gaussian draws.

    For z = mean ± sigma * noise, d log p(z) / d mean = ± noise / sigma.
    The evaluator cannot backpropagate through physics. Treat the sampled
    offsets and observed rewards as fixed, propagating only to the mean.
    """
    advantage = (rewards[:, 0] - rewards[:, 1]) / 2
    direction = advantage[:, None] * noise / sigma
    return -(mean * direction.detach()).sum(dim=-1).mean()


@torch.no_grad()
def calibrate(model, reference, x, rng, pan_rms):
    """Measure exploration in radians on fit observations, without scoring tune tasks."""
    scale = reference.std(dim=0, correction=0)
    scale = scale.clamp_min(max(.1 * scale.mean().item(), 1e-5))
    noise = torch.randn(reference.shape, generator=rng)
    views = x[:, :2]
    base = predict(model.decode(reference), views)
    fraction = .03
    for _ in range(3):
        sigma = scale * fraction
        delta = predict(model.decode(reference + noise * sigma), views) - base
        if not delta.isfinite().all():
            raise ValueError("Nonfinite commands during exploration calibration")
        pan = delta[:, :, -1, 0].square().mean().sqrt().item()
        pickup = delta[:, :, :PICKUP_FRAMES].square().mean().sqrt().item()
        # Protect the grasp while varying the rest of the movement. The signed
        # direction always comes from the network, never from a task label.
        factor = min(pan_rms / max(pan, 1e-9), .004 / max(pickup, 1e-9))
        fraction = min(.25, fraction * factor)
    return sigma, dict(pan_rms_rad=pan, pickup_rms_rad=pickup, sigma=sigma.tolist())


def _trials(task, seed, flats):
    results = evaluate_group(task, seed, flats, frames=150)
    if len(results) != len(flats):
        raise ValueError("Missing simulation result")
    rows = []
    for result in results:
        reward, success = float(result["reward"]), bool(result["success"])
        if not math.isfinite(reward) or (reward <= 0 if success else reward >= 0):
            raise ValueError("Each success must earn a positive reward and each failure a penalty")
        rows.append(dict(success=success, reward=reward))
    return dict(id=task["id"], seed=seed, results=rows)


def _scores(trials):
    rows = [r for trial in trials for r in trial["results"]]
    return dict(successes=sum(row["success"] for row in rows), attempts=len(rows),
                mean_reward=sum(row["reward"] for row in rows) / len(rows))


@torch.no_grad()
def _validate(model, tune, starts):
    flats = model(tune["embeddings"][[i for i, _ in starts]])
    return [_trials(tune["tasks"][i], seed, flat[None])
            for (i, seed), flat in zip(starts, flats, strict=True)]


def _update(model, optimizer, fit, indices, seed, reference, sigma, rng):
    means = model.encode(fit["embeddings"])
    batch = means[indices]
    noise = torch.randn(batch.shape, generator=rng)
    with torch.no_grad():
        offsets = noise * sigma
        pair = torch.stack((batch + offsets, batch - offsets), dim=1)
        weights = model.decode(pair.flatten(0, 1)).unflatten(0, (len(indices), 2))
        trials = [_trials(fit["tasks"][i], seed + j, candidate)
                  for j, (i, candidate) in enumerate(zip(indices, weights, strict=True))]
        rewards = torch.tensor([[r["reward"] for r in t["results"]] for t in trials])

    # Penalize drift from the supervised distribution across *all* fit texts.
    # Only encode() receives a gradient. The full-weight decoder stays intact.
    anchor = .5 * ((means - reference) / sigma).square().sum(dim=1).mean()
    loss = paired_loss(batch, noise, sigma, rewards) + .02 * anchor
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return trials


def train(dataroot, checkpoint, output, *, fit_size=12, tune_size=24, patience=5,
          lr=5e-5, pan_rms=.02, seed=17):
    if (min(fit_size, tune_size, patience) < 1 or seed < 0
            or not all(math.isfinite(v) and v > 0 for v in (lr, pan_rms))):
        raise ValueError("Expected positive sizes, patience, learning rate and pan RMS")
    fit, tune = _inputs(dataroot)
    rng = torch.Generator().manual_seed(seed)
    model = load_generator(checkpoint).eval()
    optimizer = torch.optim.Adam(model.encoder.parameters(), lr=lr)
    with torch.no_grad():
        reference = model.encode(fit["embeddings"])
        base = model.decode(reference)
    sigma, exploration = calibrate(model, reference, fit["x"], rng, pan_rms)
    # Demonstrations use seeds below nine million. Use separate fresh ranges
    # for the fixed validation starts and the stream of training starts.
    idx = torch.randperm(len(tune["ids"]), generator=rng)[:tune_size].tolist()
    starts = [(i, 180_000_000 + seed + i) for i in idx]
    next_seed = 190_000_000 + seed
    output.mkdir(parents=True, exist_ok=True)
    best_path = output / "best.pt"
    if best_path.exists():
        raise FileExistsError(best_path)
    step = stale = 0
    order = []
    best = None
    with (output / "history.jsonl").open("x") as history:
        while stale < patience:
            pairs = []
            if step:
                if not order:
                    order = torch.randperm(len(fit["ids"]), generator=rng).tolist()
                indices, order = order[:fit_size], order[fit_size:]
                pairs = _update(model, optimizer, fit, indices, next_seed, reference, sigma, rng)
                next_seed += len(indices)
            validation = _validate(model, tune, starts)
            scores = _scores(validation)
            with torch.no_grad():
                drift = model(fit["embeddings"]) - base
            result = dict(step=step, **scores, weight_rms_change=drift.square().mean().sqrt().item(),
                          changed_policy_values=int(drift.count_nonzero()))
            if not step:
                baseline = result
            rank = (scores["successes"], scores["mean_reward"])
            if best is None or rank > best_rank:
                save_generator(model, output / "candidate.pt")
                (output / "candidate.pt").replace(best_path)
                best, best_rank = result, rank
            # Save even the smallest improvement, but only reset patience on
            # another success or a meaningful increase at equal success count.
            if not step or rank[0] > marker[0] or (rank[0] == marker[0] and rank[1] >= marker[1] + 1e-4):
                marker, stale = rank, 0
            else:
                stale += 1
            record = dict(**result, best_step=best["step"], stale=stale,
                          fit=_scores(pairs) if pairs else None)
            print(json.dumps(dict(**record, pairs=pairs, validation=validation), allow_nan=False),
                  file=history, flush=True)
            print(json.dumps(record), flush=True)
            step += 1

    summary = dict(checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                   best_sha256=sha256(best_path.read_bytes()).hexdigest(),
                   settings=dict(lr=lr, pan_rms=pan_rms, seed=seed, patience=patience,
                                 fit_size=fit_size, tune_size=len(starts)),
                   exploration=exploration, steps=result["step"], stop="tune_plateau",
                   fit_trials=2 * (next_seed - 190_000_000 - seed),
                   baseline=baseline, best=best, last=result)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-size", type=int, default=12)
    parser.add_argument("--tune-size", type=int, default=24)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--pan-rms", type=float, default=.02)
    parser.add_argument("--seed", type=int, default=17)
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))
