"""Tune the hybrid planner's last projection using paired SO-101 simulation rewards."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import torch

from .hybrid_generator import load_generator, save_generator
from .hybrid_text import WIDTH
from .movement_reward import _scores, _trials, _validate, calibrate, paired_loss


def _inputs(root):
    cache = torch.load(root / "hybrid/text.pt", map_location="cpu", weights_only=True)
    seen_ids, seen_texts = set(), set()
    tables = []
    for split in ("fit", "tune"):
        table = torch.load(root / f"weightgen/data/{split}.pt", map_location="cpu", weights_only=True)
        if not table["ids"]:
            raise ValueError(f"Empty {split} split")
        for name, text, task in zip(table["ids"], table["texts"], table["tasks"], strict=True):
            if (name in seen_ids or text in seen_texts
                    or name != task["id"] or text != task["capability_description"]):
                raise ValueError("Expected matching, disjoint fit and tune tasks and descriptions")
            seen_ids.add(name)
            seen_texts.add(text)
        text = torch.stack([cache[phrase] for phrase in table["texts"]])
        if text.shape != (len(table["ids"]), WIDTH) or text.dtype != torch.float32 or not text.isfinite().all():
            raise ValueError("Expected one finite MiniLM vector per description")
        tables.append(dict(tasks=table["tasks"], embeddings=text, x=table["x"][:, :2]))
    return tables


def _update(model, optimizer, fit, indices, seed, reference, sigma, rng):
    # Keep the eight diffusion steps differentiable. Only their shared output
    # projection changes. Neither the recurrent decoder nor physics needs a graph.
    mean = model.encode(fit["embeddings"][indices])
    noise = torch.randn(mean.shape, generator=rng)
    with torch.no_grad():
        offsets = sigma * noise
        plans = torch.stack((mean + offsets, mean - offsets), dim=1)
        weights = model.decode(plans.flatten(0, 1)).unflatten(0, (len(indices), 2))
        pairs = [_trials(fit["tasks"][i], seed + j, weights[j]) for j, i in enumerate(indices)]
        rewards = torch.tensor([[r["reward"] for r in p["results"]] for p in pairs])

    anchor = .5 * ((mean - reference[indices]) / sigma).square().sum(1).mean()
    loss = paired_loss(mean, noise, sigma, rewards) + .02 * anchor
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.planner.out[-1].parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return pairs


def train(checkpoint, output, *, root=Path(".runs"), patience=5, fit_size=12, lr=1e-5, seed=17):
    if min(patience, fit_size) < 1 or seed < 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected positive patience, fit size and learning rate, and nonnegative seed")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "report.json", "rollouts.jsonl"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    fit, tune = _inputs(root)
    rng = torch.Generator().manual_seed(seed)
    model = load_generator(checkpoint).eval().requires_grad_(False)
    head = model.planner.out[-1].requires_grad_(True)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    original = deepcopy(head.state_dict())
    with torch.no_grad():
        reference = model.encode(fit["embeddings"])
    sigma, exploration = calibrate(model, reference, fit["x"], rng, pan_rms=.02)
    # Validation reuses one fixed start for each tune task. Training uses fresh
    # seeds outside the demonstration, benchmark and validation ranges.
    starts = [(i, 410_000_000 + seed + i) for i in range(len(tune["tasks"]))]
    step = stale = fit_trials = 0
    order = []
    best_score = reset_score = (-1, -math.inf)
    with (output / "rollouts.jsonl").open("x") as log:
        while stale < patience:
            pairs = []
            if step:
                if not order:
                    order = torch.randperm(len(fit["tasks"]), generator=rng).tolist()
                indices, order = order[:fit_size], order[fit_size:]
                first_seed = 420_000_000 + seed + fit_trials // 2
                pairs = _update(model, optimizer, fit, indices, first_seed, reference, sigma, rng)
                fit_trials += 2 * len(pairs)
            validation = _validate(model, tune, starts)
            result = dict(step=step, **_scores(validation))
            if step == 0:
                baseline = result
            score = (result["successes"], result["mean_reward"])
            if score > best_score:
                # Copy only the trainable projection. Save the large model once.
                best_state = deepcopy(head.state_dict())
                best_score, best = score, result
            if score[0] > reset_score[0] or (score[0] == reset_score[0] and score[1] >= reset_score[1] + 1e-4):
                reset_score, stale = score, 0
            else:
                stale += 1
            record = dict(**result, best_step=best["step"], stale=stale, fit=_scores(pairs) if pairs else None)
            print(json.dumps(dict(**record, pairs=pairs, validation=validation), allow_nan=False),
                  file=log, flush=True)
            print(json.dumps(record), flush=True)
            step += 1

    head.load_state_dict(best_state)
    save_generator(model, output / "best.pt")
    changes = torch.cat([(v - original[k]).flatten() for k, v in best_state.items()])
    report = dict(checkpoint=str(checkpoint), baseline=baseline, best=best, last=result,
                  steps=result["step"], stop="tune_plateau", fit_trials=fit_trials,
                  trainable="planner.out[-1]", trainable_parameters=changes.numel(),
                  changed_parameters=int(changes.count_nonzero()),
                  projection_rms_change=float(changes.square().mean().sqrt()),
                  settings=dict(lr=lr, seed=seed, patience=patience, fit_size=fit_size,
                                tune_size=len(starts), frames=150),
                  exploration=exploration)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--fit-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=17)
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))
