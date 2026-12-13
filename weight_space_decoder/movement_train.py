"""Train a text-to-weights network on complete SO-101 movement specialists."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import torch

from .generated_movement import TAIL, flatten, load_policy, predict, unpack
from .movement_generator import LATENT, MovementGenerator, save_generator

STAGES = ("weight", "action")
# The last two fields in the specialist layout are the intercept and matrix.
TRANSFER_VALUES = (1 + 10) * TAIL
COEFFICIENTS = 10 * TAIL


def inputs(root, augment=False):
    train, tune = (torch.load(root / "data" / f"{s}.pt", weights_only=True)
                   for s in ("fit", "tune"))
    text = torch.load(root / "text/embeddings.pt", weights_only=True)
    for data, count in [(train, 144), (tune, 24)]:
        if len(set(data["ids"])) != count or data["y"].shape != (count, 50, 150, 6):
            raise ValueError("Expected the original complete training and tuning splits")
        data["embedding"] = torch.stack([text[t] for t in data["texts"]])
    for k in ("texts", "ids"):
        if set(train[k]) & set(tune[k]):
            raise ValueError("Overlapping training and tuning tasks")
    if augment:
        extra = torch.load(root / "text/augmented.pt", weights_only=True)
        if extra["ids"] != train["ids"] or extra["embeddings"].shape != (144, 8, 768):
            raise ValueError("Prompt variations must follow fit order")
        train["variations"] = torch.cat((train["embedding"][:, None], extra["embeddings"]), 1)
    files = [root / "teachers" / f"{name}.safetensors" for name in train["ids"]]
    train["weights"] = torch.stack([load_policy(p) for p in files])
    train["digests"] = {p.stem: sha256(p.read_bytes()).hexdigest() for p in files}
    return train, tune


@torch.no_grad()
def initialize(model, train):
    """Initialize the trainable output layer with aligned variation across specialists.

    Fit only on training weights. The deployment artifact stores no examples, task
    IDs, commands, individual teachers, or coefficients indexed by request.
    """
    e, targets = train["embedding"], train["weights"]
    if "variations" in train:
        e = train["variations"].flatten(0, 1)
    model.text_mean.copy_(e.mean(0))
    model.text_scale.copy_(e.std(0).square().mean().rsqrt())
    mean = targets.double().mean(0).float()
    w = {k: v[0] for k, v in unpack(mean[None]).items()}
    units = {k: v.std(0).clamp_min(1e-4) for k, v in unpack(targets).items()}
    # Teachers share coordinates. Give the decoder a local unit for each such
    # output so action supervision can improve those coordinates too.
    for key, scale in [("pickup.x_mean", "pickup.x_scale"), ("pickup.y_mean", "pickup.y_scale"),
                       ("transfer.center", "transfer.scale")]:
        units[key] = .02 * w[scale]
        units[scale] = .01 * w[scale]
    units["pickup.basis"] = torch.full_like(w["pickup.basis"], .006)
    model.units.copy_(flatten(units))
    model.output.bias.copy_(mean / model.units)
    model.output.weight.zero_()
    # Principal directions of the observed variations are a starting point.
    # Both the basis and its bias receive gradients throughout both stages.
    a = (targets - mean) / model.units
    pickup = a.shape[1] - TRANSFER_VALUES
    for sl, cols in [(slice(0, pickup), slice(0, 12)),
                     (slice(pickup, pickup + TAIL), slice(12, 20)),
                     (slice(pickup + TAIL, None), slice(20, LATENT))]:
        z = a[:, sl].double()
        _, u = torch.linalg.eigh(z @ z.T / len(z))
        vectors = u.flip(1)[:, :cols.stop - cols.start]
        model.output.weight[sl, cols] = (z.T @ vectors / len(z)**.5).float()


def weight_loss(model, flat, targets):
    difference = (flat - targets) / model.units
    # Balance the three types of parameters despite their very different counts.
    return (difference[:, -TRANSFER_VALUES:-COEFFICIENTS].square().mean()
            + .10 * difference[:, -COEFFICIENTS:].square().mean()
            + .20 * difference[:, :-TRANSFER_VALUES].square().mean())


def motion_loss(actions, targets):
    error = (actions - targets).abs()
    pickup = error[:, :, :62].mean()
    tail = error[:, :, 62:].mean()
    return 2 * pickup + tail


@torch.no_grad()
def evaluate(model, data):
    output = model(data["embedding"])
    actions = predict(output, data["x"])
    error = (actions - data["y"]).abs()
    return dict(score=float(motion_loss(actions, data["y"])),
                pickup=float(error[:, :, :62].mean()), transfer=float(error[:, :, 62:].mean()),
                mae=float(error.mean()), max_error=float(error.max()))


class Plateau:
    def __init__(self, patience, tolerance):
        self.patience, self.tolerance = patience, tolerance
        self.anchor = self.best = float("inf")
        self.stale = self.epoch = 0

    def observe(self, score, epoch):
        if not isfinite(score):
            raise FloatingPointError("Nonfinite validation error")
        improved = score < self.best
        if improved:
            self.best, self.epoch = score, epoch
        if score < self.anchor - self.tolerance:
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1
        return improved


def stage(model, train, tune, mode, directory, patience, noise=0.):
    """Validate on all 1,200 tuning trajectories, without gradients or teacher fits."""
    optimizer = torch.optim.Adam([
        {"params": model.encoder.parameters(), "lr": .002 if mode == "weight" else .00035},
        {"params": model.output.parameters(), "lr": .001 if mode == "weight" else .00035},
    ])
    stop = Plateau(patience, 2e-5)
    history = []
    initial = evaluate(model, tune)
    stop.observe(initial["score"], 0)
    best = deepcopy(model.state_dict())
    with (directory / f"{mode}.jsonl").open("x") as log:
        while stop.stale < patience:
            model.train()
            total = 0.
            # Every task has the same exposure. Include all wordings in each
            # augmented epoch, sampling six demonstrations per wording.
            variants = train.get("variations", train["embedding"][:, None])
            count, versions, _ = variants.shape
            for row in torch.randperm(count * versions).split(48):
                i = row // versions
                optimizer.zero_grad(set_to_none=True)
                batch = variants.flatten(0, 1)[row]
                if noise:
                    batch = batch + torch.randn_like(batch) * (noise / model.text_scale)
                output = model(batch)
                loss = weight_loss(model, output, train["weights"][i])
                if mode == "action":
                    if versions == 1:
                        x, y = train["x"][i], train["y"][i]
                    else:
                        episodes = torch.randint(50, (len(i), 6))
                        x, y = (train[key][i[:, None], episodes] for key in ("x", "y"))
                    predicted = predict(output, x)
                    loss = motion_loss(predicted, y) + .002 * loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * len(i)
            model.eval()
            epoch = len(history) + 1
            row = dict(epoch=epoch, train_loss=total / (count * versions), **evaluate(model, tune))
            if stop.observe(row["score"], epoch):
                best = deepcopy(model.state_dict())
            if stop.stale in (patience // 3, 2 * patience // 3):
                for group in optimizer.param_groups:
                    group["lr"] = max(1e-6, group["lr"] * .4)
            history.append(row)
            row.update(stale=stop.stale, lr=optimizer.param_groups[0]["lr"])
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if epoch == 1 or epoch % 25 == 0:
                print(mode, epoch, row, flush=True)
    model.load_state_dict(best)
    save_generator(model, directory / (mode + ".pt"))
    return dict(mode=mode, initial=initial, epochs=len(history), best_epoch=stop.epoch,
                best_tune=evaluate(model, tune), fit=evaluate(model, train),
                patience=patience, tolerance=stop.tolerance, last=history[-1])


def train_generator(root, output, seed, patience, augment=False, noise=0.):
    if patience < 3 or not isfinite(noise) or noise < 0:
        raise ValueError("Use at least three validation checks and nonnegative input noise")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    train, tune = inputs(root, augment)
    model = MovementGenerator()
    initialize(model, train)
    report = dict(seed=seed, augment=augment, noise=noise, specialists=train["digests"], train_ids=train["ids"],
                  tune_ids=tune["ids"], generated_values=train["weights"].size(1),
                  parameters=sum(p.numel() for p in model.parameters()), stages=[])
    for mode in STAGES:
        result = stage(model, train, tune, mode, output, patience, noise)
        print(json.dumps(result), flush=True)
        report["stages"].append(result)
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".runs/weightgen"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=971)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--noise", type=float, default=0.)
    torch.set_num_threads(4)
    train_generator(**vars(parser.parse_args()))
