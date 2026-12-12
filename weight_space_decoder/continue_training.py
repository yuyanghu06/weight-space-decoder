"""Continue learning from a direct SmolVLA generator, with a validation stopping rule."""

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .behavior import ActionLoss
from .calibration import cross_validate, fit_gain
from .demo import load
from .sim_fit import SOURCE
from .study import digest, fixed_noise, read_weights, rows


def public_weights(records):
    """One vote per public task, split among all its recorded checkpoints."""
    counts = Counter(r["task_id"] for r in records if r["group"] != "simulation")
    return torch.tensor(
        [
            0
            if r["group"] == "simulation"
            else 1 / (len(counts) * counts[r["task_id"]])
            for r in records
        ],
        dtype=torch.float64,
    )


def inner(x, y, layer):
    """Per-row inner product of two effective updates without expanding B @ A."""
    a, b = x.split((layer.in_features, layer.out_features), dim=-1)
    c, d = y.split((layer.in_features, layer.out_features), dim=-1)
    return ((a @ c.mT) * (b @ d.mT)).sum((-1, -2))


def comparison(x, y, layer):
    x, y = x.double(), y.double()
    p = inner(x, x, layer)
    t = inner(y, y, layer).clamp_min(1e-20)
    c = inner(x, y, layer)
    return torch.stack(
        (
            (p + t - 2 * c).clamp_min(0) / t,
            p.sqrt(),
            t.sqrt(),
            c / (p * t).clamp_min(1e-40).sqrt(),
        ),
        -1,
    )


@torch.no_grad()
def preserve_motion(net, codes, previous):
    """Constrain the writers to retain the parent's two learned simulator outputs.

    For normalized codes Z, the smallest change satisfying Z W.T = X is
    (X - Z W.T).T @ pinv(Z).T. No extra path or lookup is used at inference.
    """
    for j, writer in enumerate(net.writers):
        z = F.normalize(codes[:, j, :-1], dim=-1)
        scale = (codes[:, j, -1].clamp(-4, 4) + net.scales[j]).exp()
        desired = previous[j].flatten(1) / scale[:, None]
        # Invert the writer's x + 0.1 tanh(x). This iteration contracts by at least 10x.
        raw = desired
        for _ in range(8):
            raw = desired - 0.1 * raw.tanh()
        writer.weight.add_((raw - writer(z)).T @ torch.linalg.pinv(z).T)


@dataclass
class Plateau:
    """Drop the step size three times before stopping on a validation plateau."""

    patience: int = 4
    min_change: float = 0.0002
    reference: float = float("inf")
    waiting: int = 0
    drops: int = 0

    def observe(self, value):
        if value < self.reference - self.min_change:
            self.reference = value
            self.waiting = 0
            return "progress"
        self.waiting += 1
        if self.waiting < self.patience:
            return "wait"
        self.waiting = 0
        if self.drops >= 3:
            return "plateau"
        self.drops += 1
        return "reduce"


def training_text(text, center, sim, dropout):
    """Randomly hide embedding coordinates only on public training examples."""
    if not dropout:
        return text
    masked = center + F.dropout(text - center, p=dropout)
    masked[sim] = text[sim]
    return masked


def train(
    parent,
    data,
    stats,
    validation,
    out,
    *,
    limit=2000,
    interval=25,
    dropout=0.0,
    select="val_cv",
):
    start = time.monotonic()
    torch.manual_seed(17)
    net, saved = load(parent)
    net.train()
    schema = net.schema
    manifest = data / "manifest.jsonl"
    if digest(manifest) != saved["manifest"]:
        raise ValueError("Wrong parent manifest")
    train = [r for r in rows(manifest) if r["split"] == "train"]
    val = [r for r in rows(manifest) if r["split"] == "val"]
    ids = [r["id"] for r in train]
    if ids != saved["ids"] or any(
        digest(data / r["adapter"]) != saved["inputs"][r["id"]] for r in train
    ):
        raise ValueError("Training rows do not match the checkpoint")
    cache = torch.load(validation, map_location="cpu", weights_only=True)
    if (
        cache["keys"] != [(r["id"], r["capability_description"]) for r in val]
        or len(val) != 5
    ):
        raise ValueError("Expected the same five validation descriptions")
    for key in ["id", "repo", "dataset", "capability_description"]:
        if {r[key] for r in val} & {r.get(key) for r in train}:
            raise ValueError(f"Overlap in {key}")
    val_text = cache["validation"]
    val_truth = read_weights(data, val, schema)
    text = saved["embeddings"]
    noise = fixed_noise(net, len(train), saved["seed"])
    vnoise = fixed_noise(net, len(val), saved["seed"])
    weights = public_weights(train)
    sim = [ids.index("sim-hold"), ids.index("sim-place")]
    truth = read_weights(data, train, schema)
    action = ActionLoss(
        stats, data / "adapters" / f"{SOURCE}.safetensors", stats / "profile.json"
    )
    last = len(schema.layers) - 1
    anchors = []
    energy = []
    # Make very small updates less influential during optimization only.
    with torch.no_grad():
        base = net.codes(text, noise)
        for j, (w, layer) in enumerate(zip(truth, schema.layers, strict=True)):
            anchors.append(net.write(j, base[sim, j]))
            t = inner(w, w, layer)
            energy.append(t + 0.01 * t[weights > 0].median())

    def movement(y):
        a, b = y.split(
            (schema.layers[last].in_features, schema.layers[last].out_features), dim=-1
        )
        return torch.stack(
            [action(ids[idx], b[k].T @ a[k]) for k, idx in enumerate(sim)]
        ).mean()

    core = [p for name, p in net.named_parameters() if not name.startswith("writers.")]
    opt = torch.optim.AdamW(
        [
            {"params": core, "lr": 0.00006},
            {"params": net.writers.parameters(), "lr": 0.012},
        ],
        weight_decay=0.0001,
    )
    out.mkdir(parents=True, exist_ok=False)
    save = {
        k: v
        for k, v in saved.items()
        if k not in ("state", "calibration", "validation")
    }
    save.update(public_weights=weights.tolist(), parent_sha256=digest(parent))
    tracker = Plateau()
    best = float("inf")
    best_step = None
    save.update(text_dropout=dropout, selection_metric=select)

    @torch.no_grad()
    def evaluate(step):
        nonlocal best, best_step
        net.eval()
        validation_codes = net.codes(val_text, vnoise)
        codes = net.codes(text, noise)
        if step:
            preserve_motion(net, codes[sim], anchors)
        table = []
        train_errors = []
        for j, layer in enumerate(schema.layers):
            table.append(
                comparison(net.write(j, validation_codes[:, j]), val_truth[j], layer)
            )
            train_errors.append(
                comparison(net.write(j, codes[:, j]), truth[j], layer)[:, 0]
            )
        table = torch.stack(table, 1)
        errors = torch.stack(train_errors, 1).mean(1)
        folds = cross_validate(table, "layer")
        cv = sum(folds) / len(folds)
        raw = table[:, :, 0].mean().item()
        score = raw if select == "val_raw" else cv
        angle = movement(net.write(last, codes[sim, last]))
        if not (
            torch.isfinite(table).all()
            and torch.isfinite(errors).all()
            and torch.isfinite(angle)
        ):
            raise ValueError("Nonfinite checkpoint")
        event = tracker.observe(score)
        if score < best:
            best, best_step = score, step
            # Calibration is applied only after scoring, never fed back to optimization.
            calibration = {
                "mode": "layer",
                "gain": fit_gain(table, "layer"),
                "train_text": F.normalize(text, dim=1),
            }
            torch.save(
                dict(
                    save,
                    state=net.state_dict(),
                    step=step,
                    validation=[r["id"] for r in val],
                    calibration=calibration,
                ),
                out / "best.pt",
            )
        metrics = {
            "step": step,
            "seconds": round(time.monotonic() - start, 2),
            "balanced": float(weights @ errors),
            "public": errors[weights > 0].mean().item(),
            "sim": errors[sim].mean().item(),
            "movement_excess": angle.item(),
            "val_raw": raw,
            "folds": folds,
            "val_cv": cv,
            "best": best,
            "best_step": best_step,
            "event": event,
            "lr": [g["lr"] for g in opt.param_groups],
        }
        with (out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(
            step,
            event,
            f"train {metrics['balanced']:.6f} val {score:.6f} sim {metrics['sim']:.7f} best {best_step}",
            flush=True,
        )
        net.train()
        return event

    evaluate(0)
    event = None
    public = weights.float()
    for step in range(1, limit + 1):
        opt.zero_grad(set_to_none=True)
        codes = net.codes(training_text(text, net.center, sim, dropout), noise)
        # Cycle through four of the 36 earlier projections and always supervise the output.
        offset = 4 * ((step - 1) % (last // 4))
        loss = 0
        for j in [*range(offset, offset + 4), last]:
            layer = schema.layers[j]
            y = net.write(j, codes[:, j])
            target = truth[j]
            residual = inner(y, y, layer) - 2 * inner(y, target, layer)
            # The target-only constant in squared error has zero gradient.
            distance = (public * residual / energy[j]).sum()
            anchor = (y[sim] - anchors[j]).square().mean() / anchors[j].square().mean()
            loss = loss + (distance + 8 * anchor) * (
                (1.0 if j == last else last / 4) / (last + 1)
            )
            if j == last:
                loss = loss + 50 * movement(y[sim])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core, 1.0, error_if_nonfinite=True)
        opt.step()
        if step % interval == 0 or step == limit:
            event = evaluate(step)
            if event == "reduce":
                for group in opt.param_groups:
                    group["lr"] *= 0.3
            if event == "plateau":
                break
    # Keep the final iterate separate from the best validation state.
    torch.save(dict(save, state=net.state_dict(), step=step), out / "last.pt")
    result = {
        "stop": "plateau" if event == "plateau" else "limit",
        "steps": step,
        "lr_drops": tracker.drops,
        "best_step": best_step,
        "best_cv" if select == "val_cv" else "best_raw": best,
        "selection_metric": select,
        "text_dropout": dropout,
        "sha256": digest(out / "best.pt"),
        "last_sha256": digest(out / "last.pt"),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "data", "stats", "validation", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--interval", type=int, default=25)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--select", choices=("val_raw", "val_cv"), default="val_cv")
    torch.set_num_threads(4)
    train(**vars(p.parse_args()))
