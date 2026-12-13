"""Train one independent complete movement model per task in a shared basis.

Only fit tasks produce gradients or specialist weights. Tune tasks select
the shared warmup stopping point. Calibrate updates and transfer ridge on
a 40/10 split inside each fit task. No checkpoints or direction labels.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.func import functional_call, vmap
from torch.nn.functional import smooth_l1_loss

from .grasp_pickup import Pickup, fit
from .grasp_transfer import features

FRAMES = 62
DEMOS = 50
LR = 0.0001
PENALTIES = (.01, .1, 1., 10.)
DATA = Path(".runs/weightgen/data")
TEACHERS = Path(".runs/weightgen/teachers")


def read_data(data):
    splits = []
    seen = set()
    for split, count in (("fit", 144), ("tune", 24)):
        path = data / f"{split}.pt"
        table = torch.load(path, map_location="cpu", weights_only=True)
        ids = table["ids"]
        if (len(ids) != count or len(set(ids)) != count or seen.intersection(ids)
                or any(not name or Path(name).name != name for name in ids)):
            raise ValueError(f"Invalid or overlapping {split} IDs")
        seen.update(ids)
        for key, shape in (("x", (count, DEMOS, 18)), ("y", (count, DEMOS, 150, 6))):
            values = table[key]
            if values.shape != shape or values.dtype != torch.float32 or not values.isfinite().all():
                raise ValueError(f"Invalid {split} {key}")
        table["digest"] = sha256(path.read_bytes()).hexdigest()
        splits.append(table)
    return splits


def _pool(table):
    groups = [row["group"] for row in table["tasks"]]
    counts = Counter(groups)
    weights = torch.tensor([len(groups) / (len(counts) * counts[group]) for group in groups])
    return (table["x"].flatten(0, 1), table["y"].flatten(0, 1),
            weights.repeat_interleave(DEMOS), {FRAMES: table["digest"]})


def pretrain(training, tuning):
    with torch.random.fork_rng(devices=[]):
        return fit(FRAMES, _pool(training), _pool(tuning))


def _predict(model, params, x):
    # One set of parameters per task. Shared buffers are fixed preprocessing
    # learned during pretraining. Pickup has no running statistics or dropout.
    return vmap(lambda p, batch: functional_call(model, p, (batch,)))(params, x)


def specialize(model, x, target, *, steps=None, validation=None):
    """Optimize a stack of independent, full-batch Adam problems.

    On calibration sets, select one common positive update count by measuring the
    predictions on a separate set of demonstrations after each update.
    """
    if (steps is None) == (validation is None) or (steps is not None and steps < 1):
        raise ValueError("Specify a positive update count or calibration demonstrations")
    params = {k: p.detach().repeat(len(x), *([1] * p.ndim)).requires_grad_()
              for k, p in model.named_parameters()}
    optimizer = torch.optim.Adam(params.values(), lr=LR)
    history = []
    stale = step = 0
    best = float("inf")
    while stale < 12 and (steps is None or step < steps):
        prediction = _predict(model, params, x)
        error = (prediction - target[:, :, :FRAMES]) / model.y_scale
        loss = smooth_l1_loss(error, torch.zeros_like(error), beta=.05, reduction="none")
        optimizer.zero_grad(set_to_none=True)
        # Adam uses elementwise moments. The derivative for each task depends
        # only on the corresponding summand, even when batched.
        loss.mean(dim=(1, 2, 3)).sum().backward()
        optimizer.step()
        step += 1
        if validation is not None:
            vx, vy = validation
            with torch.no_grad():
                err = (_predict(model, params, vx) - vy[:, :, :FRAMES]).abs()
                score = float((err / model.y_scale).mean())
                history.append(dict(step=step, mae_rad=float(err.mean()), normalized_mae=score))
            if score < best - .0001:
                best, stale = score, 0
            else:
                stale += 1
    return {k: p.detach() for k, p in params.items()}, history


def transfer_features(pickups):
    return features(pickups.flatten(0, 1)).reshape(*pickups.shape[:2], 10)


def fit_transfer(pickups, target, center, scale, penalty):
    """One ridge solution per task, with an unpenalized intercept.

    Re-express the intercept in common coordinates for the weight generator.
    Each task fits its own 10-input, 528-output linear transformation.
    """
    x = (transfer_features(pickups) - center) / scale
    y = target[:, :, FRAMES:].flatten(2).double()
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    design = x - mx
    gram = design.mT @ design
    gram.diagonal(dim1=1, dim2=2).add_(penalty)
    coefficients = torch.linalg.solve(gram, design.mT @ (y - my))
    mean = (my - mx @ coefficients).squeeze(1)
    return {"center": center.expand(len(x), -1).clone(), "scale": scale.expand(len(x), -1).clone(),
            "mean": mean.float(), "coefficients": coefficients.float().contiguous()}


def transfer_prediction(transfer, pickups):
    x = (transfer_features(pickups).float() - transfer["center"][:, None]) / transfer["scale"][:, None]
    y = x @ transfer["coefficients"] + transfer["mean"][:, None]
    return y.reshape(*x.shape[:2], -1, 6)


def calibrate(model, training, center, scale):
    """Discard every calibration model after choosing hyperparameters."""
    tx, ty = training["x"], training["y"]
    x, y = tx[:, :40], ty[:, :40]
    vx, vy = tx[:, 40:], ty[:, 40:]
    _, history = specialize(model, x, y, validation=(vx, vy))
    steps = min(history, key=lambda row: row["normalized_mae"])["step"]
    params, _ = specialize(model, x, y, steps=steps)
    pickup = _predict(model, params, x)
    held = _predict(model, params, vx)
    baseline = model(vx.flatten(0, 1)).view_as(held)
    scores = {}
    for p in PENALTIES:
        transfer = fit_transfer(pickup, y, center, scale, p)
        scores[p] = float((transfer_prediction(transfer, held) - vy[:, :, FRAMES:]).abs().mean())
    return dict(steps=steps, lr=LR, penalty=min(scores, key=scores.get),
                validation="144 fit tasks, first 40 to adapt each and last 10 to score after pooled training",
                shared_pickup_mae_rad=float((baseline - vy[:, :, :FRAMES]).abs().mean()),
                specialist_pickup_mae_rad=float((held - vy[:, :, :FRAMES]).abs().mean()),
                transfer_mae_rad_by_penalty=scores, pickup_history=history)


def _normalizers(model, x):
    pooled = features(model(x.flatten(0, 1)))
    return pooled.mean(0).float(), pooled.std(0).clamp_min(.001).float()


def _digest(tensors):
    digest = sha256()
    for tensor in tensors:
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def train(data=DATA, output=TEACHERS):
    from .generated_movement import flatten, load_policy, predict, save_policy

    training, tuning = read_data(data)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists() or any(output.glob("*.safetensors")):
        raise FileExistsError("Choose a directory without trained specialists")
    shared = pretrain(training, tuning)
    model = Pickup(FRAMES).eval().requires_grad_(False)
    model.load_state_dict(shared.pop("state"))
    print(f"Pooled pickup best epoch {shared['best_epoch']} of {len(shared['tune'])}", flush=True)
    x, y = training["x"], training["y"]
    center, scale = _normalizers(model, x)
    settings = calibrate(model, training, center, scale)
    print(f"Specialist steps {settings['steps']}, ridge {settings['penalty']}", flush=True)
    params, _ = specialize(model, x, y, steps=settings["steps"])
    pickup = _predict(model, params, x)
    transfer = fit_transfer(pickup, y, center, scale, settings["penalty"])
    target = torch.cat([pickup, transfer_prediction(transfer, pickup)], dim=2)
    error = (y - target).abs()
    baseline = (model(x.flatten(0, 1)).view_as(pickup) - y[:, :, :FRAMES]).abs()
    changed = {k: (params[k] - v).flatten(1).norm(dim=1) for k, v in model.named_parameters()}
    if any((value <= 0).any() for value in changed.values()):
        raise ValueError("Some pickup tensors did not change during specialization")
    tasks, saved = [], []
    for i, name in enumerate(training["ids"]):
        state = {f"pickup.{k}": v for k, v in model.named_buffers()}
        state.update({f"pickup.{k}": v[i] for k, v in params.items()})
        state.update({f"transfer.{k}": v[i] for k, v in transfer.items()})
        path = output / f"{name}.safetensors"
        flat = flatten(state)
        save_policy(flat, path)
        loaded = load_policy(path)
        if not torch.equal(flat, loaded):
            raise ValueError(f"Saved weights differ for {name}")
        saved.append(loaded)
        tasks.append(dict(id=name, sha256=sha256(path.read_bytes()).hexdigest(),
                          pickup_sha256=_digest(v[i] for v in params.values()),
                          transfer_sha256=_digest((transfer["mean"][i], transfer["coefficients"][i])),
                          pickup_delta_l2={k: float(v[i]) for k, v in changed.items()},
                          shared_pickup_mae_rad=float(baseline[i].mean()),
                          pickup_mae_rad=float(error[i, :, :FRAMES].mean()),
                          transfer_mae_rad=float(error[i, :, FRAMES:].mean()),
                          mae_rad=float(error[i].mean())))
    check = predict(torch.stack(saved), x)
    torch.testing.assert_close(check, target, atol=1e-5, rtol=1e-5)
    unique = {k: len({_digest([row]) for row in tensor}) for k, tensor in
              ({f"pickup.{k}": v for k, v in params.items()} |
               {f"transfer.{k}": transfer[k] for k in ("mean", "coefficients")}).items()}
    if any(count != len(tasks) for count in unique.values()):
        raise ValueError(f"Duplicate specialist weights: {unique}")
    report = dict(tasks=tasks, count=len(tasks), demos_per_task=DEMOS, seed=shared["seed"],
                  pooled=shared, calibration=settings, unique_per_tensor=unique,
                  invariant=[f"pickup.{k}" for k, _ in model.named_buffers()] + ["transfer.center", "transfer.scale"],
                  fit=dict(shared_pickup_mae_rad=float(baseline.mean()),
                           pickup_mae_rad=float(error[:, :, :FRAMES].mean()),
                           transfer_mae_rad=float(error[:, :, FRAMES:].mean()),
                           mae_rad=float(error.mean()),
                           replay_max_delta_rad=float((target - check).abs().max())))
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=TEACHERS)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    summary = train(**vars(parser.parse_args()))
    print(summary["count"], summary["fit"])
