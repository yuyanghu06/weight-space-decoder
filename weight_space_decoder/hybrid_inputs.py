"""Prepare CPU training targets for the text-conditioned movement planner."""

import json
from pathlib import Path

import torch
from torch.nn.functional import pad

from .generated_movement import flat_size, flatten, load_policy, unpack
from .hybrid_text import WIDTH
from .movement_feedback import solve


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _prompts(data, cache, descriptions, extra=None):
    rows = []
    for i, (name, text, task) in enumerate(zip(data["ids"], data["texts"], data["tasks"], strict=True)):
        if name != task["id"] or text != task["capability_description"]:
            raise ValueError("Expected the original task order and exact capability descriptions")
        variations = [] if extra is None else extra[i]
        rows.append(torch.stack([cache[t] for t in (text, *variations, descriptions[name])]))
    vectors = torch.stack(rows)
    if vectors.shape[-1] != WIDTH or vectors.dtype != torch.float32 or not vectors.isfinite().all():
        raise ValueError("Expected finite 384-value MiniLM vectors")
    data["embedding"] = vectors[:, 0].contiguous()
    data["variations"] = vectors


def _feedback(data, codes):
    """Fit feedback targets using only six camera observations per training task."""
    features = data["x"].flatten(0, 1)
    repeated = codes.repeat_interleave(6, dim=0)
    matrix = solve(features, repeated, data["y"].flatten(), .1, 100.)
    return pad(codes, (0, 1), value=1.) @ matrix.T


def _statistics(weights):
    mean = weights.double().mean(0).float()
    w = {k: v[0] for k, v in unpack(mean[None]).items()}
    units = {k: v.std(0) for k, v in unpack(weights).items()}
    for center, scale in (("pickup.x_mean", "pickup.x_scale"), ("pickup.y_mean", "pickup.y_scale"),
                          ("transfer.center", "transfer.scale")):
        units[center] = .02 * w[scale]
        units[scale] = .01 * w[scale]
    units["pickup.basis"] = torch.full_like(w["pickup.basis"], .006)
    return mean, flatten(units).clamp_min(1e-4)


def _project(values, width):
    """PCA scores with unit total variance, retaining each mode's relative strength."""
    x = values.double()
    x = x - x.mean(0)
    variance, vectors = torch.linalg.eigh(x @ x.T / len(x))
    retained = variance.flip(0)[:width].clamp_min(0.)
    vectors = vectors.flip(1)[:, :width]
    # Make the largest magnitude entry of each eigenvector positive.
    signs = vectors.gather(0, vectors.abs().argmax(0, keepdim=True)).sign()
    scale = (len(x) * retained / retained.sum().clamp_min(1e-30)).sqrt()
    return (vectors * signs * scale).float()


def _plans(weights):
    tensors = unpack(weights)
    pickup = torch.cat([v.flatten(1) for k, v in tensors.items() if k.startswith("pickup.")], dim=1)
    feedback = torch.cat((tensors["feedback.weight"], tensors["feedback.bias"]), dim=1)
    return torch.cat((
        _project(tensors["transfer.mean"], 8),
        _project(tensors["transfer.coefficients"].flatten(1), 8),
        _project(pickup, 12),
        _project(feedback, 4),
    ), dim=1)


@torch.no_grad()
def inputs(root=Path(".runs/weightgen"), text=Path(".runs/hybrid/text.pt")):
    """Return training and tuning observations. Only training rows produce weight targets."""
    train, tune = (_load(root / "data" / f"{split}.pt") for split in ("fit", "tune"))
    for data, n in ((train, 144), (tune, 24)):
        if (len(set(data["ids"])) != n or data["x"].shape != (n, 50, 18)
                or data["y"].shape != (n, 50, 150, 6)):
            raise ValueError("Expected the complete training and tuning splits")
    if any(set(train[key]).intersection(tune[key]) for key in ("ids", "texts")):
        raise ValueError("Overlapping training and tuning tasks")
    extra = _load(root / "text/augmented.pt")
    if (extra["ids"] != train["ids"] or len(extra["texts"]) != 144
            or any(len(group) != 8 for group in extra["texts"])):
        raise ValueError("Expected eight variations in training task order")
    cache = _load(text)
    catalog = json.loads((root.parent / "desktop-scenes/catalog.json").read_text())
    descriptions = {row["id"]: row["description"] for row in catalog}
    _prompts(train, cache, descriptions, extra["texts"])
    _prompts(tune, cache, descriptions)
    feedback = _load(root / "feedback-data/fit.pt")
    if (feedback["ids"] != train["ids"] or feedback["x"].shape != (144, 6, 775)
            or feedback["y"].shape != (144, 6)):
        raise ValueError("Expected six feedback observations per training task in fit order")
    teachers = torch.stack([load_policy(root / "teachers" / f"{name}.safetensors") for name in train["ids"]])
    if teachers.shape != (144, flat_size()):
        raise ValueError("Expected the original specialists without a feedback layer")
    train["weights"] = torch.cat((teachers, _feedback(feedback, train["embedding"])), dim=1)
    train["mean"], train["units"] = _statistics(train["weights"])
    train["plan"] = _plans(train["weights"])
    return train, tune
