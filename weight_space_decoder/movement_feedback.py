"""Fit a generator output layer for the second wrist observation.

The training examples pair a task embedding and an actual simulated wrist
view with the remaining angular error. Only the text is needed to generate
the correction weights. The exported controller then uses its own camera.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import pad

from .movement_generator import load_generator, save_generator


def design(x, strength):
    """Standardize training rows, and record the affine change of coordinates."""
    scale = strength / x.std(0, correction=0).clamp_min(.03)
    transform = torch.eye(x.shape[1] + 1, dtype=x.dtype)
    transform[:-1, :-1] = torch.diag(scale)
    transform[-1, :-1] = -x.mean(0) * scale
    return pad(x, (0, 1), value=1.) @ transform, transform


def solve(features, codes, errors, modulation, penalty):
    """Solve for a layer that maps the prompt code to a camera weight and bias.

    A row has the outer product of a camera input and a prompt code. The
    sample-by-sample Gram matrix avoids materializing 25,608 features per row.
    """
    x, tx = design(features.double(), 1.)
    z, tz = design(codes.double(), modulation / codes.shape[1] ** .5)
    gram = (x @ x.T) * (z @ z.T)
    gram.diagonal().add_(penalty)
    dual = torch.linalg.solve(gram, errors.double())
    standardized = (x.T * dual) @ z
    return (tx @ standardized @ tz.T).float()


def score(matrix, x, z, y):
    policy = pad(z, (0, 1), value=1.) @ matrix.T
    delta = (pad(x, (0, 1), value=1.) * policy).sum(-1)
    return float((delta.clamp(-.30, .30) - y).abs().mean())


@torch.no_grad()
def train(root, checkpoint, output):
    model = load_generator(checkpoint)
    if model.feedback is not None:
        raise ValueError("Train the wrist projection once, on a first-view generator")
    data = torch.load(root / "feedback-data/fit.pt", weights_only=True)
    training = torch.load(root / "data/fit.pt", weights_only=True)
    if data["ids"] != training["ids"] or len(data["ids"]) != 144:
        raise ValueError("Feedback observations must match the 144 training tasks")
    vectors = torch.load(root / "text/embeddings.pt", weights_only=True)
    codes = model.encode(torch.stack([vectors[t] for t in training["texts"]]))
    x, y = data["x"].flatten(0, 1), data["y"].flatten()
    z = codes.repeat_interleave(data["x"].shape[1], dim=0)
    # Select regularization on whole withheld fit tasks. No tune or test labels.
    fold = (torch.arange(len(codes)) % 4).repeat_interleave(data["x"].shape[1])
    settings = []
    for modulation in (.1, .4, 1.):
        for penalty in (10., 100., 1000.):
            scores = []
            for i in range(4):
                fit = fold != i
                matrix = solve(x[fit], z[fit], y[fit], modulation, penalty)
                scores.append(score(matrix, x[~fit], z[~fit], y[~fit]))
            settings.append(dict(modulation=modulation, penalty=penalty, mae=sum(scores) / 4))
    best = min(settings, key=lambda setting: setting["mae"])
    matrix = solve(x, z, y, best["modulation"], best["penalty"])
    model.feedback = nn.Linear(codes.shape[1], len(matrix))
    model.feedback.weight.copy_(matrix[:, :-1])
    model.feedback.bias.copy_(matrix[:, -1])
    result = dict(checkpoint=sha256(checkpoint.read_bytes()).hexdigest(),
                  collection_model=data["generator_sha256"], examples=len(x),
                  baseline=float(y.abs().mean()), settings=settings, best=best,
                  fit_mae=score(matrix, x, z, y))
    output.mkdir(parents=True, exist_ok=False)
    save_generator(model, output / "feedback.pt")
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".runs/weightgen"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    torch.set_num_threads(2)
    train(**vars(parser.parse_args()))
