"""Train a shared correction to generated movement weights, one missed task at a time."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .expanded_generator import ExpandedGenerator, load_generator, save_generator
from .expanded_prompts import CACHE
from .generated_movement import PICKUP_FRAMES, predict, unpack
from .grasp_pickup import WIDTH as COMPONENTS
from .hybrid_evaluate import EMBEDDINGS
from .hybrid_text import WIDTH
from .skill_collect import digest
from .synthetic_scene import FRAMES

ROOT = Path(".runs/retry592")
SOURCE = Path(".runs/expanded592")
BASE = SOURCE / "reward/best.pt"
TRAIN = 8
CAMERA = COMPONENTS * (18 + 1)


def shift_means(flat, shift):
    """Shift the generated action means, keeping the camera-dependent terms unchanged."""
    values = unpack(flat)
    curve = shift.reshape(-1, FRAMES, 6)
    values["pickup.y_mean"] = values["pickup.y_mean"] + curve[:, :PICKUP_FRAMES]
    # Transfer features use these two frames from the pickup trajectory. Moving
    # the center by the same amount keeps the original feature deviations.
    start = torch.cat((curve[:, 32, :4], curve[:, 61]), 1)
    values["transfer.center"] = values["transfer.center"] + start
    values["transfer.mean"] = values["transfer.mean"] + curve[:, PICKUP_FRAMES:].flatten(1)
    return torch.cat([v.flatten(1) for v in values.values()], 1)


def adjust_pickup(flat, update):
    """Write new coefficients for the existing wrist-view to pickup mapping."""
    values = unpack(flat)
    for key, change in zip(("pickup.linear.weight", "pickup.linear.bias"),
                           update.split((COMPONENTS * 18, COMPONENTS), dim=1), strict=True):
        values[key] = values[key] + change.reshape_as(values[key])
    return torch.cat([v.flatten(1) for v in values.values()], 1)


def fit_pickup(flat, x, y):
    """Fit the part of the remaining pickup error that depends on the wrist view."""
    w = unpack(flat)
    z = ((x[:, :TRAIN] - w["pickup.x_mean"][:, None]) / w["pickup.x_scale"][:, None]).double()
    center = z.mean(1, keepdim=True)
    z = z - center
    # Each generated movement has its own basis of 16 possible pickup changes.
    basis = w["pickup.basis"].double() * w["pickup.y_scale"].flatten(1)[:, None].double()
    error = y - predict(flat, x)
    curve = error[:, :TRAIN, :PICKUP_FRAMES].flatten(2).double()
    scores = (curve - curve.mean(1, keepdim=True)) @ torch.linalg.pinv(basis, rtol=.01)
    # Ridge penalty of one keeps a small input change from producing a large slope.
    slope = torch.linalg.solve(z.mT @ z + torch.eye(z.size(-1)), z.mT @ scores)
    update = torch.cat((slope.mT.flatten(1), -(center @ slope).squeeze(1)), dim=1).float()
    revised = predict(adjust_pickup(flat, update), x[:, TRAIN:])
    loss = (y[:, TRAIN:] - revised).square().mean((1, 2, 3))
    original = error[:, TRAIN:].square().mean((1, 2, 3))
    return torch.where((loss < .95 * original)[:, None], update, 0.)


class RetryGenerator(ExpandedGenerator):
    """The frozen diffusion plan and text drive one additional linear weight writer."""

    def __init__(self, features=1536, camera=False, **kwargs):
        super().__init__(**kwargs)
        self.requires_grad_(False)
        self.config.update(features=features, camera=camera)
        inputs = WIDTH + self.config["plan"]
        self.register_buffer("center", torch.zeros(inputs))
        self.register_buffer("transform", torch.eye(inputs))
        self.register_buffer("frequencies", torch.zeros(inputs, features))
        self.register_buffer("phase", torch.zeros(features))
        self.update = nn.Linear(features, FRAMES * 6 + 1 + (CAMERA if camera else 0), bias=False)
        nn.init.zeros_(self.update.weight)

    def features(self, inputs):
        z = (inputs - self.center) @ self.transform
        # Far from the training distribution, an unconstrained cosine response
        # produced large shifts on paraphrases. Decay smoothly to the base model.
        radius = torch.exp(-.5 * z.square().sum(1, keepdim=True))
        wave = torch.cos(F.normalize(z, dim=1) @ self.frequencies + self.phase)
        return radius * F.normalize(wave, dim=1)

    def write(self, text, plan):
        change = self.update(self.features(torch.cat((text, plan), 1)))
        flat = shift_means(self.decode(plan), change[:, :FRAMES * 6])
        if self.config["camera"]:
            flat = adjust_pickup(flat, change[:, FRAMES * 6:-1])
        return flat, plan[:, -1] + change[:, -1]

    def forward(self, text):
        return self.write(self.normalize(text), self.encode(text))[0]

    @torch.inference_mode()
    def generate(self, embeddings):
        first, more = self.write(self.normalize(embeddings), self.encode(embeddings))
        output = [v[None] for v in first]
        indices = (more > 0).nonzero().flatten()
        if len(indices):
            text = embeddings[indices]
            second = text.new_ones(len(text))
            tail, _ = self.write(self.condition_text(text, second), self.segment_plan(text, second))
            for i, part in zip(indices.tolist(), tail, strict=True):
                output[i] = torch.stack((first[i], part))
        return output


@torch.no_grad()
def directions(model, inputs):
    """Build one update direction per input without using any demonstration targets."""
    centered = inputs.double() - inputs.double().mean(0)
    values, axes = torch.linalg.eigh(centered.T @ centered)
    model.center.copy_(inputs.double().mean(0))
    model.transform.copy_(axes / (values.clamp_min(0) + values[-1] * 1e-5).sqrt())
    rng = torch.Generator().manual_seed(73)
    model.frequencies.normal_(std=3., generator=rng)
    model.phase.uniform_(0., 2 * torch.pi, generator=rng)
    features = model.features(inputs).double()
    # H @ directions.T = I. Updating a row changes that movement and leaves
    # every other original prompt's output intact. Discard directions at export.
    return torch.linalg.solve(features @ features.T, features).float()


def _read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def check_split(seeds, first):
    """Each layout reserves separate 500-seed intervals for fitting and tuning."""
    offsets = seeds - first - 1000 * torch.arange(len(seeds))[:, None]
    if (seeds.dtype != torch.long or seeds.shape != (len(seeds), 10)
            or seeds.unique().numel() != seeds.numel()
            or (offsets[:, :TRAIN] < 0).any() or (offsets[:, :TRAIN] >= 500).any()
            or (offsets[:, TRAIN:] < 500).any() or (offsets[:, TRAIN:] >= 1000).any()):
        raise ValueError("Unexpected demonstration split")


def inputs():
    from .retry_demos import SEED_BASE
    from .retry_original import FIRST_SEED

    old, new, prompts = [_read(ROOT / p) for p in ("original.pt", "demos.pt", "prompts.pt")]
    tasks = old["tasks"] + new["tasks"]
    check_split(old["seeds"], FIRST_SEED)
    check_split(new["seeds"], SEED_BASE)
    x = torch.cat((old["x"], new["x"]))
    y = torch.cat((old["y"], new["y"]))
    counts = [2 if t.get("behavior") == "sort" else 1 for t in tasks]
    ids = [t["id"] for t in tasks]
    if (ids != prompts["ids"] or ids != old["ids"] + new["ids"]
            or prompts["texts"] != [t["capability_description"] for t in tasks]
            or len(old["seeds"]) != 8 or len(new["seeds"]) != 255
            or x.shape != (sum(counts), 10, 18) or y.shape != (sum(counts), 10, FRAMES, 6)):
        raise ValueError("Inconsistent failed tasks, prompts or demonstration splits")
    # Working descriptions only constrain the direction of each edit. Never
    # read their demonstrations, policy weights, or test starts.
    reports = SOURCE / "benchmark"
    audit = json.loads((reports / "summary.json").read_text())
    if digest(BASE) != audit["checkpoint"]["sha256"]:
        raise ValueError("The generator changed since the failures were measured")
    failed, keep = [], []
    for split, path, name in (("fit", EMBEDDINGS, "hybrid"), ("new", CACHE, "expanded")):
        if digest(path) != audit["embeddings_sha256"][name]:
            raise ValueError("Prompt vectors changed")
        cache = _read(path)
        for row in json.loads((reports / f"{split}.json").read_text())["tasks"]:
            if all(r["methods"]["expanded"]["success"] for r in row["trials"]):
                keep.append(cache[row["description"]])
            else:
                failed.append(row["id"])
    if failed != ids or len(keep) != 329:
        raise ValueError("Cohorts differ from original benchmark")
    text = prompts["vectors"].repeat_interleave(torch.tensor(counts), dim=0)
    second = [i for n in counts for i in range(n)] + [0] * len(keep)
    return ids, counts, x, y, torch.cat((text, torch.stack(keep))), torch.tensor(second).float()


def fit_task(error):
    """Least squares shift from eight examples. Select its strength on two others."""
    shift = error[:, :TRAIN].mean(1)
    tuning = error[:, TRAIN:]
    # Choose pickup and transfer separately to avoid disturbing a working grasp.
    for region in (slice(None, PICKUP_FRAMES), slice(PICKUP_FRAMES, None)):
        scales = error.new_tensor([0., .5, 1.])
        changes = scales[:, None, None, None, None] * shift[None, :, None, region]
        loss = (tuning[None, :, :, region] - changes).square().mean((1, 2, 3, 4))
        shift[:, region] *= scales[loss.argmin()]
    return shift


@torch.no_grad()
def train(camera=False):
    folder = ROOT / ("camera" if camera else "fixed")
    folder.mkdir(parents=True, exist_ok=True)
    output, log = folder / "after.pt", folder / "training.json"
    if output.exists() or log.exists():
        raise FileExistsError("Use a fresh run directory")
    ids, counts, x, y, vectors, second = inputs()
    base = load_generator(BASE)
    model = RetryGenerator(camera=camera, **base.config).eval()
    missing, surplus = model.load_state_dict(base.state_dict(), strict=False)
    if surplus or set(missing) != {"center", "transform", "frequencies", "phase", "update.weight"}:
        raise ValueError("Expected an unmodified expanded generator")
    del base
    plan = model.segment_plan(vectors, second)
    context = torch.cat((model.condition_text(vectors, second), plan), dim=1)
    dual = directions(model, context)
    flat = model.decode(plan[:len(x)])
    errors = y - predict(flat, x)
    rows, start = [], 0
    for name, count in zip(ids, counts, strict=True):
        part = slice(start, start + count)
        shift = fit_task(errors[part])
        # Only a first segment has a continuation decision. Correct wrong signs.
        length = plan.new_zeros(count, 1)
        sign = 1. if count == 2 else -1.
        if sign * plan[start, -1] <= 0:
            length[0] = sign * .5 - plan[start, -1]
        parts = [shift.flatten(1)]
        if camera:
            shifted = shift_means(flat[part], shift)
            parts.append(fit_pickup(shifted, x[part], y[part]))
        target = torch.cat([*parts, length], 1)
        model.update.weight.addmm_(target.T, dual[part])
        rows.append(dict(id=name, segments=count, length_edited=bool(length[0]),
                         pickup_edits=int(parts[1].any(dim=1).sum()) if camera else 0))
        start += count
    save_generator(model, output)
    restored = load_generator(output)
    predicted, more = restored.write(context[:, :WIDTH], plan)
    protected = restored.update(restored.features(context[len(x):]))
    change = protected[:, :FRAMES * 6].abs().max().item()
    drift = protected.abs().max().item()
    expected = torch.tensor([i == 0 and n == 2 for n in counts for i in range(n)])
    if (not predicted.isfinite().all() or change > 1e-5 or drift > .001
            or not torch.equal(more[:len(x)] > 0, expected)):
        raise RuntimeError("Invalid saved update or excessive change on protected descriptions")
    after = y - predict(predicted[:len(x)], x)
    stats = {label: dict(train_mae_rad=err[:, :TRAIN].abs().mean().item(),
                         validation_mae_rad=err[:, TRAIN:].abs().mean().item())
             for label, err in (("before", errors), ("after", after))}
    for row, a, b in zip(rows, errors.split(counts), after.split(counts), strict=True):
        row.update(before_tuning_mae=a[:, TRAIN:].abs().mean().item(),
                   after_tuning_mae=b[:, TRAIN:].abs().mean().item())
    result = dict(checkpoint=digest(output), baseline=digest(BASE), tasks=len(ids),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                  max_protected_change=drift, **stats)
    log.write_text(json.dumps(dict(summary=result, tasks=rows), indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true", help="Also learn wrist-dependent pickup changes")
    train(**vars(parser.parse_args()))
