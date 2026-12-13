"""Train the 100M diffusion and recurrent movement generator independently of the app."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import torch

from .generated_movement import flat_size, predict, TAIL
from .hybrid_generator import HybridGenerator, PARAMETERS, save_generator
from .hybrid_inputs import inputs
from .hybrid_text import PARAMETERS as FROZEN
from .movement_train import Plateau, motion_loss


def weight_loss(predicted, reference, units):
    """Balance the large pickup matrices against the shorter placement trajectory."""
    difference = ((predicted - reference) / units).square()
    pickup = flat_size() - 11 * TAIL
    return (.2 * difference[:, :pickup].mean()
            + difference[:, pickup:pickup + TAIL].mean()
            + .1 * difference[:, pickup + TAIL:flat_size()].mean()
            + .1 * difference[:, flat_size():].mean())


@torch.no_grad()
def evaluate(model, tune):
    """No teacher weights. Score both prompt styles against every tuning demonstration."""
    count, variants, _ = tune["variations"].shape
    output = model(tune["variations"].flatten(0, 1))
    x = tune["x"].repeat_interleave(variants, dim=0)
    y = tune["y"].repeat_interleave(variants, dim=0)
    predicted = predict(output, x)
    errors = (predicted - y).abs().unflatten(0, (count, variants))
    return dict(score=float(motion_loss(predicted, y)), pickup=float(errors[:, :, :, :62].mean()),
                transfer=float(errors[:, :, :, 62:].mean()), short=float(errors[:, 0].mean()),
                detailed=float(errors[:, 1].mean()))


def batch_loss(model, data, indices, stage, jitter):
    variants = data["variations"]
    ids = indices // variants.shape[1]
    text = variants.flatten(0, 1)[indices]
    normalized = model.normalize(text)
    normalized = normalized + jitter * torch.randn_like(normalized)
    clean = data["plan"][ids]
    # Train on random corruptions as well as the full inference trajectory.
    denoising = model.planner.objective(clean, normalized)
    plan = model.planner.sample(normalized, model.initial_noise.expand(len(ids), -1), model.config["steps"])
    planning = denoising + (plan - clean).square().mean()
    reference = data["weights"][ids]
    output = model.decode(plan)
    weights = weight_loss(output, reference, model.decoder.units)
    if stage == "weight":
        teacher = weight_loss(model.decode(clean), reference, model.decoder.units)
        return weights + .4 * teacher + 2. * planning
    # Backpropagate demonstrated movement errors through all eight layer predictions.
    samples = torch.randint(50, (len(ids), 5), device=ids.device)
    x, y = (data[k][ids[:, None], samples] for k in ("x", "y"))
    action = motion_loss(predict(output, x), y)
    return action + .003 * weights + .008 * planning


def stage(model, data, tune, output, mode, patience, batch, jitter):
    weight = mode == "weight"
    optimizer = torch.optim.AdamW([
        {"params": model.planner.text.parameters(), "lr": .000095 if weight else .000012},
        {"params": model.planner.noisy.parameters(), "lr": .00045 if weight else .000055},
        {"params": model.planner.out.parameters(), "lr": .00045 if weight else .000055},
        {"params": model.decoder.parameters(), "lr": .0015 if weight else .00014},
    ], foreach=False)
    stop = Plateau(patience, 0.00005 if weight else 0.00002)
    baseline = evaluate(model.eval(), tune)
    stop.observe(baseline["score"], 0)
    best = deepcopy(model.state_dict())
    count = data["variations"].shape[0] * data["variations"].shape[1]
    start = monotonic()
    with (output / (mode + ".jsonl")).open("x") as log:
        epoch = 0
        while stop.stale < patience:
            model.train()
            total = 0.
            epoch += 1
            for indices in torch.randperm(count).to(data["weights"].device).split(batch):
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(model, data, indices, mode, jitter)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            result = evaluate(model.eval(), tune)
            if stop.observe(result["score"], epoch):
                best = deepcopy(model.state_dict())
            if stop.stale in (patience // 3, 2 * patience // 3):
                for group in optimizer.param_groups:
                    group["lr"] = max(1.e-7, group["lr"] * .45)
            row = dict(epoch=epoch, loss=total/count, **result, best=stop.epoch, stale=stop.stale,
                       seconds=round(monotonic()-start, 2))
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if epoch <= 3 or epoch % 10 == 0:
                print(mode, row, flush=True)
    model.load_state_dict(best)
    save_generator(model, output / (mode + ".pt"))
    return dict(stage=mode, epochs=epoch, best_epoch=stop.epoch, baseline=baseline,
                validation=evaluate(model, tune), last=row, tolerance=stop.tolerance, patience=patience)


def train(output, device, seed=971, batch=288, patience=18, jitter=.16):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    fit, tune = inputs()
    model = HybridGenerator()
    learned = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert learned == PARAMETERS
    vectors = fit["variations"].flatten(0, 1)
    model.text_mean.copy_(vectors.mean(0))
    model.text_scale.copy_(vectors.std(0).square().mean().rsqrt())
    model.decoder.mean.copy_(fit["mean"])
    model.decoder.units.copy_(fit["units"])
    model.to(device)
    def tensors(data, names):
        return {k: data[k].to(device) for k in names}
    common = ("x", "y", "variations")
    data = tensors(fit, common + ("weights", "plan"))
    validation = tensors(tune, common)
    report = dict(trainable=learned, frozen=FROZEN, config=model.config, seed=seed, batch=batch,
                  jitter=jitter, fit_tasks=len(fit["ids"]), tune_tasks=len(tune["ids"]),
                  variants=fit["variations"].size(1), device=device, stages=[])
    print(report, flush=True)
    for name in ("weight", "action"):
        results = stage(model, data, validation, output, name, patience, batch, jitter)
        report["stages"].append(results)
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch", type=int, default=288)
    parser.add_argument("--jitter", type=float, default=.16)
    parser.add_argument("--seed", type=int, default=971)
    torch.set_num_threads(3)
    train(**vars(parser.parse_args()))
