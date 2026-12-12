"""Test a blend learned on the original validation and test tasks against a fresh split."""

import argparse
import json
from pathlib import Path

import torch

from .adapters import save_adapter
from .benchmark import predict, train_validation, write
from .calibration import apply_gain, fit_gain, fit_prior, mix_prior, statistics
from .layer_generator import pairs
from .study import digest, embed, load, read_weights, rows


@torch.no_grad()
def fit(data, public, output):
    _, validation = train_validation(data)
    development = validation + rows(data / "test.jsonl")
    model, basis, schema, config, saved = load(public / "generator.pt")
    mean = torch.load(public / "controls.pt", weights_only=True)["mean"]
    raw = predict(model, basis, schema, embed(development, config))
    target = read_weights(data, development, schema)
    gains = fit_prior(raw, mean, target, schema)
    mean_gain = fit_gain(statistics(mean, target, schema), "layer")
    blended = mix_prior(raw, schema, mean, gains)
    saved["calibration"].update(prior=mean, gain=gains)
    saved["development"] = [r["id"] for r in development]
    output.mkdir(parents=True, exist_ok=False)
    torch.save(saved, output / "generator.pt")
    write(output / "fit.json", dict(
        gains=gains.tolist(), mean_gain=mean_gain.tolist(), development=saved["development"],
        fit_error=statistics(blended, target, schema)[..., 0].mean().item(),
        sha256=digest(output / "generator.pt")))


@torch.no_grad()
def compare(data, public, output, extra):
    previous = rows(data / "manifest.jsonl") + rows(data / "test.jsonl")
    records = rows(extra / "test.jsonl")
    for field in ["task_id", "repo", "dataset", "sha256", "capability_description"]:
        if {r[field] for r in records} & {r[field] for r in previous}:
            raise ValueError(f"New test set overlaps prior data at {field}")
    info = json.loads((output / "fit.json").read_text())
    if digest(output / "generator.pt") != info["sha256"]:
        raise ValueError("Blended generator changed after fitting")
    model, basis, schema, config, saved = load(output / "generator.pt")
    mean = saved["calibration"]["prior"]
    raw = predict(model, basis, schema, embed(records, config))
    target = read_weights(extra, records, schema)
    original = torch.load(public / "generator.pt", weights_only=True)["calibration"]
    methods = {
        "blend": mix_prior(raw, schema, mean, saved["calibration"]["gain"]),
        "original": apply_gain(raw, schema, original["gain"], original["mode"]),
        "scaled_mean": apply_gain(mean, schema, torch.tensor(info["mean_gain"]), "layer"),
        "raw_mean": mean, "raw": raw,
    }
    methods["shuffled"] = [x.roll(1, dims=0) for x in methods["blend"]]
    scores = {}
    for name, prediction in methods.items():
        stats = statistics(prediction, target, schema)
        scores[name] = {"per_task": stats[..., 0].mean(1).tolist(), "error": float(stats[..., 0].mean())}
    write(output / "blind.json", dict(test=[r["id"] for r in records], scores=scores))
    for i, row in enumerate(records):
        save_adapter(output / (row["id"] + ".safetensors"),
                     pairs([v[i] for v in methods["blend"]], schema), schema=schema)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "public", "output", "extra"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    fit(args.data, args.public, args.output)
    compare(args.data, args.public, args.output, args.extra)
