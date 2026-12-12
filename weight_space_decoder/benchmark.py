"""Select on validation only, freeze, then measure actual exported adapter updates."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .adapters import AdapterSchema, save_adapter
from .calibration import (apply_gain, calibrated_error, calibrate_output, cross_validate,
                          fit_gain, products, statistics)
from .layer_generator import expand, pairs
from .study import assemble, digest, embed, fixed_noise, load, read_weights, rows
from .text import TextConfig


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def train_validation(data):
    records = rows(data / "manifest.jsonl")
    return tuple([r for r in records if r["split"] == split] for split in ("train", "val"))


def predict(model, basis, schema, text, seed=17):
    return expand(model(text, fixed_noise(model, len(text), seed)), basis, schema)


def fit_controls(train, val, train_text, val_text, schema):
    mean = []
    for layer, x in zip(schema.layers, train):
        delta = products(x, layer)
        precision = 1 / delta.square().sum((-1, -2)).clamp_min(1e-20)
        weighted = precision @ delta.flatten(1) / precision.sum()
        u, s, vh = torch.linalg.svd(weighted.reshape(delta.shape[1:]), full_matrices=False)
        rank = layer.rank
        mean.append((torch.cat((vh[:rank], u.T[:rank]), 1) * s[:rank, None].sqrt()).float()[None])
    nearest = neighbors(train, train_text, val_text)
    mstats = statistics(mean, val, schema)
    nstats = statistics(nearest, val, schema)
    return {"mean": mean, "mean_gain": fit_gain(mstats, "layer"), "near_gain": fit_gain(nstats, "layer")}


def neighbors(train, train_text, text):
    center = train_text.mean(0)
    indices = (F.normalize(text - center) @ F.normalize(train_text - center).T).argmax(1)
    return [x[indices] for x in train]


@torch.no_grad()
def select(data, runs, output):
    training, validation = train_validation(data)
    config = TextConfig(representation="pooled")
    train_text, val_text = embed(training, config), embed(validation, config)
    schema = AdapterSchema.from_dict(json.loads((data / "schema.json").read_text()))
    train, val = read_weights(data, training, schema), read_weights(data, validation, schema)
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    options = []
    for run in runs:
        for stage in ("best", "last", "refined"):
            package = output / "candidate.pt"
            assemble(run / (stage + ".pt"), data, package)
            model, basis, _, _, state = load(package)
            train_stats = statistics(predict(model, basis, schema, train_text), train, schema)
            stats = statistics(predict(model, basis, schema, val_text), val, schema)
            result = {"train": train_stats[:, :, 0].mean().item(),
                      "raw_val": stats[:, :, 0].mean().item(), "checkpoint": state["record"]}
            for mode in ("global", "layer", "norm"):
                gain = fit_gain(stats, mode)
                cv = cross_validate(stats, mode)
                result[mode] = {"cross_validation": sum(cv) / len(cv), "scores": cv,
                                "calibrated_val": calibrated_error(stats, mode, gain).mean().item()}
                if result["train"] < .05:
                    options.append((sum(cv) / len(cv), run, stage, mode, gain))
            results[run.name + "/" + stage] = result
            print(run.name, stage, result["train"], result["raw_val"],
                  *(result[mode]["cross_validation"] for mode in ("global", "layer", "norm")), flush=True)
            del model, basis, state
    # Preserve high fidelity on known domains when validation differences are
    # below 0.001. Never compare with test errors when choosing this package.
    best = min(o[0] for o in options)
    tied = [o for o in options if o[0] <= best + .001]
    cv, run, stage, mode, gain = min(tied, key=lambda o: (o[2] != "refined", o[0]))
    assemble(run / (stage + ".pt"), data, package)
    state = torch.load(package, weights_only=True)
    state["calibration"] = {"train_text": F.normalize(train_text), "gain": gain, "mode": mode}
    torch.save(state, output / "generator.pt")
    package.unlink()
    choice = {"run": run.name, "stage": stage, "mode": mode, "cross_validation": cv,
              "generator_sha256": digest(output / "generator.pt")}
    write(output / "selection.json", {"selected": choice, "comparisons": results})
    print(choice, flush=True)
    controls = fit_controls(train, val, train_text, val_text, schema)
    torch.save(controls, output / "controls.pt")


@torch.no_grad()
def evaluate(data, output):
    package = output / "generator.pt"
    if digest(package) != json.loads((output / "selection.json").read_text())["selected"]["generator_sha256"]:
        raise ValueError("Generator changed after selection")
    model, basis, schema, config, state = load(package)
    train, val = train_validation(data)
    test = rows(data / "test.jsonl")
    if any(r["split"] != "test" for r in test):
        raise ValueError("Use a separate test file")
    for field in ("id", "adapter", "task_id", "repo", "dataset", "sha256", "capability_description"):
        if {r[field] for r in test} & {r[field] for r in train + val}:
            raise ValueError(f"Test set overlaps at {field}")
    adapters = output / "adapters"
    adapters.mkdir(exist_ok=True)
    controls = torch.load(output / "controls.pt", weights_only=True)
    train_weights = read_weights(data, train, schema)
    train_text = state["calibration"]["train_text"]
    results = {}
    for split, records in (("train", train), ("val", val), ("test", test)):
        text = embed(records, config)
        reference = read_weights(data, records, schema)
        raw = predict(model, basis, schema, text)
        decoded = []
        for i, record in enumerate(records):
            individual = calibrate_output([x[i:i+1] for x in raw], text[i], state, schema)
            save_adapter(adapters / (record["id"] + ".safetensors"), pairs([x[0] for x in individual], schema),
                         schema=schema)
            decoded.append(individual)
        generated = [torch.cat(column) for column in zip(*decoded)]
        stats = statistics(generated, reference, schema)
        mean = controls["mean"]
        near = neighbors(train_weights, train_text, text)
        estimates = {"raw": raw, "mean": mean,
                     "scaled_mean": apply_gain(mean, schema, controls["mean_gain"], "layer"),
                     "scaled_nearest": apply_gain(near, schema, controls["near_gain"], "layer"),
                     "wrong_prompt": [x.roll(1, dims=0) for x in generated]}
        scores = {k: statistics(v, reference, schema)[:, :, 0].mean(1) for k, v in estimates.items()}
        scores["generated"] = stats[:, :, 0].mean(1)
        scores["zero"] = torch.ones(len(records))
        scores["cosine"] = stats[:, :, 3].mean(1)
        scores["relative_size"] = (stats[:, :, 1] / stats[:, :, 2]).mean(1)
        scores["expert"] = stats[:, :32, 0].mean(1)
        scores["state_action"] = stats[:, 32:, 0].mean(1)
        results[split] = {"mean": {k: v.mean().item() for k, v in scores.items()},
                          "tasks": [{**{k: row[k] for k in ("id", "group")},
                                     **{k: v[i].item() for k, v in scores.items()}} for i, row in enumerate(records)]}
        print(split, results[split]["mean"], flush=True)
    write(output / "evaluation.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="*", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.command == "select":
        select(args.data, args.runs, args.output)
    else:
        evaluate(args.data, args.output)
