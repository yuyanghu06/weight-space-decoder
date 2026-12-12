"""Compare new descriptions with known tasks, with and without description matching."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from .adapters import save_adapter
from .calibration import statistics
from .layer_generator import expand, pairs
from .study import embed, fixed_noise, load, read_weights, rows


@torch.no_grad()
def evaluate(data, description_files, generator, output):
    model, basis, schema, config, saved = load(generator)
    tasks = rows(data / "manifest.jsonl")
    names = [r["id"] for r in tasks]
    if names != saved["train"]:
        raise ValueError("Use the original catalog in training order")
    output.mkdir(parents=True, exist_ok=True)
    references = read_weights(data, tasks, schema)
    known = saved["known"]["embeddings"]
    noise = fixed_noise(model, len(known), 17)
    plans = model.planner.sample(model.condition(known), noise)
    report = {}
    for path in [None, *description_files]:
        label = path.stem if path else "training"
        if path is None:
            text = known
        else:
            descriptions = json.loads(path.read_text())
            if set(descriptions) != set(names):
                raise ValueError("One test description required for every task")
            text = embed([{"capability_description": descriptions[k]} for k in names], config)
        query = model.planner.sample(model.condition(text), noise)
        predicted = expand(model.decoder(query), basis, schema)
        error = statistics(predicted, references, schema)[:, :, 0].mean(1)
        nearest = (F.normalize(text) @ F.normalize(known).T).argmax(1)
        closest_plan = torch.cdist(query, plans).argmin(1)
        record = {
            "count": len(tasks), "mean_delta_error": error.mean().item(),
            "median_delta_error": median(error.tolist()), "under_1pct": int((error < .01).sum()),
            "closest_plan_correct": int((closest_plan == torch.arange(len(tasks))).sum()),
            "closest_description_correct": int((nearest == torch.arange(len(tasks))).sum()),
        }
        print(label, record, flush=True)
        record["tasks"] = {}
        for i, name in enumerate(names):
            record["tasks"][name] = {"delta_error": error[i].item(), "closest_plan": names[closest_plan[i]],
                                     "closest_description": names[nearest[i]]}
            if tasks[i]["group"] == "simulation":
                save_adapter(output / f"{label}-{name}.safetensors", pairs([x[i] for x in predicted], schema),
                             schema=schema)
        report[label] = record
    (output / "language.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("generator", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("descriptions", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(3)
    evaluate(args.data, args.descriptions, args.generator, args.output)
