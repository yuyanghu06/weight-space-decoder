"""Evaluate a hybrid generator on the original task layouts and movement benchmark starts."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch

from .generated_movement import flat_size
from .hybrid_generator import load_generator
from .hybrid_text import WIDTH
from .movement_benchmark import CAPABILITIES, ROOT, SEEDS, settings, summarize
from .movement_trials import evaluate_group


EMBEDDINGS = Path(".runs/hybrid/text.pt")
SPLIT_SEEDS = {name: SEEDS[name] for name in ("tune", "diagnostic", "test")}
SPLIT_SEEDS["fit"] = 150_000_000


def _settings(split, data, capabilities):
    if split != "fit":
        return settings(split, data, capabilities)
    table = torch.load(data / "fit.pt", weights_only=True, map_location="cpu")
    ids, tasks, texts = table["ids"], table["tasks"], table["texts"]
    if (not ids or len(set(ids)) != len(ids) or ids != [row["id"] for row in tasks]
            or texts != [row["capability_description"] for row in tasks]):
        raise ValueError("Mismatched fit tasks, IDs or descriptions")
    return tasks, texts


def _sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


@torch.inference_mode()
def run(split, checkpoint, output, *, starts=5, frames=450, mismatched=False,
        data=ROOT / "data", embeddings=EMBEDDINGS, capabilities=CAPABILITIES):
    """Generate from text alone. Test each policy on the requested task's own simulator starts."""
    if output.exists():
        raise FileExistsError(f"Choose a new report path: {output}")
    if starts < 1 or frames < 1 or split not in SPLIT_SEEDS:
        raise ValueError("Expected a known split and positive starts and frames")
    tasks, texts = _settings(split, data, capabilities)
    count = len(tasks)
    rotation = count // 2 if mismatched else 0
    if mismatched and any(text == texts[(i + rotation) % count] for i, text in enumerate(texts)):
        raise ValueError("Each mismatched prompt must differ from the native task description")

    cache_hash = _sha256(embeddings)
    cache = torch.load(embeddings, weights_only=True, map_location="cpu")
    vectors = torch.stack([cache[text] for text in texts])
    if vectors.shape != (count, WIDTH) or vectors.dtype != torch.float32 or not vectors.isfinite().all():
        raise ValueError(f"Expected one finite {WIDTH}-element float32 vector per description")
    source = dict(path=str(checkpoint), sha256=_sha256(checkpoint), feedback=True)
    model = load_generator(checkpoint).eval()
    weights = model(vectors).cpu()
    if (weights.shape != (count, flat_size(feedback=True)) or weights.dtype != torch.float32
            or not weights.isfinite().all()):
        raise ValueError("Expected one complete, finite hybrid movement policy per prompt")

    seed_base = SPLIT_SEEDS[split]
    trials, per_task = [], {}
    for i, task in enumerate(tasks):
        other = (i + rotation) % count
        # Both runs see the same arm, object, target and initial wrist image.
        policies = {"hybrid": weights[i]}
        if mismatched:
            policies["hybrid_mismatched"] = weights[other]
        batch = torch.stack(list(policies.values()))
        for attempt in range(starts):
            seed = seed_base + i + attempt * count
            results = evaluate_group(task, seed, batch, frames=frames)
            methods = dict(zip(policies, results, strict=True))
            trials.append(dict(id=task["id"], seed=seed, methods=methods))
        per_task[task["id"]] = dict(
            description=texts[i], group=task["group"], summary=summarize(trials[-starts:]),
            mismatched_id=tasks[other]["id"] if mismatched else None,
            mismatched_description=texts[other] if mismatched else None,
        )
    report = dict(split=split, checkpoints={"hybrid": source}, embeddings_sha256=cache_hash,
                  starts=starts, frames=frames, seed_base=seed_base, rotation=rotation,
                  summary=summarize(trials), per_task=per_task, trials=trials)
    content = json.dumps(report, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        handle.write(content + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=SPLIT_SEEDS)
    parser.add_argument("--starts", type=int, default=5, help="Simulator starts per task")
    parser.add_argument("--frames", type=int, default=450)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--mismatched", action="store_true",
                        help="Also test the policy for a prompt halfway around the split")
    report = run(**vars(parser.parse_args(argv)))
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
