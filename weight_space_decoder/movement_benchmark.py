"""Replay text-generated movement policies on identical simulator starts."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import fmean

import torch

from .generated_movement import flat_size
from .movement_generator import load_generator
from .movement_trials import evaluate_group
from .synthetic_scene import FRAMES


ROOT = Path(".runs/weightgen")
CAPABILITIES = Path(".runs/synthetic/expanded/capabilities.jsonl")
SEEDS = {"tune": 151_000_000, "diagnostic": 152_000_000, "val": 153_000_000, "test": 154_000_000}


def settings(split, data, capabilities):
    """Use the original split order. Keep simulator inputs separate from generator inputs."""
    if split in ("tune", "diagnostic"):
        table = torch.load(data / f"{split}.pt", map_location="cpu", weights_only=True)
        tasks, texts = table["tasks"], table["texts"]
        if (table["ids"] != [task["id"] for task in tasks]
                or texts != [task["capability_description"] for task in tasks]):
            raise ValueError(f"Mismatched {split} tasks, IDs or descriptions")
    elif split in ("val", "test"):
        rows = (json.loads(line) for line in capabilities.read_text().splitlines() if line.strip())
        tasks = [row for row in rows if row["split"] == split]
        texts = [task["capability_description"] for task in tasks]
    else:
        raise ValueError(f"Unknown split: {split}")
    if not tasks or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError(f"Expected distinct task IDs in a nonempty {split} split")
    return tasks, texts


def read_embeddings(path, texts):
    cache = torch.load(path, map_location="cpu", weights_only=True)
    vectors = torch.stack([cache[text] for text in texts])
    if (vectors.shape != (len(texts), 768) or vectors.dtype != torch.float32
            or not vectors.isfinite().all()):
        raise ValueError("Expected one finite 768-element float32 vector per description")
    return vectors


@torch.inference_mode()
def generate(checkpoints, vectors, rotation):
    """Only text vectors enter the generator. Reuse exact predicted weights for the control."""
    policies = {}
    sources = {}
    for name, path in checkpoints.items():
        if name in policies or (rotation and name + "_mismatched" in policies):
            raise ValueError(f"Duplicate method name: {name}")
        with path.open("rb") as handle:
            sources[name] = dict(path=str(path), sha256=file_digest(handle, "sha256").hexdigest())
        model = load_generator(path)
        flat = model(vectors).cpu()
        if (flat.ndim != 2 or len(flat) != len(vectors) or flat.shape[1] not in (flat_size(), flat_size(True))
                or flat.dtype != torch.float32
                or not flat.isfinite().all()):
            raise ValueError(f"Invalid generated policy batch for {name}")
        sources[name]["feedback"] = flat.shape[1] == flat_size(True)
        policies[name] = flat
        if rotation:
            policies[name + "_mismatched"] = flat.roll(-rotation, dims=0)
    return policies, sources


def summarize(trials):
    result = {}
    for name in trials[0]["methods"]:
        rows = [trial["methods"][name] for trial in trials]
        successes = sum(row["success"] for row in rows)
        result[name] = dict(
            trials=len(rows), successes=successes, success_rate=successes / len(rows),
            mean_reward=fmean(row["reward"] for row in rows),
            clipped=sum(row["clipped"] for row in rows),
            trials_with_clipping=sum(row["clipped"] > 0 for row in rows),
            contacts=sum(row["both_jaws_contact"] for row in rows),
            lifts=sum(row["grasped_lift_3cm"] for row in rows),
            mean_final_distance_m=fmean(row["final_distance_m"] for row in rows),
        )
    return result


def run(split, checkpoints, output, *, starts=5, seed_base=None, mismatched=False,
        frames=FRAMES, data=ROOT / "data", embeddings=ROOT / "text/embeddings.pt",
        capabilities=CAPABILITIES):
    if output.exists():
        raise FileExistsError(f"Choose a fresh report path: {output}")
    if seed_base is None:
        seed_base = SEEDS[split]
    if seed_base < 9_000_000 or starts < 1 or frames < 1 or not checkpoints:
        raise ValueError("Supply checkpoints, positive starts and frames, and seeds outside demonstrations")
    tasks, texts = settings(split, data, capabilities)
    rotation = len(tasks) // 2 if mismatched else 0
    if mismatched and any(text == texts[(i + rotation) % len(tasks)] for i, text in enumerate(texts)):
        raise ValueError("Mismatched prompts must differ from the requested descriptions")
    vectors = read_embeddings(embeddings, texts)
    policies, sources = generate(checkpoints, vectors, rotation)

    trials = []
    per_task = {}
    for i, task in enumerate(tasks):
        # Different lengths share a start without padding or truncating either policy.
        rows = [flat[i] for flat in policies.values()]
        batch = torch.stack(rows) if len({row.numel() for row in rows}) == 1 else rows
        name = task["id"]
        for attempt in range(starts):
            # More starts extend each task's seed list without changing previous starts.
            seed = seed_base + i + attempt * len(tasks)
            outcomes = evaluate_group(task, seed, batch, frames=frames)
            methods = dict(zip(policies, outcomes, strict=True))
            trials.append(dict(id=name, seed=seed, methods=methods))
        per_task[name] = dict(
            description=texts[i], group=task["group"], summary=summarize(trials[-starts:]),
            mismatched_id=tasks[(i + rotation) % len(tasks)]["id"] if rotation else None,
        )
    report = dict(split=split, checkpoints=sources, starts=starts, seed_base=seed_base, frames=frames,
                  rotation=rotation, summary=summarize(trials), per_task=per_task, trials=trials)
    content = json.dumps(report, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        handle.write(content + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=SEEDS)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=FILE",
                        help="Repeat once per generator checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="New JSON report path")
    parser.add_argument("--starts", type=int, default=5, help="Starts per task")
    parser.add_argument("--seed-base", type=int, help="First seed, defaults to a separate range for each split")
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--mismatched", action="store_true",
                        help="Also test each checkpoint with descriptions rotated by half the split")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--embeddings", type=Path, default=ROOT / "text/embeddings.pt")
    parser.add_argument("--capabilities", type=Path, default=CAPABILITIES)
    args = vars(parser.parse_args(argv))
    checkpoints = {}
    for spec in args.pop("checkpoint"):
        name, _, path = spec.partition("=")
        if not name or not path or name in checkpoints:
            parser.error("Use one --checkpoint NAME=FILE per unique method")
        checkpoints[name] = Path(path)
    report = run(checkpoints=checkpoints, **args)
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
