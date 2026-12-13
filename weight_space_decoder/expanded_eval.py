"""Compare text-only movement generation on matched hybrid starts and 448 new skills."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

import torch

from .expanded_prompts import CACHE
from .expanded_trials import evaluate
from .generated_movement import flat_size
from .hybrid_evaluate import _settings
from .hybrid_text import WIDTH
from .movement_benchmark import CAPABILITIES, ROOT
from .skill_collect import digest, task_list
from .skill_scene import BEHAVIORS
from .synthetic_scene import FRAMES


HYBRID = Path(".runs/hybrid")
ORIGINAL = {"fit": (144, 1), "diagnostic": (24, 5), "test": (6, 5)}
NEW_SEED = 350_000_000


def _load_generator(checkpoint):
    # Only the parent loads the generator. Worker processes run physics alone.
    from .expanded_generator import load_generator

    return load_generator(checkpoint)


def _original(split, cache_hash):
    """Use each recorded prompt, task ID and seed. Never regenerate the old trial order."""
    path = HYBRID / f"{split}.json"
    report = json.loads(path.read_text())
    count, starts = ORIGINAL[split]
    tasks, _ = _settings(split, ROOT / "data", CAPABILITIES)
    by_id = {task["id"]: task for task in tasks}
    if (report["split"] != split or report["frames"] != FRAMES or report["starts"] != starts
            or report["embeddings_sha256"] != cache_hash or len(by_id) != count
            or by_id.keys() != report["per_task"].keys()):
        raise ValueError(f"Incompatible hybrid benchmark for {split}")
    outcomes = defaultdict(dict)
    for row in report["trials"]:
        name, seed = row["id"], row["seed"]
        previous = row["methods"]["hybrid"]
        if name not in by_id or seed in outcomes[name] or previous["frames"] != FRAMES:
            raise ValueError(f"Invalid recorded trial for {name}")
        outcomes[name][seed] = previous
    cases = []
    for name, meta in report["per_task"].items():
        task = by_id[name]
        if (meta["description"] != task["capability_description"] or meta["group"] != task["group"]
                or len(outcomes[name]) != starts):
            raise ValueError(f"Mismatched recorded prompt or starts for {name}")
        cases.append((task, outcomes[name]))
    return cases, dict(report_sha256=digest(path), checkpoint_sha256=report["checkpoints"]["hybrid"]["sha256"])


def _new():
    cases = []
    for behavior in BEHAVIORS:
        for task in task_list(behavior):
            start = NEW_SEED + 1000 * len(cases)
            cases.append((task, {start: None, start + 1: None}))
    return cases


def _inputs():
    old_vectors = HYBRID / "text.pt"
    hashes = dict(hybrid=digest(old_vectors), expanded=digest(CACHE))
    cases, sources = {}, {}
    for split in ORIGINAL:
        cases[split], sources[split] = _original(split, hashes["hybrid"])
    if len({source["checkpoint_sha256"] for source in sources.values()}) != 1:
        raise ValueError("Expected one original hybrid checkpoint across the three reports")
    cases["new"] = _new()
    old = torch.load(old_vectors, weights_only=True, map_location="cpu")
    new = torch.load(CACHE, weights_only=True, map_location="cpu")
    vectors = []
    for split, entries in cases.items():
        cache = new if split == "new" else old
        vectors.extend(cache[task["capability_description"]] for task, _ in entries)
    text = torch.stack(vectors)
    if text.shape != (len(vectors), WIDTH) or text.dtype != torch.float32 or not text.isfinite().all():
        raise ValueError("Expected a finite MiniLM vector for every prompt")
    return cases, text, dict(embeddings_sha256=hashes, original_reports=sources)


@torch.inference_mode()
def _generate(checkpoint, text):
    """Materialize small CPU policies once, then release the generator before spawning workers."""
    model = _load_generator(checkpoint)
    policies = []
    for batch in text.split(32):
        generated = model.generate(batch)
        if len(generated) != len(batch):
            raise ValueError("Expected one policy for each prompt")
        for weights in generated:
            if (weights.ndim != 2 or len(weights) not in (1, 2) or weights.shape[1] != flat_size(True)
                    or weights.dtype != torch.float32 or not weights.isfinite().all()):
                raise ValueError("Expected one or two complete, finite movement segments")
            # A separate array per task avoids passing shared tensor storage or
            # retaining the full generator batch in each process.
            policies.append(weights.cpu().numpy().copy(order="C"))
    return policies


def _simulate(job):
    task, seeds, array = job
    weights = torch.from_numpy(array)
    return [evaluate(task, seed, weights) for seed in seeds]


def _summarize(rows):
    outcomes = [trial for row in rows for trial in row["trials"]]
    new = [trial["methods"]["expanded"] for trial in outcomes]
    correct = sum(row["segments"] == row["expected_segments"] for row in rows)
    successes = sum(r["success"] for r in new)
    result = dict(tasks=len(rows), trials=len(new), successes=successes,
                  success_rate=successes / len(new), mean_reward=fmean(r["reward"] for r in new),
                  clipped=sum(r["clipped"] for r in new),
                  trials_with_clipping=sum(r["clipped"] > 0 for r in new),
                  length_correct=correct, length_accuracy=correct / len(rows),
                  tasks_passing_every_start=sum(all(t["methods"]["expanded"]["success"] for t in row["trials"])
                                                for row in rows))
    if all("hybrid" in t["methods"] for t in outcomes):
        old = [trial["methods"]["hybrid"] for trial in outcomes]
        previous = sum(r["success"] for r in old)
        result["comparison"] = dict(
            hybrid_successes=previous, success_delta=successes - previous,
            gained=sum(not a["success"] and b["success"] for a, b in zip(old, new)),
            lost=sum(a["success"] and not b["success"] for a, b in zip(old, new)),
            hybrid_clipped=sum(r["clipped"] for r in old),
            hybrid_mean_reward=fmean(r["reward"] for r in old),
        )
    return result


def _write(path, report):
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(checkpoint, output, workers=4):
    if workers < 1:
        raise ValueError("Expected at least one CPU worker")
    if output.exists():
        raise FileExistsError(output)
    cases, text, sources = _inputs()
    summary = dict(checkpoint=dict(path=str(checkpoint), sha256=digest(checkpoint)),
                   **sources, splits={}, groups={})
    policies = _generate(checkpoint, text)
    jobs = [(task, tuple(starts), policy)
            for (task, starts), policy in zip((row for split in cases.values() for row in split),
                                              policies, strict=True)]
    output.mkdir(parents=True)
    if workers == 1:
        _score(cases, jobs, map(_simulate, jobs), output, summary)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=torch.set_num_threads, initargs=(1,)) as pool:
            _score(cases, jobs, pool.map(_simulate, jobs), output, summary)
    _write(output / "summary.json", summary)
    return summary


def _score(cases, jobs, results, output, summary):
    position = 0
    fitted = []
    for split, entries in cases.items():
        rows, groups = [], defaultdict(list)
        for task, previous in entries:
            _, seeds, weights = jobs[position]
            measured = next(results)
            trials = []
            for seed, value in zip(seeds, measured, strict=True):
                methods = dict(expanded=value)
                if previous[seed] is not None:
                    methods["hybrid"] = previous[seed]
                trials.append(dict(id=task["id"], seed=seed, methods=methods))
            group = task["behavior"] if split == "new" else task["group"]
            row = dict(id=task["id"], group=group, description=task["capability_description"],
                       segments=len(weights), expected_segments=2 if task.get("behavior") == "sort" else 1,
                       weights_sha256=sha256(weights).hexdigest(), trials=trials)
            rows.append(row)
            groups[group].append(row)
            position += 1
            if position % 32 == 0:
                print(f"Evaluated {position}/{len(jobs)} prompts", flush=True)
        if split in ("fit", "new"):
            fitted.extend(rows)
        scores = summary["splits"][split] = _summarize(rows)
        grouped = summary["groups"][split] = {k: _summarize(v) for k, v in groups.items()}
        _write(output / f"{split}.json", dict(split=split, summary=scores, groups=grouped, tasks=rows))
        print(split, json.dumps(scores), flush=True)
    summary["all_fitted"] = _summarize(fitted)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New benchmark directory")
    parser.add_argument("--workers", type=int, default=4)
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
