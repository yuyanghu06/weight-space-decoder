"""Compare two prompt-only generators on fresh starts for failed and retained training tasks."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

import torch

from .expanded_eval import _generate, _write
from .expanded_prompts import CACHE
from .expanded_trials import evaluate_pair
from .hybrid_evaluate import EMBEDDINGS, _settings
from .hybrid_text import WIDTH, embed_prompts
from .movement_benchmark import CAPABILITIES, ROOT
from .skill_collect import digest, task_list
from .skill_scene import BEHAVIORS


BENCHMARK = Path(".runs/expanded592/benchmark")
BASELINE = Path(".runs/expanded592/reward/best.pt")
# Recorded task count, starts per task, and tasks with at least one failed start.
SIZES = {"fit": (144, 1, 8), "new": (448, 2, 255)}
STARTS = {"failed": (520_000_000, 5), "retained": (530_000_000, 1)}


def _inputs():
    """Keep the recorded fit-then-new order within each cohort, independent of cache order."""
    original = json.loads((BENCHMARK / "summary.json").read_text())
    hashes = dict(hybrid=digest(EMBEDDINGS), expanded=digest(CACHE))
    if hashes != original["embeddings_sha256"] or digest(BASELINE) != original["checkpoint"]["sha256"]:
        raise ValueError("The baseline or prompt vectors differ from the recorded benchmark")

    cohorts = {key: [] for key in STARTS}
    vectors, seen, reports = [], set(), {}
    for split, (count, starts, misses) in SIZES.items():
        path = BENCHMARK / f"{split}.json"
        reports[split] = digest(path)
        report = json.loads(path.read_text())
        if split == "fit":
            tasks, _ = _settings("fit", ROOT / "data", CAPABILITIES)
            cache = EMBEDDINGS
        else:
            tasks = [task for behavior in BEHAVIORS for task in task_list(behavior)]
            cache = CACHE
        by_id = {task["id"]: task for task in tasks}
        rows = report["tasks"]
        if (report["split"] != split or len(rows) != count or len(by_id) != count
                or {row["id"] for row in rows} != by_id.keys() or seen.intersection(by_id)):
            raise ValueError(f"Unexpected {split} benchmark IDs")
        seen.update(by_id)
        prompts = torch.load(cache, map_location="cpu", weights_only=True)
        failed = 0
        for row in rows:
            task = by_id[row["id"]]
            trials = row["trials"]
            if (task["capability_description"] != row["description"]
                    or task.get("behavior", task.get("group")) != row["group"]
                    or len(trials) != starts or len({t["seed"] for t in trials}) != starts
                    or any(t["id"] != task["id"] for t in trials)):
                raise ValueError(f"Invalid benchmark prompt or trials for {task['id']}")
            missed = any(not t["methods"]["expanded"]["success"] for t in trials)
            failed += missed
            cohort = "failed" if missed else "retained"
            first, n = STARTS[cohort]
            first += 1000 * len(cohorts[cohort])
            cohorts[cohort].append((split, task, tuple(range(first, first + n)), len(vectors)))
            vectors.append(prompts[row["description"]])
        if failed != misses:
            raise ValueError(f"Expected {misses} failed tasks in {split}")
    text = torch.stack(vectors)
    if text.shape != (len(vectors), WIDTH) or text.dtype != torch.float32 or not text.isfinite().all():
        raise ValueError("Expected one finite MiniLM vector per task")
    return cohorts, text, dict(embeddings_sha256=hashes, reports_sha256=reports,
                               checkpoints=dict(before=original["checkpoint"]))


def _metrics(trials, method):
    results = [t[method] for t in trials]
    successes = sum(r["success"] for r in results)
    return dict(successes=successes, success_rate=successes / len(results),
                mean_reward=fmean(r["reward"] for r in results), clipped=sum(r["clipped"] for r in results),
                trials_with_clipping=sum(r["clipped"] > 0 for r in results))


def _simulate(job):
    split, task, seeds, before, after = job
    a, b = torch.from_numpy(before), torch.from_numpy(after)
    trials = []
    for seed in seeds:
        first, second = evaluate_pair(task, seed, a, b)
        trials.append(dict(seed=seed, before=first, after=second))
    row = dict(id=task["id"], split=split, group=task.get("behavior", task.get("group")),
               description=task["capability_description"],
               expected_segments=2 if task.get("behavior") == "sort" else 1, trials=trials,
               gained=sum(not t["before"]["success"] and t["after"]["success"] for t in trials),
               lost=sum(t["before"]["success"] and not t["after"]["success"] for t in trials))
    for method, weights in (("before", before), ("after", after)):
        row[method] = dict(segments=len(weights), weights_sha256=sha256(weights).hexdigest(),
                           **_metrics(trials, method))
    return row


def _summarize(rows):
    trials = [t for row in rows for t in row["trials"]]
    gained, lost = (sum(r[key] for r in rows) for key in ("gained", "lost"))
    summary = dict(tasks=len(rows), trials=len(trials), gained=gained, lost=lost,
                   success_delta=gained - lost, tasks_improved=sum(r["gained"] > r["lost"] for r in rows),
                   tasks_worse=sum(r["gained"] < r["lost"] for r in rows))
    for method in ("before", "after"):
        correct = sum(r[method]["segments"] == r["expected_segments"] for r in rows)
        passed = sum(r[method]["successes"] == len(r["trials"]) for r in rows)
        summary[method] = dict(**_metrics(trials, method), length_correct=correct,
                               length_accuracy=correct / len(rows), tasks_passing_every_start=passed)
    return summary


def _score(cohorts, results, output, summary):
    for name, cases in cohorts.items():
        rows, groups = [], defaultdict(list)
        for _ in cases:
            row = next(results)
            rows.append(row)
            groups[row["group"]].append(row)
            if len(rows) % 32 == 0:
                print(f"{name}: evaluated {len(rows)}/{len(cases)} prompts", flush=True)
        scores = summary[name] = _summarize(rows)
        print(name, json.dumps(scores), flush=True)
        scores["groups"] = {key: _summarize(group) for key, group in groups.items()}
        _write(output / f"{name}.json", dict(summary=scores, tasks=rows))


def _reword(cases):
    """Only the opening phrase changes. Keep the first regular test start."""
    prompts, matched = [], []
    for i, (split, task, starts, _) in enumerate(cases):
        description = task["capability_description"]
        prefix = "A model that can "
        if not description.startswith(prefix):
            raise ValueError("Expected the original capability description")
        prompts.append("I'd like a robot that can " + description[len(prefix):])
        matched.append((split, task, starts[:1], i))
    return matched, prompts


def run(checkpoint, output, workers=5, reword=False):
    if workers < 1:
        raise ValueError("Expected at least one CPU worker")
    if output.exists():
        raise FileExistsError(output)
    cohorts, text, summary = _inputs()
    if reword:
        cases, prompts = _reword(cohorts["failed"])
        cohorts = {"reworded": cases}
        text = embed_prompts(prompts)
        summary["input_prompts"] = prompts
        summary["embeddings_sha256"] = {"reworded": sha256(text.contiguous().numpy()).hexdigest()}
    summary["checkpoints"]["after"] = dict(path=str(checkpoint), sha256=digest(checkpoint))
    # Each generator sees exactly the same batch of text vectors, without scene or length labels.
    before = _generate(BASELINE, text)
    after = _generate(checkpoint, text)
    jobs = [(split, task, seeds, before[i], after[i])
            for cohort in cohorts.values() for split, task, seeds, i in cohort]
    output.mkdir(parents=True)
    if workers == 1:
        _score(cohorts, map(_simulate, jobs), output, summary)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=torch.set_num_threads, initargs=(1,)) as pool:
            _score(cohorts, pool.map(_simulate, jobs), output, summary)
    _write(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New benchmark directory")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--reword", action="store_true", help="Change only the opening on the first failed-cohort start")
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
