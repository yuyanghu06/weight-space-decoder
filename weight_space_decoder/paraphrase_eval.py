"""Compare prompt-only generators on matched starts after rewording training descriptions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import torch

from . import retry_eval
from .expanded_eval import _generate, _write
from .generated_movement import flat_size
from .hybrid_text import WIDTH
from .skill_collect import digest


LANGUAGE = Path(".runs/language263")
RETRY = Path(".runs/retry592")
BASELINE = RETRY / "camera/after.pt"


def _tuning_starts(cases):
    """The ninth demonstration is the first validation start for each task."""
    seeds, hashes = [], {}
    for source, filename in (("fit", "original.pt"), ("new", "demos.pt")):
        path = RETRY / filename
        data = torch.load(path, weights_only=True, map_location="cpu")
        ids = [task["id"] for split, task, _, _ in cases if split == source]
        if (data["ids"] != ids or data["seeds"].shape != (len(ids), 10)
                or data["seeds"].dtype != torch.long):
            raise ValueError(f"Mismatched tuning starts in {path}")
        seeds.extend(data["seeds"][:, 8].tolist())
        hashes[filename] = digest(path)
    return seeds, hashes


def _inputs(split):
    if split not in ("tune", "test"):
        raise ValueError("Expected tune or test")
    cohorts, canonical, report = retry_eval._inputs()
    failed = cohorts["failed"]
    path = LANGUAGE / f"{split}.pt"
    bundle = torch.load(path, weights_only=True, map_location="cpu")
    kinds, texts, vectors = bundle["kinds"], bundle["texts"], bundle["vectors"]
    if bundle["ids"] != [task["id"] for _, task, _, _ in failed]:
        raise ValueError("Expected the retry task IDs in benchmark order")
    if (len(kinds) != 2 or set(kinds) != {"opening", "rewrite"} or len(texts) != len(failed)
            or any(len(pair) != 2 or any(not isinstance(s, str) or not s.strip() for s in pair)
                   for pair in texts)
            or vectors.shape != (len(failed), 2, WIDTH) or vectors.dtype != torch.float32
            or not vectors.isfinite().all()):
        raise ValueError("Expected two prompts and finite MiniLM vectors per retry task")
    report["split"] = split
    report["kinds"] = list(kinds)
    report["cohort_checkpoint"] = report.pop("checkpoints")["before"]
    report["embeddings_sha256"][split] = digest(path)
    if split == "tune":
        starts, report["tuning_starts_sha256"] = _tuning_starts(failed)
    else:
        starts = [550_000_000 + 1000 * i for i in range(len(failed))]

    # Keep the simulator's original scene definition separate from each prompt.
    groups, batches = {}, []
    for j, kind in enumerate(kinds):
        groups[kind] = [(source, task, starts[i], texts[i][j])
                        for i, (source, task, _, _) in enumerate(failed)]
        batches.append(vectors[:, j])
    if split == "test":
        for name, cases in (("canonical", failed), ("retained", cohorts["retained"])):
            groups[name] = [(source, task, starts[i] if name == "canonical" else 560_000_000 + 1000 * i,
                             task["capability_description"])
                            for i, (source, task, _, _) in enumerate(cases)]
            batches.append(canonical[[index for _, _, _, index in cases]])
    return groups, torch.cat(batches), report


def _simulate(job):
    kind, case, vector_hash, before, (after, prediction) = job
    source, task, seed, prompt = case
    row = retry_eval._simulate((source, task, (seed,), before, after))
    row.update(kind=kind, input_prompt=prompt, input_sha256=sha256(prompt.encode()).hexdigest(),
               before_embedding_sha256=vector_hash, generated_description=prediction,
               exact_description=prediction == task["capability_description"])
    return row


def _load_generator(checkpoint):
    from .paraphrase_generator import load_generator

    return load_generator(checkpoint)


@torch.inference_mode()
def _generate_texts(checkpoint, prompts):
    model = _load_generator(checkpoint)
    policies = []
    for start in range(0, len(prompts), 32):
        batch = prompts[start:start + 32]
        generated = model.generate_texts(batch, include_descriptions=True)
        if len(generated) != len(batch):
            raise ValueError("Expected one policy for each raw prompt")
        for policy, prediction in generated:
            if (policy.ndim != 2 or len(policy) not in (1, 2) or policy.shape[1] != flat_size(True)
                    or policy.dtype != torch.float32 or not policy.isfinite().all()):
                raise ValueError("Expected one or two complete, finite movement segments")
            policies.append((policy.cpu().numpy().copy(order="C"), prediction))
    return policies


def run(checkpoint, output, split, workers=5):
    if workers < 1:
        raise ValueError("Expected at least one CPU worker")
    if output.exists():
        raise FileExistsError(output)
    groups, vectors, report = _inputs(split)
    report["checkpoints"] = dict(before=dict(path=str(BASELINE), sha256=digest(BASELINE)),
                                 after=dict(path=str(checkpoint), sha256=digest(checkpoint)))
    # The baseline uses cached MiniLM vectors. The new generator reads the
    # corresponding strings, with no task labels or scene information.
    ordered = [(kind, case) for kind, cases in groups.items() for case in cases]
    before = _generate(BASELINE, vectors)
    after = _generate_texts(checkpoint, [case[3] for _, case in ordered])
    jobs = [(kind, case, sha256(vector.numpy()).hexdigest(), a, b)
            for (kind, case), vector, a, b in zip(ordered, vectors, before, after, strict=True)]
    output.mkdir(parents=True)
    if workers == 1:
        retry_eval._score(groups, map(_simulate, jobs), output, report)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=torch.set_num_threads, initargs=(1,)) as pool:
            retry_eval._score(groups, pool.map(_simulate, jobs), output, report)
    _write(output / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New benchmark directory")
    parser.add_argument("--split", choices=("tune", "test"), required=True)
    parser.add_argument("--workers", type=int, default=5)
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
