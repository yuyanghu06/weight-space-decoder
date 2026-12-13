"""Compare generated policies on paired layouts. Re-test one frozen export on all splits."""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import repeat

import numpy as np

from . import sorting_policy as policy
from .sorting_layouts import COUNTS, write_layouts
from .sorting_motor import DIM

BATCH = 100


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def _layouts(root):
    manifest = json.loads((root / "manifest.json").read_text())["splits"]
    splits = {}
    seen = set()
    for split, count in COUNTS.items():
        path = root / manifest[split]["file"]
        if _hash(path) != manifest[split]["sha256"]:
            raise ValueError(f"Modified {split} layouts")
        rows = [json.loads(row) for row in path.read_text().splitlines()]
        seen.update(row["seed"] for row in rows)
        if len(rows) != count:
            raise ValueError(f"Missing {split} layouts")
        splits[split] = rows
    if len(seen) != sum(COUNTS.values()):
        raise ValueError("Repeated layout seed")
    return splits


@lru_cache(maxsize=4)
def _weights(file, checksum):
    if _hash(file) != checksum:
        raise ValueError("Policy changed during comparison")
    return policy.load(file)


def _trial(layout, exports):
    from .sorting_physics import Scene

    rows = []
    for file, checksum in exports:
        with Scene(layout) as sim:
            metrics = policy.rollout(sim, _weights(file, checksum))
        row = {k: v for k, v in metrics.items() if k != "objects"}
        row.update(id=layout["id"], reward=policy.reward(metrics))
        if not row["success"]:
            row["objects"] = metrics["objects"]
        rows.append(row)
    return rows


def summarize(rows):
    return dict(
        scenes=len(rows),
        **{
            key: sum(row[key] for row in rows)
            for key in ("success", "placed", "total", "wrong", "lifted", "frames")
        },
        reward=float(np.mean([r["reward"] for r in rows])),
        mean_mm=1000 * float(np.mean([r["distance"] for r in rows])),
    )


def propose(writer, index):
    """Perturb writer parameters. All movements subsequently use the new predictions."""
    import torch

    rng = np.random.default_rng(20261213 + index)
    candidate = writer.copy()
    scale = 0.2 + 0.8 * (1 - index * BATCH / COUNTS["train"])
    # Explore translation error and movement error separately on successive batches.
    if index % 4 == 0:
        drift = rng.normal(size=(1, 4)) * [0.00042, 0.00042, 0.00095, 0.00095]
        candidate["calibration"] = writer["calibration"] + torch.from_numpy(drift * scale).float()
    elif index % 4 == 1:
        candidate["selector"] = (
            writer["selector"]
            + torch.from_numpy(rng.normal(size=writer["selector"].shape) * 0.12 * scale).float()
        )
    else:
        # Smooth changes across adjacent frames in a joint's predicted movement.
        name = "transfer" if index % 4 == 2 else "pickup"
        matrix = writer[name].clone()
        view = matrix.view(len(matrix), DIM, -1, 6)
        t = np.linspace(0, 1, view.size(2))
        curve = np.sin(np.pi * t) ** 2 * np.cos(rng.integers(0, 3) * np.pi * t)
        delta = rng.normal(size=(1, 6)) * [0.003, 0.005, 0.005, 0.004, 0.004, 0.01]
        view[:, 0] += torch.from_numpy(scale * curve[:, None] * delta).float()
        candidate[name] = matrix
    return candidate


def _save(writer, file):
    import torch

    tmp = file.with_suffix(".tmp")
    torch.save(writer, tmp)
    tmp.replace(file)


def climb(pool):
    from . import sorting_generator as gen
    from .expanded_generator import load_generator
    from .sorting_motor import fit

    root, out = gen.ROOT, gen.BEST.parent
    out.mkdir(parents=True, exist_ok=True)
    if not (root / "manifest.json").exists():
        write_layouts(root)
    splits = _layouts(root)
    model = load_generator(gen.BASE)
    text = gen.embed_prompts([gen.PROMPT])
    start = time.monotonic()
    initial = root / "supervised.pt"
    if not initial.exists():
        _save(gen.train(model, fit()), initial)

    def export(writer):
        weights = gen.generate(model, text, writer)
        tmp = out / "new.safetensors"
        policy.save(tmp, weights)
        checksum = _hash(tmp)
        file = out / f"{checksum}.safetensors"
        tmp.replace(file)
        return file, checksum

    # Resume from the last complete comparison, including the exact policy hashes.
    state_file = out / "progress.json"
    history = json.loads(state_file.read_text()) if state_file.exists() else []
    checkpoint = out / history[-1]["checkpoint"] if history else initial
    writer = gen.load(checkpoint)
    if history:
        # The prompt classifier is trained separately from the motor projections.
        # Refit on resume so new task descriptions can reuse the same rollouts.
        writer["repeat"] = gen.fit_continuation()
    if gen.continuation(text, writer).item() <= 0:
        raise ValueError("The training prompt must generate an overhead-camera policy")
    incumbent = export(writer)
    if history and incumbent[1] != history[-1]["best"]:
        raise ValueError("Checkpoint no longer generates the same policy")
    _save(writer, gen.BEST)
    for lo in range(len(history) * BATCH, len(splits["train"]), BATCH):
        index = lo // BATCH
        challenger = propose(writer, index)
        candidate = export(challenger)
        batch = splits["train"][lo : lo + BATCH]
        pairs = list(pool.map(_trial, batch, repeat([incumbent, candidate])))
        control, trial = map(summarize, zip(*pairs, strict=True))
        accepted = (trial["success"], trial["reward"]) > (control["success"], control["reward"])
        _json(out / f"paired-{index:03}.json", {"policies": [incumbent[1], candidate[1]], "rows": pairs})
        if accepted:
            writer, incumbent = challenger, candidate
            checkpoint = out / f"accepted-{index:03}.pt"
            _save(writer, checkpoint)
            _save(writer, gen.BEST)
        result = {
            "batch": index,
            "through": lo + len(batch),
            "prompt": gen.PROMPT,
            "accepted": accepted,
            "checkpoint": str(checkpoint.relative_to(out)) if checkpoint != initial else "../supervised.pt",
            "best": incumbent[1],
            "control": control,
            "trial": trial,
        }
        history.append(result)
        _json(state_file, history)
        print(
            f"{time.monotonic() - start:.0f}s through {result['through']} "
            f"{control['success']} vs {trial['success']}, {control['mean_mm']:.3f} vs "
            f"{trial['mean_mm']:.3f} mm, accepted={accepted}",
            flush=True,
        )

    # The last export is frozen before any validation or test trials are run.
    if export(gen.load())[1] != incumbent[1]:
        raise ValueError("Saved writer produced different weights")
    final = out / "frozen.safetensors"
    final.write_bytes(incumbent[0].read_bytes())
    report = {"prompt": gen.PROMPT, "sha256": incumbent[1], "accepted": sum(r["accepted"] for r in history)}
    for split, layouts in splits.items():
        rows = []
        for lo in range(0, len(layouts), BATCH):
            path = out / f"frozen-{split}-{lo:05}.json"
            subset = layouts[lo : lo + BATCH]
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["sha256"] != incumbent[1] or [r["id"] for r in saved["rows"]] != [
                    t["id"] for t in subset
                ]:
                    raise ValueError("Invalid frozen results")
            else:
                chunk = [a for (a,) in pool.map(_trial, subset, repeat([(final, incumbent[1])]))]
                saved = {"sha256": incumbent[1], "rows": chunk}
                _json(path, saved)
            rows.extend(saved["rows"])
            report[split] = summarize(rows)
            _json(out / "frozen.json", report)
            print(f"{time.monotonic() - start:.0f}s frozen {split}", report[split], flush=True)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        climb(pool)
