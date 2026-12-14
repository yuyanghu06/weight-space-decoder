"""Check a single archived setting's fitted VLA on five fresh physical starts."""

import json
from contextlib import ExitStack
from hashlib import sha256

from safetensors.torch import load

from . import vla_archive, vla_language, vla_policy, vla_runtime

COUNT = 5
REQUIRED = 4
RETRIES = (("position", 0.0), ("steady", 64.0))


def _seeds(record):
    # Across the 592 settings the first demonstration seeds are at least 998
    # apart. This offset places each set of five checks outside the archives.
    first = 800_000_000 + record.seeds[0]
    return range(first, first + COUNT)


def _policy(folder, record):
    path = folder / f"{record.id}.safetensors"
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    fit = json.loads(path.with_suffix(".json").read_text())
    if not (
        fit["teacher_id"] == record.id
        and fit["group"] == record.group
        and fit["converged"] is True
        and fit["sha256"] == digest
    ):
        raise ValueError("Expected the unchanged, converged VLA for this setting")
    for split, expected in (("train", record.seeds[:40]), ("guard", record.seeds[40:])):
        rows = fit[split]
        if (
            len(rows) != len(expected)
            or {row["seed"] for row in rows} != set(expected)
            or any(row["archive_id"] != record.id for row in rows)
        ):
            raise ValueError(f"Expected the original {split} split for {record.id}")
    if set(record.seeds).intersection(_seeds(record)):
        raise ValueError(
            "Simulation seeds must be separate from the archived demonstrations"
        )
    weights = load(raw)
    vla_policy.unpack(weights)
    return digest, weights


def _command(record):
    order = tuple(record.task["colors"]) if record.group == "sort" else ()
    return vla_language.commands(record.group, order)[0], order


def check(folder, record):
    """Freeze the model before constructing scenes. No state or task labels reach it."""
    digest, weights = _policy(folder, record)
    system = vla_policy.DEFAULT_SYSTEM
    instruction, order = _command(record)
    text = vla_runtime._language(system, [instruction])
    seeds = _seeds(record)
    with ExitStack() as stack:
        sims = [stack.enter_context(vla_archive.scene(record, s)) for s in seeds]
        rows = vla_runtime._run(
            sims, [weights] * COUNT, text[system], [text[instruction]] * COUNT
        )
    for seed, row in zip(seeds, rows, strict=True):
        row.update(vla_runtime._result(record.group, row["metrics"], order))
        row.update(seed=seed, sha256=digest, system=system, instruction=instruction)
    successes = sum(row["success"] for row in rows)
    report = {
        "teacher_id": record.id,
        "group": record.group,
        "split": "guard",
        "sha256": digest,
        "successes": successes,
        "trials": rows,
    }
    path = folder / "simulation" / f"{record.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
    return successes


def verified_result(folder, record):
    """Return the digest and measured wins, including an honest zero out of five."""
    path = folder / "simulation" / f"{record.id}.json"
    try:
        evidence = json.loads(path.read_text())
        digest, _ = _policy(folder, record)
        if not (
            evidence["teacher_id"] == record.id
            and evidence["group"] == record.group
            and evidence["split"] == "guard"
            and evidence["sha256"] == digest
        ):
            return None
        instruction, order = _command(record)
        wins = 0
        for seed, row in zip(_seeds(record), evidence["trials"], strict=True):
            measured = vla_runtime._result(record.group, row["metrics"], order)
            if not (
                row["seed"] == seed
                and row["sha256"] == digest
                and row["system"] == vla_policy.DEFAULT_SYSTEM
                and row["instruction"] == instruction
                and row["success"] is measured["success"]
                and row["reward"] == measured["reward"]
                and row["metrics"] == measured["metrics"]
            ):
                return None
            wins += measured["success"]
        return (digest, wins) if wins == evidence["successes"] else None
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None


def accepted(folder, record):
    """Return the current file's digest only for four or more wins on all five checks."""
    result = verified_result(folder, record)
    return result[0] if result and result[1] >= REQUIRED else None


def failed_attempts(root, record):
    """Distinguish settings that missed every screen from unfinished training."""
    attempts = {}
    for name, folder in [("motion", root), *((key, root / key) for key, _ in RETRIES)]:
        result = verified_result(folder, record)
        if result is None or result[1] >= REQUIRED:
            return None
        attempts[name] = {"sha256": result[0], "successes": result[1]}
    return attempts
