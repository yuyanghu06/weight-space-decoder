"""Compare each enrolled VLA and its generated versions on the same fresh starts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import load

from . import (
    vla_archive,
    vla_archive_eval,
    vla_archive_language,
    vla_climb,
    vla_generator,
    vla_policy,
    vla_runtime,
)

ROOT = Path(".runs/vla")


def _read(path):
    return json.loads(path.read_text())


def _frozen(climb, source):
    history = _read(climb / "history.json")
    config = _read(climb / "config.json")
    fit = _read(source.with_suffix(".json"))
    best = climb / "best.pt"
    if not history["converged"]:
        raise ValueError("Finish hill climbing before opening held-out descriptions")
    if vla_climb._digest(best) != history["best_sha256"]:
        raise ValueError("Changed final generator")
    if not fit["sha256"] == config["source_sha256"] == vla_climb._digest(source):
        raise ValueError("Fit report and hill-climbing source do not match")
    writer = vla_generator.load(best)
    if not writer.converged:
        raise ValueError("Expected a converged supervised writer")
    return writer, fit, history["best_sha256"], config["system"]


def _seeds(index, size, offset, count):
    # The first 2 billion seeds contain the demonstrations and screening trials.
    # Stride by the full archive size so different shards always agree on starts.
    start = 2_000_000_000 + index + size * offset
    return list(range(start, start + size * count, size))


def _requests(record, training, seen):
    familiar = vla_archive_language.prompts(record, "train")[0]
    held_out = vla_archive_language.prompts(record, "test")
    if familiar not in training or any(s.casefold().strip() in seen for s in held_out):
        raise ValueError(f"Incorrect familiar or held-out wording for {record.id}")
    return {
        "familiar": familiar,
        **{f"unseen-{i}": p for i, p in enumerate(held_out, 1)},
    }


def _exports(folder, writer, requests, identity):
    """Generate once per prompt before simulation. Resume from the saved files."""
    manifest = folder / "requests.json"
    if manifest.exists():
        hashes = _read(manifest)["sha256"]
        if set(hashes) != set(requests):
            raise ValueError("Different set of saved policy files")
    else:
        policies = vla_generator.generate(writer, list(requests.values()))
        hashes = {
            name: vla_climb._archive(folder / "policies", policy)
            for name, policy in zip(requests, policies, strict=True)
        }
    vla_climb._write(manifest, {**identity, "prompts": requests, "sha256": hashes})
    return hashes


def _load(path, digest, channels):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed policy at {path}")
    packed = load(raw)
    state, projection = vla_policy.unpack(packed)
    if not torch.equal(projection, channels):
        raise ValueError(f"Different frozen camera projection at {path}")
    return packed, vla_generator.flatten(state)


def _simulate(path, record, seeds, system, weights, digest):
    instruction, order = vla_archive_eval._command(record)
    if path.exists():
        rows = _read(path)
    else:
        trials = [
            vla_runtime.Trial(
                record.group, record.task, seed, weights, instruction, order
            )
            for seed in seeds
        ]
        rows = vla_runtime.evaluate_trials(trials, system)
        for row in rows:
            row["sha256"] = digest
    for seed, row in zip(seeds, rows, strict=True):
        scored = vla_runtime._result(record.group, row["metrics"], order)
        if not (
            row["seed"] == seed
            and row["system"] == system
            and row["instruction"] == instruction
            and row["sha256"] == digest
            and row["success"] is scored["success"]
            and row["reward"] == scored["reward"]
        ):
            raise ValueError(
                f"Trial does not match the policy, seed, instruction or outcome at {path}"
            )
    vla_climb._write(path, rows)
    return [row["success"] for row in rows]


def run(
    climb=ROOT / "climb",
    source=ROOT / "supervised.pt",
    *,
    archive=None,
    count=5,
    offset=0,
    shard=0,
    shards=1,
):
    """Shards partition enrolled settings. Every condition sees the same starts."""
    if count < 1 or offset < 0 or not 0 <= shard < shards:
        raise ValueError(
            "Expected positive count, nonnegative offset and a zero-based shard"
        )
    torch.set_num_threads(1)
    writer, fit, final, system = _frozen(climb, source)
    coverage = fit["archive"]
    archive = archive or Path(coverage["folder"])
    included = coverage["included"]
    records = vla_archive.records()
    enrolled = [(i, r) for i, r in enumerate(records) if r.id in included]
    if (
        not enrolled
        or len(enrolled) != coverage["accepted"]
        or len(enrolled) != len(included)
    ):
        raise ValueError("Expected every enrolled specialist in the training archive")
    seen = {
        phrase.casefold().strip()
        for split in fit["descriptions"].values()
        for phrases in split.values()
        for phrase in phrases
    }
    folder = climb / f"archive-test-{offset}-{count}"
    study = {
        "source_sha256": fit["sha256"],
        "final_sha256": final,
        "system": system,
        "shard": shard,
        "shards": shards,
        "enrolled": len(enrolled),
    }
    simulation, errors = [], []
    for index, record in enrolled[shard::shards]:
        digest = vla_archive_eval.accepted(archive, record)
        if not digest or included[record.id] != {
            "group": record.group,
            "sha256": digest,
        }:
            raise ValueError(f"Missing or changed enrollment evidence for {record.id}")
        requests = _requests(record, fit["descriptions"]["train"][record.id], seen)
        seeds = _seeds(index, len(records), offset, count)
        if set(seeds).intersection(record.seeds) or set(seeds).intersection(
            vla_archive_eval._seeds(record)
        ):
            raise ValueError("Test starts overlap a demonstration or a screening trial")
        destination = folder / record.id
        identity = {
            "teacher_id": record.id,
            "group": record.group,
            "teacher_sha256": digest,
            "source_sha256": fit["sha256"],
            "final_sha256": final,
            "system": system,
            "seeds": seeds,
        }
        hashes = _exports(destination, writer, requests, identity)
        # Load the specialist for comparison only. It cannot condition generation.
        teacher, reference = _load(
            archive / f"{record.id}.safetensors", digest, writer.channels
        )
        baseline = _simulate(
            destination / "teacher.json", record, seeds, system, teacher, digest
        )
        label = {"teacher_id": record.id, "group": record.group}
        simulation.append(
            {
                **label,
                "condition": "teacher",
                "sha256": digest,
                "successes": sum(baseline),
                "trials": count,
            }
        )
        for name, prompt in requests.items():
            hashed = hashes[name]
            path = destination / "policies" / f"{hashed}.safetensors"
            policy, predicted = _load(path, hashed, writer.channels)
            request = {**label, "condition": name, "prompt": prompt, "sha256": hashed}
            error = predicted - reference
            errors.append(
                {
                    **request,
                    "teacher_sha256": digest,
                    "mae": float(error.abs().mean()),
                    "mse": float(error.square().mean()),
                    "normalized_mse": float(
                        (error / writer.decoder.units).square().mean()
                    ),
                }
            )
            outcomes = _simulate(
                destination / f"{name}.json", record, seeds, system, policy, hashed
            )
            simulation.append(
                {
                    **request,
                    "successes": sum(outcomes),
                    "trials": count,
                    "lost_vs_teacher": sum(
                        a and not b for a, b in zip(baseline, outcomes, strict=True)
                    ),
                    "gained_vs_teacher": sum(
                        b and not a for a, b in zip(baseline, outcomes, strict=True)
                    ),
                }
            )
            print(record.id, name, sum(outcomes), "of", count, flush=True)
    report = {**study, "results": simulation}
    prefix = f"shard-{shard:04d}-of-{shards:04d}"
    vla_climb._write(folder / f"{prefix}-simulation.json", report)
    vla_climb._write(
        folder / f"{prefix}-weight-errors.json", {**study, "results": errors}
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--climb", type=Path, default=ROOT / "climb")
    parser.add_argument("--source", type=Path, default=ROOT / "supervised.pt")
    parser.add_argument(
        "--archive",
        type=Path,
        help="Override the specialist directory in the fit report",
    )
    parser.add_argument("--count", type=int, default=5, help="Fresh starts per setting")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0, help="Zero-based shard to run")
    parser.add_argument("--shards", type=int, default=1)
    run(**vars(parser.parse_args()))
