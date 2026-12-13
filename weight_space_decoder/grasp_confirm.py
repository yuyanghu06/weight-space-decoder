"""Compare frozen 96-score generators on 60 fresh simulator validation starts."""

import argparse
import math
from pathlib import Path

import torch

from .adapters import AdapterSchema
from .multilayer_evaluate import SEED_STRIDE, write_json
from .multilayer_generator import digest, network_from_checkpoint
from .multilayer_validation import Validation
from .smolvla import BASE_MODEL, BASE_REVISION
from .synthetic_rollout import DRAW_SEEDS
from .synthetic_scene import FPS, FRAMES, WRIST_FRAMES

SEED_BASE = 85_000_000
STARTS = 10
STARTS_PER_BATCH = 5
SCORE_WIDTH = 96


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _inspect(checkpoints, source_hashes):
    """Verify each checkpoint without keeping its mapped tensors alive."""
    reference = None
    manifest = {}
    for path in checkpoints:
        identity = _identity(path)
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        schema = AdapterSchema.from_dict(saved["schema"])
        if (saved.get("size") != "billion" or saved["output_width"] != SCORE_WIDTH
                or saved["network_config"]["output_width"] != SCORE_WIDTH
                or saved["network_config"]["layers"] != len(schema.layers)
                or schema.base_model != BASE_MODEL or schema.base_revision != BASE_REVISION
                or len(schema.layers) != 305 or any(layer.rank != 32 for layer in schema.layers)):
            raise ValueError(f"{path}: expected the full rank-32 SmolVLA schema and 96-score generator")
        if any(saved["hashes"].get(key) != value for key, value in source_hashes.items()):
            raise ValueError(f"{path}: checkpoint does not match source files")
        inputs = (schema, saved["space_sha256"], saved["hashes"], saved["train_ids"], saved["teacher_sha256"])
        if reference is None:
            reference = inputs
        elif inputs != reference:
            raise ValueError(f"{path}: checkpoints use different schemas, basis files or training sources")
        checksum = digest(path)
        if _identity(path) != identity:
            raise ValueError(f"{path}: checkpoint changed during verification")
        manifest[path.name] = {"file": str(path), "resolved_file": str(path.resolve()),
                               "sha256": checksum, "identity": identity}
        del saved
    return reference, manifest


def run(source, output, *, checkpoint, profile, scratch, device="cpu", seed_base=SEED_BASE):
    if type(seed_base) is not int or seed_base < SEED_BASE:
        raise ValueError("Use a fresh confirmation seed base of at least 85000000")
    destination = output / "summary.json"
    if destination.exists():
        raise FileExistsError(f"Choose a new confirmation output: {destination}")
    checkpoints = list(checkpoint)
    if (not checkpoints or len({path.name for path in checkpoints}) != len(checkpoints)
            or len({path.parent.resolve() for path in checkpoints}) != 1):
        raise ValueError("Supply unique checkpoint names in one directory alongside space/")
    paths = {"tasks": source / "tasks.jsonl", "capabilities": source / "capabilities.jsonl",
             "vectors": source / "capabilities.pt", "hints": source / "text.pt"}
    source_hashes = {key: digest(path) for key, path in paths.items()}
    (schema, basis_hashes, input_hashes, train_ids, _), manifest = _inspect(checkpoints, source_hashes)
    basis_root = checkpoints[0].parent / "space"
    space = [basis_root / f"{i:04d}.safetensors" for i in range(len(schema.layers))]
    if [digest(path) for path in space] != basis_hashes:
        raise ValueError("Shared basis files do not match the checkpoints")
    validator = Validation(paths["tasks"], paths["capabilities"], paths["vectors"], profile, device, scratch,
                           first_seed_base=seed_base, starts=STARTS, starts_per_batch=STARTS_PER_BATCH)
    settings = {task["id"]: list(range(seed_base + index * SEED_STRIDE, seed_base + index * SEED_STRIDE + STARTS))
                for index, task in validator.settings}
    if len(settings) != 6 or settings.keys() & set(train_ids):
        raise ValueError("Expected six held-out validation settings")
    expected = [(name, seed) for name, seeds in settings.items() for seed in seeds]
    summary = {
        "split": "val", "device": device, "starts": STARTS, "starts_per_batch": STARTS_PER_BATCH,
        "seed_base": seed_base, "seed_stride": SEED_STRIDE, "settings": settings,
        "fps": FPS, "frames": FRAMES, "wrist_frames": list(WRIST_FRAMES),
        "actions_per_observation": 50, "draw_seeds": list(DRAW_SEEDS), "score_width": SCORE_WIDTH,
        "schema": schema.to_dict(), "source_sha256": input_hashes, "profile_sha256": digest(profile),
        "space_sha256": basis_hashes,
        "checkpoints": {name: {key: value for key, value in entry.items() if key != "identity"}
                        for name, entry in manifest.items()},
        "results": {}, "complete": False,
    }
    write_json(destination, summary)
    layouts = None
    for path in checkpoints:
        entry = manifest[path.name]
        if _identity(path) != entry["identity"]:
            raise ValueError(f"{path}: checkpoint changed before evaluation")
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        model = network_from_checkpoint(saved, device)
        del saved
        trial = validator.evaluate(model, schema, space)
        del model
        if _identity(path) != entry["identity"]:
            raise ValueError(f"{path}: checkpoint changed during evaluation")
        records = trial["records"]
        starts = [(record["metrics"]["start_xyz_m"], record["metrics"]["goal_xy_m"]) for record in records]
        if ([(record["id"], record["seed"]) for record in records] != expected
                or trial["trials"] != len(expected)
                or any(record["metrics"]["frames"] != FRAMES for record in records)
                or trial["successes"] != sum(record["metrics"]["success"] for record in records)
                or not math.isfinite(trial["mean_reward"])
                or (layouts is not None and starts != layouts)):
            raise ValueError(f"{path}: confirmation evidence does not match the paired settings")
        layouts = starts
        summary["results"][path.name] = trial
        summary["complete"] = len(summary["results"]) == len(checkpoints)
        write_json(destination, summary)
        print(f"{path.name}: {trial['successes']}/{trial['trials']} validation completions", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", nargs="+", required=True, type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--seed-base", type=int, default=SEED_BASE,
                        help="Starting seed for confirmation, e.g. 86000000 for another set of starts")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
