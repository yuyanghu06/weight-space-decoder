"""Select an adapter generator by validation completions, then compare on fresh test starts."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from safetensors import safe_open
import torch

from .adapters import AdapterSchema, validate_adapter_header
from .multilayer_generator import digest, wrong_order
from .policy import Profile, SO101Policy
from .smolvla import smolvla_schema
from .so101 import JOINTS
from .synthetic_fit import PROFILE_PATH
from .synthetic_rollout import DRAW_SEEDS, play
from .synthetic_scene import FPS, FRAMES, WRIST_FRAMES, SyntheticScene

STARTS = {"val": 3, "test": 5}
SEED_BASE = {"val": 17_000_000, "test": 18_000_000}
SEED_STRIDE = 100
CONTROLS = ("correct", "mean", "wrong_description")


def write_json(path, data):
    """Save complete records so interrupted batches can be retried."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text())


def safe_name(name):
    return name not in (".", "..") and re.fullmatch(r"[a-zA-Z0-9_.-]+", name)


def load_settings(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [task["id"] for task in rows]
    if len(set(ids)) != len(rows) or not all(safe_name(name) for name in ids):
        raise ValueError("The task manifest needs unique file-safe IDs")
    selected = {
        split: [(i, task) for i, task in enumerate(rows) if task["split"] == split]
        for split in STARTS
    }
    for split, tasks in selected.items():
        if len(tasks) != 6 or len({task["group"] for _, task in tasks}) != 6:
            raise ValueError(f"Need six {split} settings, one from each task family")
        if not all(task["command"].strip() for _, task in tasks):
            raise ValueError(f"Keep the original command for each {split} setting")
        if tasks[-1][0] * SEED_STRIDE + STARTS[split] >= 1_000_000:
            raise ValueError(f"The {split} setting indexes exceed their paired seed range")
    return selected


def read_candidate_schema(path, legacy):
    with safe_open(str(path), framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
    if "schema" not in metadata:
        raise ValueError(f"Missing all-layer adapter schema for {path}")
    schema = AdapterSchema.from_dict(json.loads(metadata["schema"]))
    shapes = {layer.name: (layer.in_features, layer.out_features) for layer in schema.layers}
    required = {layer.name: (layer.in_features, layer.out_features) for layer in legacy.layers}
    if (
        (schema.base_model, schema.base_revision) != (legacy.base_model, legacy.base_revision)
        or not required.keys() < shapes.keys()
        or any(shapes[name] != shape for name, shape in required.items())
        or any(layer.rank != 32 for layer in schema.layers)
    ):
        raise ValueError(f"Expected the expanded rank-32 SmolVLA adapter schema for {path}")
    return schema


def verify_export(root, split, settings):
    """Bind each generated file to the task, description and checkpoint that produced it."""
    tasks = [task for _, task in settings]
    wrong = wrong_order(tasks)
    manifest = root / f"export-{split}.jsonl"
    contents = manifest.read_bytes()
    rows = [json.loads(line) for line in contents.splitlines() if line.strip()]
    indexed = {(row["method"], row["id"]): row for row in rows}
    expected = {(method, task["id"]) for method in CONTROLS for task in tasks}
    if len(indexed) != len(rows) or indexed.keys() != expected:
        raise ValueError(f"Export manifest must name each {split} task and control once: {manifest}")
    checkpoints = {row["checkpoint_sha256"] for row in rows}
    if len(checkpoints) != 1 or not re.fullmatch(r"[a-f0-9]{64}", next(iter(checkpoints))):
        raise ValueError(f"Export manifest must name one checkpoint hash: {manifest}")
    hashes = {}
    for method in CONTROLS:
        for i, task in enumerate(tasks):
            name = task["id"]
            row = indexed[method, name]
            relative = f"{method}/{name}.safetensors"
            description_id = {
                "correct": name, "wrong_description": tasks[wrong[i]]["id"], "mean": None,
            }[method]
            if (row["split"], row["adapter"], row["description_id"]) != (split, relative, description_id):
                raise ValueError(f"Unexpected {split} task or description for {root / relative}")
            adapter_hash = digest(root / relative)
            if row["adapter_sha256"] != adapter_hash:
                raise ValueError(f"Export adapter checksum disagrees: {root / relative}")
            hashes[method, name] = adapter_hash
    mean_hashes = {hashes["mean", task["id"]] for task in tasks}
    if len(mean_hashes) != 1:
        raise ValueError(f"Mean control uses different adapters across tasks: {manifest}")
    for i, task in enumerate(tasks):
        if hashes["wrong_description", task["id"]] != hashes["correct", tasks[wrong[i]]["id"]]:
            raise ValueError(f"Wrong-description adapter does not match its source task: {task['id']}")
    return {
        "manifest_sha256": sha256(contents).hexdigest(),
        "checkpoint_sha256": next(iter(checkpoints)),
    }, hashes


def record_matches(records, seeds):
    return (
        [record["seed"] for record in records] == seeds
        and all(
            record["metrics"]["frames"] == FRAMES
            and type(record["metrics"]["success"]) is bool
            and len(record["states_rad"]) == len(record["targets_rad"]) == len(record["object_xyz"]) == FRAMES
            and type(record["clipped_joint_values"]) is int
            and 0 <= record["clipped_joint_values"] <= FRAMES * len(JOINTS)
            for record in records
        )
    )


class Rollouts:
    """Load SmolVLA only if a rollout is missing, and share it across both splits."""

    def __init__(self, settings, device, schema, legacy):
        self.settings = settings
        self.device = device
        self.schema = schema
        self.legacy = legacy
        self.runner = None
        self.swap = None

    def run(self, adapter, task, scenes, seeds):
        if self.runner is None:
            from .full_adapter import FullAdapterSwap

            self.runner = SO101Policy(self.settings, device=self.device, num_steps=1)
            self.swap = FullAdapterSwap(self.runner.policy)
        self.swap.load(adapter)
        for scene, seed in zip(scenes, seeds, strict=True):
            scene.reset_episode(seed)
        return play(self.runner, task, scenes, frames=FRAMES)

    def split(self, split, tasks, methods, output, export_hashes):
        adapters = {}
        totals = {
            method: {"successes": 0, "trials": 0, "clipped_joint_values": 0}
            for method in methods
        }
        for method, folder in methods.items():
            schema = self.legacy if method == "original_v3" else self.schema
            for _, task in tasks:
                name = task["id"]
                adapter = folder / f"{name}.safetensors"
                validate_adapter_header(adapter, schema)
                checksum = digest(adapter) if method == "original_v3" else export_hashes[method, name]
                adapters[method, name] = adapter, checksum

        trials = []
        for index, task in tasks:
            name = task["id"]
            first_seed = SEED_BASE[split] + index * SEED_STRIDE
            seeds = list(range(first_seed, first_seed + STARTS[split]))
            with ExitStack() as stack:
                scenes = None
                for method in methods:
                    adapter, adapter_hash = adapters[method, name]
                    path = output / "records" / split / method / f"{name}.json"
                    identity = {"task": task, "seeds": seeds, "adapter_sha256": adapter_hash}
                    if path.exists():
                        evidence = read_json(path)
                        if any(evidence[key] != value for key, value in identity.items()):
                            raise ValueError(f"Saved rollout inputs changed for {path}")
                        records = evidence["records"]
                        if not record_matches(records, seeds):
                            raise ValueError(f"Saved rollout is incomplete for {path}")
                    else:
                        if scenes is None:
                            scenes = [stack.enter_context(SyntheticScene(task, seed)) for seed in seeds]
                        records = self.run(adapter, task, scenes, seeds)
                        if not record_matches(records, seeds):
                            raise ValueError(f"Unexpected rollout shape for {task['id']} ({method})")
                        write_json(path, dict(identity, records=records))
                    trace_hash = digest(path)
                    subtotal = totals[method]
                    for record in records:
                        metrics = record["metrics"]
                        clipped = record["clipped_joint_values"]
                        subtotal["successes"] += int(metrics["success"])
                        subtotal["trials"] += 1
                        subtotal["clipped_joint_values"] += clipped
                        trials.append({
                            "method": method, "id": name, "group": task["group"],
                            "seed": record["seed"], "success": metrics["success"],
                            "metrics": metrics, "clipped_joint_values": clipped,
                            "adapter_sha256": adapter_hash, "trace": str(path.relative_to(output)),
                            "trace_sha256": trace_hash,
                        })
                    count = sum(record["metrics"]["success"] for record in records)
                    print(f"{split} {method} {name}: {count}/{len(seeds)}", flush=True)
        return {"methods": totals, "trials": trials}


def reinforced_export(root, checkpoint_hash, split, settings):
    export, hashes = verify_export(root, split, settings)
    if export["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"Reinforced {split} exports do not match the reinforcement checkpoint")
    return export, {("reinforced", task["id"]): hashes["correct", task["id"]] for _, task in settings}


def evaluate(tasks, candidate_root, output, candidate, device, profile, original_v3=None,
             validation_only=False, reinforced=None):
    if (not candidate or len(set(candidate)) != len(candidate)
        or not all(safe_name(name) and name not in {"original_v3", "reinforced"} for name in candidate)):
        raise ValueError("Supply distinct file-safe candidate names")
    selected = load_settings(tasks)
    legacy = smolvla_schema(16, full=True)
    first_validation_id = selected["val"][0][1]["id"]
    schema = read_candidate_schema(
        candidate_root / candidate[0] / "correct" / f"{first_validation_id}.safetensors", legacy
    )
    settings = Profile.load(profile)
    if (settings.units != "radians" or settings.fps != FPS
        or settings.chunk_size != 50 or list(settings.cameras) != ["wrist"]):
        raise ValueError("Expected a 30 Hz radian profile with one wrist camera and 50-step chunks")
    plan = {
        "version": 2, "tasks_sha256": digest(tasks), "profile_sha256": digest(profile),
        "schema": schema.to_dict(), "original_v3_schema": legacy.to_dict(),
        "device": device, "candidate_order": list(candidate),
        "starts": STARTS, "seed_base": SEED_BASE, "seed_stride": SEED_STRIDE,
        "frames": FRAMES, "fps": FPS, "joint_names": list(JOINTS),
        "wrist_frames": list(WRIST_FRAMES), "draw_seeds": list(DRAW_SEEDS),
    }
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.exists():
        if read_json(plan_path) != plan:
            raise ValueError(f"Evaluation settings changed for {output}")
    else:
        write_json(plan_path, plan)
    rollouts = Rollouts(settings, device, schema, legacy)
    validation_exports = {}
    validation_hashes = {}
    for name in candidate:
        provenance, hashes = verify_export(candidate_root / name, "val", selected["val"])
        validation_exports[name] = provenance
        validation_hashes.update({
            (name, task["id"]): hashes["correct", task["id"]] for _, task in selected["val"]
        })
    validation = rollouts.split(
        "val", selected["val"], {name: candidate_root / name / "correct" for name in candidate},
        output, validation_hashes,
    )
    validation["exports"] = validation_exports
    # max keeps the first candidate when completion counts tie.
    winner = max(candidate, key=lambda name: validation["methods"][name]["successes"])
    summary_path = output / "summary.json"
    summary = dict(
        plan, selected_candidate=winner,
        selection_rule=("Previously selected on validation starts. Recheck the frozen checkpoint."
                        if len(candidate) == 1 else "Most validation completions. Ties use the supplied candidate order."),
        validation=validation, test=None,
    )
    previous = {}
    if summary_path.exists():
        previous = read_json(summary_path)
        if previous["selected_candidate"] != winner or previous["validation"] != validation:
            raise ValueError("Saved validation selection or evidence changed")
        summary["test"] = previous["test"]
    # Keep the supervised winner fixed. The reinforcement run can only be a
    # continuation of that checkpoint and is compared on identical starts.
    if reinforced is not None:
        state = torch.load(reinforced, weights_only=True, map_location="cpu", mmap=True)
        parent = validation_exports[winner]["checkpoint_sha256"]
        if state.get("rl_provenance", {}).get("parent_sha256") != parent or state.get("rl_step", 0) < 1:
            raise ValueError("Reinforcement must continue the supervised validation winner")
        rl_root = candidate_root / reinforced.stem
        rl_digest = digest(reinforced)
        export, hashes = reinforced_export(rl_root, rl_digest, "val", selected["val"])
        comparison = rollouts.split("val", selected["val"], {"reinforced": rl_root / "correct"}, output, hashes)
        summary["reinforced"] = {
            "steps": state["rl_step"], "parent_sha256": parent, "checkpoint_sha256": rl_digest,
            "validation": dict(comparison, export=export),
        }
    if ("reinforced" in previous or summary["test"] is not None) and (
        previous.get("reinforced") != summary.get("reinforced")
    ):
        raise ValueError("Saved reinforcement comparison changed")
    write_json(summary_path, summary)
    if not validation_only:
        test_export, test_hashes = verify_export(candidate_root / winner, "test", selected["test"])
        if test_export["checkpoint_sha256"] != validation_exports[winner]["checkpoint_sha256"]:
            raise ValueError("Selected candidate's validation and test exports use different checkpoints")
        test_methods = {name: candidate_root / winner / name for name in CONTROLS}
        test_methods["original_v3"] = original_v3 or candidate_root / "original_v3"
        if reinforced is not None:
            rl_export, hashes = reinforced_export(rl_root, rl_digest, "test", selected["test"])
            test_methods["reinforced"] = rl_root / "correct"
            test_hashes.update(hashes)
        test = rollouts.split("test", selected["test"], test_methods, output, test_hashes)
        test["export"] = test_export
        if reinforced is not None:
            test["reinforced_export"] = rl_export
        if summary["test"] is not None and summary["test"] != test:
            raise ValueError("Saved test evidence changed")
        summary["test"] = test
        write_json(summary_path, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tasks", "candidate_root", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--candidate", nargs="+", required=True, help="Candidate names, in tie-break order")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--original-v3", type=Path, help="Folder containing v3 test adapters")
    parser.add_argument("--reinforced", type=Path, help="Second-stage checkpoint to compare with its supervised parent")
    parser.add_argument("--validation-only", action="store_true")
    torch.set_num_threads(4)
    result = evaluate(**vars(parser.parse_args()))
    print(json.dumps({"selected_candidate": result["selected_candidate"],
                      "validation": result["validation"]["methods"],
                      "test": result["test"]["methods"] if result["test"] else None}), flush=True)
