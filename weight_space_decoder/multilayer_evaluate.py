"""Select an adapter generator by validation completions, then compare on fresh test starts."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import warnings

from safetensors import safe_open
import torch

from .adapters import AdapterSchema, validate_adapter_header
from .multilayer_generator import digest, wrong_order
from .multilayer_reward import reward
from .policy import Profile, SO101Policy
from .smolvla import smolvla_schema
from .so101 import JOINTS
from .synthetic_fit import PROFILE_PATH
from .synthetic_rollout import DRAW_SEEDS, play
from .synthetic_scene import FPS, FRAMES, SyntheticScene

STARTS = {"val": 3, "test": 5}
SEED_BASE = {"val": 17_000_000, "test": 18_000_000}
SEED_STRIDE = 100
CONTROLS = ("correct", "mean", "wrong_description")
OBSERVATION_INTERVALS = (10, 50)
ROLLOUT_DEFAULTS = {
    "actions_per_observation": 50, "plan_retention": 0.0, "retain_gripper": False, "aligned_refresh": False,
}


def observation_options(actions_per_observation, plan_retention=0.0, retain_gripper=False, aligned_refresh=False):
    """Keep the original 50-step call and saved evidence unchanged."""
    if type(actions_per_observation) is not int or actions_per_observation not in OBSERVATION_INTERVALS:
        raise ValueError("Use 10 or 50 actions per observation")
    if not 0 <= plan_retention <= 1:
        raise ValueError("Plan retention must be between 0 and 1")
    options = {} if actions_per_observation == 50 else {"actions_per_observation": actions_per_observation}
    if plan_retention or retain_gripper:
        if actions_per_observation != 10:
            raise ValueError("Plan retention requires a 10-action observation interval")
        options.update(plan_retention=plan_retention, retain_gripper=retain_gripper)
    if aligned_refresh:
        if actions_per_observation != 10:
            raise ValueError("Aligned refresh requires a 10-action observation interval")
        options["aligned_refresh"] = True
    return options


def add_plan_arguments(parser):
    parser.add_argument("--plan-retention", type=float, default=0.0,
                        help="Fraction of the original 50-action arm plan to keep at each 10-action refresh")
    parser.add_argument("--retain-gripper", action="store_true",
                        help="Keep the original gripper trajectory at 10-action refreshes")
    parser.add_argument("--aligned-refresh", action="store_true",
                        help="Use the current 10-action segment of each refreshed 50-action prediction")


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


def original_v3_hashes(tasks, root, settings, result=None):
    """Check each test adapter against the original v3 export for its own description."""
    if result is None:
        candidates = [tasks.parent / "continued" / "result.json"]
        if root.parent.name == "comparison":
            candidates.append(root.parent.parent / "result.json")
        result = next((path for path in candidates if path.is_file()), None)
    expected = {}
    if result is not None:
        from .synthetic_train import PARENT

        reference = read_json(result)
        examples = reference["scores"]["test"]["original_v3"]["examples"]
        expected = {row["id"]: row["adapter_sha256"] for row in examples}
        if (reference["parent_sha256"] != PARENT or len(expected) != len(examples)
                or expected.keys() != {task["id"] for _, task in settings}
                or any(row["description_id"] != row["id"] for row in examples)):
            raise ValueError(f"Original v3 reference differs from the test settings: {result}")
    else:
        warnings.warn("No original v3 result.json found. Supply --original-v3-result to verify adapter hashes.",
                      stacklevel=2)
    hashes = {}
    for _, task in settings:
        name = task["id"]
        actual = digest(root / f"{name}.safetensors")
        if result is not None and expected[name] != actual:
            raise ValueError(f"Original v3 adapter checksum disagrees for {name}: {result}")
        hashes["original_v3", name] = actual
    return hashes


def reinforcement_inputs(checkpoint, plan):
    """Check reward-training settings before starting a potentially expensive rollout."""
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    provenance = state.get("rl_provenance", {})
    for key, default in ROLLOUT_DEFAULTS.items():
        if provenance.get(key, default) != plan.get(key, default):
            raise ValueError(f"Reinforcement rollout settings differ from evaluation: {key}")
    return provenance.get("parent_sha256"), state.get("rl_step", 0)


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

    def __init__(self, settings, device, schema, legacy, plan):
        self.settings = settings
        self.device = device
        self.schema = schema
        self.legacy = legacy
        self.plan = plan
        self.runner = None
        self.swap = None

    def run(self, adapter, task, scenes, seeds, **options):
        if self.runner is None:
            from .full_adapter import FullAdapterSwap

            self.runner = SO101Policy(self.settings, device=self.device, num_steps=1)
            self.swap = FullAdapterSwap(self.runner.policy)
        self.swap.load(adapter)
        for scene, seed in zip(scenes, seeds, strict=True):
            scene.reset_episode(seed)
        return play(self.runner, task, scenes, frames=FRAMES, **options)

    def method_settings(self, split, method):
        """Apply the same blend to every refreshed method, skipping native 50-action controls."""
        if self.plan["version"] == 2:
            return {}
        interval = self.plan["actions_per_observation"]
        if split == "test" and method in {"original_v3", "mean", "wrong_description"}:
            interval = self.plan["control_actions_per_observation"]
            if method == "original_v3":
                interval = self.plan.get("v3_actions_per_observation", interval)
        settings = {"actions_per_observation": interval}
        if self.plan["version"] >= 4:
            settings.update(plan_retention=self.plan["plan_retention"] if interval == 10 else 0.0,
                            retain_gripper=self.plan["retain_gripper"] if interval == 10 else False)
        if self.plan.get("aligned_refresh"):
            settings["aligned_refresh"] = interval == 10
        return settings

    def split(self, split, tasks, methods, output, export_hashes):
        adapters = {}
        settings = {method: self.method_settings(split, method) for method in methods}
        totals = {
            method: {"successes": 0, "trials": 0, "clipped_joint_values": 0, **settings[method]}
            for method in methods
        }
        for method, folder in methods.items():
            schema = self.legacy if method == "original_v3" else self.schema
            for _, task in tasks:
                name = task["id"]
                adapter = folder / f"{name}.safetensors"
                validate_adapter_header(adapter, schema)
                adapters[method, name] = adapter, export_hashes[method, name]

        trials = []
        for index, task in tasks:
            name = task["id"]
            first_seed = self.plan["seed_base"][split] + index * SEED_STRIDE
            seeds = list(range(first_seed, first_seed + STARTS[split]))
            with ExitStack() as stack:
                scenes = None
                for method in methods:
                    adapter, adapter_hash = adapters[method, name]
                    path = output / "records" / split / method / f"{name}.json"
                    options = settings[method]
                    identity = {"task": task, "seeds": seeds, "adapter_sha256": adapter_hash}
                    if path.exists():
                        evidence = read_json(path)
                        if (any(evidence.get(key, default) != options.get(key, default)
                                for key, default in ROLLOUT_DEFAULTS.items())
                                or any(evidence[key] != value for key, value in identity.items())):
                            raise ValueError(f"Saved rollout inputs changed for {path}")
                        records = evidence["records"]
                        if not record_matches(records, seeds):
                            raise ValueError(f"Saved rollout is incomplete for {path}")
                    else:
                        if scenes is None:
                            scenes = [stack.enter_context(SyntheticScene(task, seed)) for seed in seeds]
                        call = observation_options(**options) if options else {}
                        records = self.run(adapter, task, scenes, seeds, **call)
                        if not record_matches(records, seeds):
                            raise ValueError(f"Unexpected rollout shape for {task['id']} ({method})")
                        saved = options if self.plan["version"] >= 4 else call
                        write_json(path, dict(identity, records=records, **saved))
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
                        if self.plan["version"] >= 3:
                            trials[-1].update(reward=reward(task, metrics), **options)
                    count = sum(record["metrics"]["success"] for record in records)
                    print(f"{split} {method} {name}: {count}/{len(seeds)}", flush=True)
        if self.plan["version"] >= 3:
            for method, total in totals.items():
                values = [t["reward"] for t in trials if t["method"] == method]
                total["mean_reward"] = math.fsum(values) / len(values)
        return {"methods": totals, "trials": trials}


def reinforced_export(root, checkpoint_hash, split, settings):
    export, hashes = verify_export(root, split, settings)
    if export["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"Reinforced {split} exports do not match the reinforcement checkpoint")
    return export, {("reinforced", task["id"]): hashes["correct", task["id"]] for _, task in settings}


def evaluate(tasks, candidate_root, output, candidate, device, profile, original_v3=None,
             validation_only=False, reinforced=None, *, actions_per_observation=50,
             control_actions_per_observation=None, test_seed_base=None,
             plan_retention=0.0, retain_gripper=False, v3_actions_per_observation=None, aligned_refresh=False,
             original_v3_result=None):
    if control_actions_per_observation is None:
        control_actions_per_observation = actions_per_observation
    if v3_actions_per_observation is None:
        # V3 keeps its native plan unless explicitly included in the alignment experiment.
        v3_actions_per_observation = 50 if aligned_refresh else control_actions_per_observation
    observation_options(actions_per_observation, plan_retention, retain_gripper, aligned_refresh)
    observation_options(control_actions_per_observation)
    observation_options(v3_actions_per_observation)
    seeds = SEED_BASE.copy()
    if test_seed_base is not None:
        if type(test_seed_base) is not int or test_seed_base < SEED_BASE["test"] + 1_000_000:
            raise ValueError("Choose a fresh test seed base after the previous validation and test ranges")
        seeds["test"] = test_seed_base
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
        "starts": STARTS, "seed_base": seeds, "seed_stride": SEED_STRIDE,
        "frames": FRAMES, "fps": FPS, "joint_names": list(JOINTS),
        "wrist_frames": list(range(0, FRAMES, actions_per_observation)), "draw_seeds": list(DRAW_SEEDS),
    }
    if test_seed_base is not None or 10 in (actions_per_observation, control_actions_per_observation, v3_actions_per_observation):
        plan.update(version=3, actions_per_observation=actions_per_observation,
                    control_actions_per_observation=control_actions_per_observation,
                    control_wrist_frames=list(range(0, FRAMES, control_actions_per_observation)))
    if aligned_refresh or plan_retention or retain_gripper or v3_actions_per_observation != control_actions_per_observation:
        plan.update(version=4, plan_retention=plan_retention, retain_gripper=retain_gripper,
                    v3_actions_per_observation=v3_actions_per_observation,
                    v3_wrist_frames=list(range(0, FRAMES, v3_actions_per_observation)))
        if aligned_refresh:
            plan["aligned_refresh"] = True
        if plan_retention == 1:
            # Full retention skips forward passes that cannot change an action.
            for key in ("wrist_frames", "control_wrist_frames", "v3_wrist_frames"):
                plan[key] = list(range(0, FRAMES, 50))
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError(f"Evaluation settings changed for {output}")
    if reinforced is not None:
        rl_parent, rl_step = reinforcement_inputs(reinforced, plan)
    if not plan_path.exists():
        write_json(plan_path, plan)
    rollouts = Rollouts(settings, device, schema, legacy, plan)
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
        parent = validation_exports[winner]["checkpoint_sha256"]
        if rl_parent != parent or rl_step < 1:
            raise ValueError("Reinforcement must continue the supervised validation winner")
        rl_root = candidate_root / reinforced.stem
        rl_digest = digest(reinforced)
        export, hashes = reinforced_export(rl_root, rl_digest, "val", selected["val"])
        comparison = rollouts.split("val", selected["val"], {"reinforced": rl_root / "correct"}, output, hashes)
        summary["reinforced"] = {
            "steps": rl_step, "parent_sha256": parent, "checkpoint_sha256": rl_digest,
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
        test_hashes.update(original_v3_hashes(tasks, test_methods["original_v3"], selected["test"], original_v3_result))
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
    parser.add_argument("--original-v3-result", type=Path,
                        help="Require original v3 hashes from this result.json (auto-detected in continued/)")
    parser.add_argument("--reinforced", type=Path, help="Second-stage checkpoint to compare with its supervised parent")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--actions-per-observation", type=int, choices=OBSERVATION_INTERVALS, default=50,
                        help="Actions before each new wrist image for validation and test")
    parser.add_argument("--control-actions-per-observation", type=int, choices=OBSERVATION_INTERVALS,
                        help="Override only the v3, mean and wrong-description test intervals")
    parser.add_argument("--v3-actions-per-observation", type=int, choices=OBSERVATION_INTERVALS,
                        help="Override v3 only. Set to 10 to include v3 in aligned refresh")
    add_plan_arguments(parser)
    parser.add_argument("--test-seed-base", type=int,
                        help="Use a fresh test range (e.g. 90000000) while keeping validation fixed")
    torch.set_num_threads(4)
    result = evaluate(**vars(parser.parse_args()))
    print(json.dumps({"selected_candidate": result["selected_candidate"],
                      "validation": result["validation"]["methods"],
                      "test": result["test"]["methods"] if result["test"] else None}), flush=True)
