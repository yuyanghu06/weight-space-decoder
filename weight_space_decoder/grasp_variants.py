"""Collect dense grasp imitation examples for admitted anchor skills."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import re

import numpy as np

from .grasp_recovery import CLOSE_FRAME, RECOVERY_FRAME, RecoveryScene
from .synthetic_scene import FRAMES, WRIST_FRAMES, SyntheticScene

START = 6_500_000
BAND = 1000
CLOSE_BAND_OFFSET = 500
CADENCE = 10
MAX_VARIANTS = 2400
COMPATIBILITY = ("group", "object", "color", "destination", "destination_color", "table", "command")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def indexed(rows):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate task ID in input manifest")
    return result


def safe_name(name):
    return bool(re.fullmatch(r"[a-zA-Z0-9_-]+", name))


def eligible(variants, originals, accepted):
    anchors = indexed(originals)
    admitted = indexed(accepted)
    for name, row in admitted.items():
        original = anchors[name]
        if row["split"] != "train" or original["split"] != "train":
            raise ValueError(f"Accepted anchor is not an original training setting: {name}")
        if (row["command"] != original["command"] or row["group"] != original["group"]
                or row["trials"] < 5 or row["successes"] * 5 < row["trials"] * 4
                or row["successes"] > row["trials"]):
            raise ValueError(f"Accepted anchor disagrees with its command or admission gate: {name}")
    indices, seen, chosen = set(), set(), []
    for task in variants:
        name, anchor_id, index = task["id"], task["anchor_id"], task["diversity_index"]
        if (not safe_name(name) or not safe_name(anchor_id) or task["split"] != "train"
                or name in anchors or name in seen or index in indices
                or type(index) is not int or not 0 <= index < MAX_VARIANTS):
            raise ValueError(f"Unexpected or duplicate training variant: {name}")
        seen.add(name)
        indices.add(index)
        anchor = anchors[anchor_id]
        if anchor["split"] != "train" or any(task[key] != anchor[key] for key in COMPATIBILITY):
            raise ValueError(f"Variant changed an original task command or skill: {name}")
        direction = "start_pan" if task["destination"] == "hold" else "pan"
        if (task[direction] < 0) != (anchor[direction] < 0):
            raise ValueError(f"Variant changed the command's working side: {name}")
        if anchor_id in admitted:
            chosen.append((task, admitted[anchor_id]))
    return sorted(chosen, key=lambda pair: pair[0]["diversity_index"])


def record_episode(scene, corrected):
    """Capture dense observations and reuse three slots for 50-action playback."""
    states = np.empty((FRAMES, 6), dtype=np.float32)
    targets = np.empty_like(states)
    frames = np.arange(0, FRAMES, CADENCE)
    # Recovery prefix pictures are intentionally omitted. The aligned loader
    # uses recovery_frame to exclude those rows before sampling any view.
    first_image = RECOVERY_FRAME if corrected else 0
    images = np.zeros((len(frames), 256, 256, 3), dtype=np.uint8)
    count = 0
    for frame, action in enumerate(scene.expert_targets()):
        states[frame] = scene.state
        targets[frame] = action
        if frame >= first_image and frame % CADENCE == 0:
            images[frame // CADENCE] = scene.wrist_image()
        scene.step(action)
        count += 1
    if count != FRAMES:
        raise RuntimeError(f"Expert returned {count} actions, expected {FRAMES}")
    metrics = scene.metrics()
    data = dict(
        states_rad=states, targets_rad=targets, wrist_dense=images,
        wrist_dense_frames=frames, wrist=images[[frame // CADENCE for frame in WRIST_FRAMES]],
        seed=np.asarray(scene.seed, dtype=np.int64),
        success=np.asarray(metrics["success"]),
    )
    if corrected:
        correction = scene.recovery
        metrics["recovery"] = correction
        data.update(
            recovery_frame=np.asarray(RECOVERY_FRAME, dtype=np.int64),
            recovery_close_frame=np.asarray(CLOSE_FRAME, dtype=np.int64),
            recovery_error_xy_m=np.asarray(correction["error_xy_m"], dtype=np.float32),
            preclose_error_xy_m=np.asarray(correction["preclose_error_xy_m"], dtype=np.float32),
        )
    return data, metrics


def collect_mode(task, first_seed, max_attempts, corrected):
    attempt_log = []
    scene_type = RecoveryScene if corrected else SyntheticScene
    with scene_type(task, first_seed) as scene:
        for seed in range(first_seed, first_seed + max_attempts):
            scene.reset_episode(seed)
            try:
                data, metrics = record_episode(scene, corrected)
            except RuntimeError as error:
                if not str(error).startswith("Could not reach target point"):
                    raise
                attempt_log.append({"seed": seed, "success": False, "reason": str(error)})
                continue
            attempt_log.append({"seed": seed, "success": metrics["success"]})
            if metrics["success"]:
                return data, metrics, attempt_log
    return None, None, attempt_log


def write_json(path, row):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def save_npz(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(path)
    return digest(path)


def collect_variant(job):
    task, anchor, root, attempts = job
    name, anchor_id = task["id"], task["anchor_id"]
    receipt = root / "records" / f"{name}.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        if saved["completed"]:
            for mode in ("normal", "recovery"):
                path = root / saved[mode]["file"]
                if digest(path) != saved[mode]["sha256"]:
                    raise ValueError(f"Saved imitation recording changed: {path}")
            return name, True, True

    start = START + BAND * task["diversity_index"] + 1
    normal, normal_metrics, normal_attempts = collect_mode(task, start, attempts, False)
    corrected, recovery_metrics, recovery_attempts = collect_mode(task, start + CLOSE_BAND_OFFSET, attempts, True)
    complete = normal is not None and corrected is not None
    result = {
        "id": name,
        "anchor_id": anchor_id,
        "task": task,
        "anchor_description": anchor["capability_description"],
        "command": anchor["command"],
        "anchor_adapter_sha256": anchor["adapter_sha256"],
        "completed": complete,
        "normal": {"attempts": normal_attempts},
        "recovery": {"attempts": recovery_attempts},
    }
    if complete:
        for mode, data, metrics in (("normal", normal, normal_metrics), ("recovery", corrected, recovery_metrics)):
            path = root / mode / anchor_id / f"{name}.npz"
            result[mode].update({
                "file": path.relative_to(root).as_posix(),
                "sha256": save_npz(path, data),
                "seed": int(data["seed"]),
                "metrics": metrics,
                "recorded_frames": list(range(RECOVERY_FRAME if mode == "recovery" else 0, FRAMES, CADENCE)),
            })
    write_json(receipt, result)
    return name, complete, False


def run(variants, originals, accepted, output, workers, limit, offset, attempts):
    if workers < 1 or (limit is not None and limit < 1) or offset < 0 or not 1 <= attempts <= CLOSE_BAND_OFFSET:
        raise ValueError("Use positive workers, a nonempty slice, and 1–500 attempts")
    selected = eligible(read_rows(variants), read_rows(originals), read_rows(accepted))
    selected = selected[offset:] if limit is None else selected[offset:offset + limit]
    if not selected:
        raise ValueError("No admitted training variants in the requested slice")
    output.mkdir(parents=True, exist_ok=True)
    (output / "records").mkdir(exist_ok=True)
    plan = {
        "source_sha256": {"variants": digest(variants), "originals": digest(originals), "accepted": digest(accepted)},
        "frames": FRAMES, "wrist_stride": CADENCE, "first_band": START,
        "seeds_per_setting": BAND, "recovery_offset": CLOSE_BAND_OFFSET,
        "wrist_frames": list(WRIST_FRAMES),
    }
    plan_file = output / "plan.json"
    if plan_file.is_file() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("Output already belongs to a different set of training manifests")
    write_json(plan_file, plan)

    counts = {"selected": len(selected), "completed": 0, "reused": 0, "unfilled": []}
    jobs = ((task, anchor, output, attempts) for task, anchor in selected)
    def report_progress(results):
        for i, (name, completed, reused) in enumerate(results, start=1):
            if completed:
                counts["completed"] += 1
                counts["reused"] += int(reused)
            else:
                counts["unfilled"].append(name)
                print(f"{name}: no successful pair; see matching receipt", flush=True)
            if i % 100 == 0:
                print(f"{i}/{len(selected)} settings checked, {counts['completed']} successful pairs", flush=True)
    if workers == 1:
        report_progress(map(collect_variant, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            report_progress(pool.map(collect_variant, jobs))
    write_json(output / "summary.json", counts)
    print(json.dumps(counts), flush=True)
    return not counts["unfilled"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("variants", "originals", "accepted", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, help="maximum number of eligible variants")
    parser.add_argument("--offset", type=int, default=0, help="skip this many eligible variants")
    parser.add_argument("--attempts", type=int, default=20)
    raise SystemExit(0 if run(**vars(parser.parse_args())) else 1)
