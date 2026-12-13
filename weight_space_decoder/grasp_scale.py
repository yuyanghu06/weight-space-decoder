"""Collect, fit and screen new training settings one at a time on bounded storage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import load, load_file, save
import torch

from .adapters import AdapterSchema, save_adapter, validate_adapter_header
from .full_adapter import FULL_RANK, FullAdapterSwap
from .grasp_fit import evaluate, train
from .grasp_recovery import RecoveryScene, run_dense_episode, run_recovery_episode
from .grasp_variants import eligible
from .multilayer import LEARNING_RATE
from .multilayer_evaluate import safe_name
from .multilayer_study import MIN_SUCCESSES, TRIALS, atomic_write, digest, indexed, read_rows, save_json
from .policy import Profile, SO101Policy
from .smolvla import BASE_MODEL, BASE_REVISION, smolvla_schema
from .synthetic_baseline import ADAPTER_RANK, PRODUCTION_EPISODES
from .synthetic_fit import PROFILE_PATH
from .synthetic_scene import SyntheticScene

# Separate from the 2M and 3M training collections and the 80M pilot screen.
RECORD_START = 4_000_000
SCREEN_START = 81_000_000
RETRY_SCREEN_START = 81_100_000
# A 305-matrix rank-32 adapter occupies 92.8 MB before compression. Reserve
# room for headers, a trace and a receipt even if the tensors do not compress.
NEXT_TASK_BYTES = 100_000_000


def _anchor_location(folder, relative, name):
    """Resolve combined and retry manifests to the directory owning the receipt."""
    index = relative.parts.index("adapters")
    prefix = relative.parts[:index]
    local = Path(*relative.parts[index:])
    if ".." not in relative.parts:
        return folder.joinpath(*prefix), local

    # multilayer_retry carries forward earlier winners relative to retries/round-N.
    # The original study either owns retries/ or sits next to it as study/.
    pattern = r"round-([1-9][0-9]*)"
    current = re.fullmatch(pattern, folder.name)
    if folder.parent.name != "retries" or not current:
        raise ValueError(f"Invalid retry manifest location: {folder}")
    if prefix in (("..", ".."), ("..", "..", "study")) and len(local.parts) == 2:
        base = folder.parent.parent.joinpath(*prefix[2:])
    elif (len(prefix) == 2 and prefix[0] == ".." and (prior := re.fullmatch(pattern, prefix[1]))
          and int(prior[1]) < int(current[1]) and len(local.parts) == 3
          and local.parts[1].startswith(f"{name}-")):
        base = folder.parent / prefix[1]
    else:
        raise ValueError(f"Invalid earlier specialist path: {relative}")
    expected = folder.parent.parent.resolve() / base.relative_to(folder.parent.parent)
    receipt = Path("tasks") / f"{name}.json"
    if ((folder / relative).resolve() != expected / local or (base / receipt).resolve() != expected / receipt):
        raise ValueError(f"Earlier specialist or evidence outside its training directory: {name}")
    return base, local


def qualified_anchors(tasks, sources, source_root, manifest, config):
    """Bind every candidate to its actual training anchor, never a neighboring task."""
    if source_root is None:
        raise ValueError("--initial-manifest requires --source-root with the original training fits")
    source_tasks = source_root / "tasks.jsonl"
    source_caps = source_root / "capabilities.jsonl"
    originals = read_rows(source_tasks)
    by_id = indexed(originals)
    capabilities = indexed(read_rows(source_caps))
    accepted = read_rows(manifest)
    # Validate the command, skill, side and training split even for variants
    # without an accepted anchor. Their fallback must match the original fit.
    eligible(tasks, originals, accepted)
    prior = indexed(accepted)
    config.update(accepted_manifest_sha256=digest(manifest), source_tasks_sha256=digest(source_tasks),
                  source_capabilities_sha256=digest(source_caps))
    candidates = {}
    for name in {task["anchor_id"] for task in tasks}:
        original, cap, fit = by_id[name], capabilities[name], sources[name]
        if (cap != dict(original, capability_description=cap["capability_description"])
                or any(fit.get(k) != v for k, v in original.items())
                or fit["profile_sha256"] != config["profile_sha256"]
                or fit["episodes"] != PRODUCTION_EPISODES
                or fit["adapter"] != f"adapters/{name}.safetensors"):
            raise ValueError(f"Original fit does not match training inputs: {name}")
        if name not in prior:
            continue
        row = prior[name]
        relative = Path(row["adapter"])
        if (any(row.get(k) != v for k, v in cap.items())
                or type(row["successes"]) is not int or type(row["trials"]) is not int
                or row["trials"] != TRIALS or not MIN_SUCCESSES <= row["successes"] <= TRIALS
                or relative.is_absolute() or "adapters" not in relative.parts
                or relative.name != f"{name}.safetensors"):
            raise ValueError(f"Invalid accepted anchor: {name}")
        origin = dict(type="qualified_training_specialist", id=name, adapter_sha256=row["adapter_sha256"],
                      fit_adapter_sha256=fit["adapter_sha256"], successes=row["successes"], trials=row["trials"])
        base, local = _anchor_location(manifest.parent, relative, name)
        evidence = base / "tasks" / f"{name}.json"
        if not evidence.is_file():
            raise ValueError(f"Missing accepted training evidence: {evidence}")
        result = json.loads(evidence.read_text())
        trial = result["multilayer"]
        expected = {
            "profile_sha256": config["profile_sha256"], "fit_manifest_sha256": config["initial_manifest_sha256"],
            "tasks_sha256": config["source_tasks_sha256"], "capabilities_sha256": config["source_capabilities_sha256"],
            "original_adapter_sha256": fit["adapter_sha256"], "episode_sha256": fit["episode_sha256"],
        }
        if (result["id"] != name or Path(result["adapter"]) != local
                or any(result["inputs"].get(k) != v for k, v in expected.items())
                or any(trial[k] != row[k] for k in ("successes", "trials", "adapter_sha256"))
                or trial["merged_coverage"]["initial_adapter_sha256"] != fit["adapter_sha256"]
                or result["training"]["changed_layers"] != 300):
            raise ValueError(f"Accepted anchor disagrees with its original training evidence: {name}")
        origin["result_sha256"] = digest(evidence)
        candidates[name] = base / local, origin
    return candidates


def initial_adapter(task, sources, source_root, profile_hash, folder, qualified=None):
    if source_root is None:
        # full_inject fills the missing A directions with its usual seeded
        # initialization. Zero B makes the starting policy exactly the base.
        path = folder / "base.safetensors"
        schema = smolvla_schema(ADAPTER_RANK, full=True)
        save_adapter(path, {layer.name: (torch.zeros(layer.a_shape), torch.zeros(layer.b_shape))
                            for layer in schema.layers}, schema=schema)
        return path, {"type": "base", "adapter_sha256": digest(path)}
    source = sources[task["anchor_id"]]
    path = source_root / "fit" / source["adapter"]
    if (source["split"] != "train" or source["group"] != task["group"]
            or source["adapter"] != f"adapters/{source['id']}.safetensors"
            or source["profile_sha256"] != profile_hash or digest(path) != source["adapter_sha256"]):
        raise ValueError(f"Invalid training-only initialization: {source['id']}")
    if qualified and source["id"] in qualified:
        path, origin = qualified[source["id"]]
        if digest(path) != origin["adapter_sha256"]:
            raise ValueError(f"Accepted adapter checksum mismatch: {source['id']}")
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if "schema" not in metadata:
            raise ValueError(f"Missing full-policy schema: {source['id']}")
        schema = AdapterSchema.from_dict(json.loads(metadata["schema"]))
        if (schema.base_model != BASE_MODEL or schema.base_revision != BASE_REVISION
                or len(schema.layers) != 305 or any(layer.rank != FULL_RANK for layer in schema.layers)):
            raise ValueError(f"Expected a pinned full-policy rank-32 adapter: {source['id']}")
        validate_adapter_header(path, schema)
        return path, origin
    return path, {"type": "related_training_fit", "id": source["id"], "adapter_sha256": source["adapter_sha256"]}


def recording_seed(index, recovery):
    return RECORD_START + index * 1000 + (500 if recovery else 0) + 1


def record(task, index, folder, count, recovery, actions_per_observation=10):
    """Keep only the demonstrations needed by the current fit, then discard them."""
    first = recording_seed(index, recovery)
    folder.mkdir()
    paths = []
    scene = RecoveryScene if recovery else SyntheticScene
    with scene(task, first) as sim:
        # Avoid spending the entire run on an unsolved setting. Each mode has
        # its own half of the setting's 1,000 reserved seeds.
        for attempt in range(min(500, 3 * count)):
            sim.reset_episode(first + attempt)
            if recovery:
                data, metrics = run_recovery_episode(sim, stride=actions_per_observation)
            else:
                data, metrics = run_dense_episode(sim, stride=actions_per_observation)
            if metrics["success"]:
                path = folder / f"{len(paths):03d}.npz"
                np.savez(path, **data)
                paths.append(path)
                if len(paths) == count:
                    break
    return paths, {"first_seed": first, "attempts": attempt + 1,
                   "files": {p.name: digest(p) for p in paths}}


def _record_setting(task, folder, normal, recovery, stride):
    """The worker returns paths and checksums, never image arrays or policy state."""
    index = task["diversity_index"]
    return (
        record(task, index, folder / "normal", normal, False, stride),
        record(task, index, folder / "recovery", recovery, True, stride),
    )


@contextmanager
def recording_window(scratch, normal, recovery, stride, prefetch):
    """Keep at most one next setting on disk alongside the current setting."""
    options = (normal, recovery, stride)
    pending = None
    pool = None
    if prefetch:
        # Never fork a process that may already own CUDA or EGL contexts.
        pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))

    @contextmanager
    def take(task, following=None):
        nonlocal pending
        if pending is None:
            directory = TemporaryDirectory(dir=scratch, prefix="grasp-")
            future = None
        else:
            name, directory, future = pending
            if name != task["id"]:
                raise RuntimeError(f"Prefetched {name}, expected {task['id']}")
            pending = None
        with directory as temp:
            work = Path(temp)
            records = future.result() if future else _record_setting(task, work, *options)
            if pool is not None and following is not None:
                # Include the original three views, the dense views, the state
                # arrays and enough room for the current adapter plus a retry.
                extra = (normal + recovery) * ((3 + 150 // stride) * 256 * 256 * 3 + 32_768)
                if shutil.disk_usage(scratch).free >= extra + 3 * NEXT_TASK_BYTES:
                    upcoming = TemporaryDirectory(dir=scratch, prefix="grasp-next-")
                    job = pool.submit(_record_setting, following, Path(upcoming.name), *options)
                    pending = following["id"], upcoming, job
            yield work, *records

    try:
        yield take
    finally:
        # A failed fit can leave an active writer. Join it before removing
        # the directory it owns, including on early exit at the storage cap.
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if pending is not None:
            pending[1].cleanup()


def write_bytes(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def rebuild(shared, metadata, packed, expected):
    variable = load(gzip.decompress(packed))
    data = save({**shared, **variable}, metadata=metadata)
    if sha256(data).hexdigest() != expected:
        raise ValueError("Restored adapter differs from the screened file")
    return data


def compact(adapter, output):
    """Store identical A tensors once. The action head has its own A and B."""
    tensors = load_file(adapter, device="cpu")
    with safe_open(adapter, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    shared = {key: tensors.pop(key) for key in list(tensors)
              if key.endswith(".lora_A.weight") and key != "model.action_out_proj.lora_A.weight"}
    common = save(shared, metadata=metadata)
    shared_path = output / "shared.safetensors"
    shared_hash = sha256(common).hexdigest()
    if not shared_path.exists():
        write_bytes(shared_path, common)
    elif digest(shared_path) != shared_hash:
        raise ValueError("Source adapters have different shared A matrices or different schemas")
    part = output / "parts" / (adapter.name + ".gz")
    data = gzip.compress(save(tensors), compresslevel=1, mtime=0)
    checksum = digest(adapter)
    # Verify reversibility while the full adapter is still available.
    rebuild(shared, metadata, data, checksum)
    write_bytes(part, data)
    return {
        "shared_sha256": shared_hash, "part": part.relative_to(output).as_posix(),
        "part_sha256": sha256(data).hexdigest(), "bytes": len(data), "adapter_sha256": checksum,
    }


def restore(input, output, pending=False):
    """Restore one group into a fresh directory without changing its qualification."""
    rows = read_rows(input / ("pending.jsonl" if pending else "compact.jsonl"))
    if not rows:
        raise ValueError("This batch contains no pending specialists" if pending
                         else "This batch contains no passing specialists")
    indexed(rows)
    output.mkdir(parents=True, exist_ok=False)
    (output / "adapters").mkdir()
    common = input / "shared.safetensors"
    common_hash = digest(common)
    shared = load_file(common, device="cpu")
    with safe_open(common, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    restored = []
    for row in rows:
        name = row["id"]
        valid_score = 0 <= row["successes"] < MIN_SUCCESSES if pending else MIN_SUCCESSES <= row["successes"] <= TRIALS
        if (not safe_name(name) or row["split"] != "train" or row["trials"] != TRIALS
                or not valid_score or (row.get("status") == "pending") != pending
                or row["shared_sha256"] != common_hash
                or row["part"] != f"parts/{name}.safetensors.gz"):
            raise ValueError(f"Invalid compact admission: {name}")
        part = input / row["part"]
        if digest(part) != row["part_sha256"]:
            raise ValueError(f"Changed adapter part: {name}")
        data = rebuild(shared, metadata, part.read_bytes(), row["adapter_sha256"])
        path = output / "adapters" / f"{name}.safetensors"
        write_bytes(path, data)
        keep = {k: v for k, v in row.items() if k not in ("part", "part_sha256", "shared_sha256", "bytes")}
        restored.append(dict(keep, adapter=path.relative_to(output).as_posix()))
    manifest = "pending.jsonl" if pending else "accepted.jsonl"
    atomic_write(output / manifest, "".join(json.dumps(row) + "\n" for row in restored))
    print(f"Restored {len(restored)} byte-identical specialists to {manifest}", flush=True)


def read_pool(pool):
    tasks = read_rows(pool / "tasks.jsonl")
    indexed(tasks)
    caps = indexed(read_rows(pool / "capabilities.jsonl"))
    indices = {task["diversity_index"] for task in tasks}
    if (len(tasks) != len(caps) or len(indices) != len(tasks)
            or any(not 0 <= index < 5_000 for index in indices)):
        raise ValueError("Need paired task and capability manifests within the reserved training seed range")
    for task in tasks:
        cap = caps[task["id"]]
        if (not safe_name(task["id"]) or task["split"] != "train"
                or cap != dict(task, capability_description=cap["capability_description"])):
            raise ValueError("Expected matching training-only layouts and descriptions")
    return tasks, caps


def progress(output, winners, completed, offset, reason, pending=None):
    atomic_write(output / "compact.jsonl", "".join(json.dumps(row) + "\n" for row in winners))
    if pending is not None:
        atomic_write(output / "pending.jsonl", "".join(json.dumps(row) + "\n" for row in pending))
    summary_path = output / "summary.json"
    # Count every payload byte, excluding only the summary itself.
    used = sum(p.stat().st_size for p in output.rglob("*") if p != summary_path and p.is_file())
    summary = dict(completed=completed, accepted=len(winners), next_offset=offset + completed,
                   reason=reason, bytes=used)
    if pending is not None:
        summary["pending"] = len(pending)
    save_json(summary_path, summary)
    return summary


def screen_seeds(index, retry):
    first = (RETRY_SCREEN_START if retry else SCREEN_START) + TRIALS * index
    return list(range(first, first + TRIALS))


def screen_round(runner, swap, task, normal, fixes, initial, adapter, output, config, retry):
    """Fit on the same recordings, then screen each set of weights on its own starts."""
    stride = config["actions_per_observation"]
    options = {"epochs": config["epochs"]}
    if retry:
        options.update(epochs=config["retry_epochs"], learning_rate=config["retry_lr"],
                       epoch_offset=config["epochs"])
    metrics = train(runner, task, normal, fixes, initial, adapter, batch_size=config["batch_size"],
                    focus=config["focus"], actions_per_observation=stride, **options)
    seeds = screen_seeds(task["diversity_index"], retry)
    folder = adapter.parent
    (folder / "traces").mkdir()
    trial = evaluate(runner, swap, task, adapter, initial, seeds, folder, stride)
    suffix = "-retry" if retry else ""
    trace = output / "traces" / f"{task['id']}{suffix}.json.gz"
    write_bytes(trace, gzip.compress((folder / trial["trace"]).read_bytes(), compresslevel=1, mtime=0))
    trial.update(trace=trace.relative_to(output).as_posix(), trace_sha256=digest(trace))
    return {"training": metrics, "rollout_seeds": seeds, "multilayer": trial}


def verify_rounds(result, task, output, config):
    """Bind each score to the weights, seeds, and observation timing that produced it."""
    index = task["diversity_index"]
    name = task["id"]
    if (result["id"] != name or result["index"] != index
            or result["normal"]["first_seed"] != recording_seed(index, False)
            or result["recovery"]["first_seed"] != recording_seed(index, True)):
        raise ValueError(f"Changed task or recording seeds: {name}")
    if result["status"] == "insufficient_demonstrations":
        return
    rounds = result.get("rounds", [result])
    retry = config.get("retry_epochs", 0) and rounds[0]["multilayer"]["successes"] < MIN_SUCCESSES
    if len(rounds) != (2 if retry else 1):
        raise ValueError(f"Unexpected number of screening rounds: {name}")
    initial_sha = result["initialization"]["adapter_sha256"]
    for i, entry in enumerate(rounds):
        trial = entry["multilayer"]
        metrics = entry["training"]
        trace = output / trial["trace"]
        seeds = screen_seeds(index, i > 0)
        if (entry["rollout_seeds"] != seeds or digest(trace) != trial["trace_sha256"]
                or trial["trials"] != TRIALS or trial["merged_coverage"]["initial_adapter_sha256"] != initial_sha
                or metrics["changed_layers"] != 300 or metrics["actions_per_observation"] != config["actions_per_observation"]
                or metrics["epochs"] != config["retry_epochs" if i else "epochs"]
                or metrics.get("epoch_offset", 0) != (config["epochs"] if i else 0)
                or metrics["learning_rate"] != (config["retry_lr"] if i else LEARNING_RATE)):
            raise ValueError(f"Changed training or simulation evidence: {name}")
        evidence = json.loads(gzip.decompress(trace.read_bytes()))
        if (evidence["task"] != task or evidence["adapter_sha256"] != trial["adapter_sha256"]
                or evidence["actions_per_observation"] != config["actions_per_observation"]
                or [r["seed"] for r in evidence["records"]] != seeds
                or sum(bool(r["metrics"]["success"]) for r in evidence["records"]) != trial["successes"]):
            raise ValueError(f"Screening trace disagrees with the result: {name}")
        initial_sha = trial["adapter_sha256"]
    best = max(range(len(rounds)), key=lambda i: rounds[i]["multilayer"]["successes"])
    selected = rounds[best]["multilayer"]
    accepted = selected["successes"] >= MIN_SUCCESSES
    expected = "accepted" if accepted else "pending" if config.get("keep_pending") else "rejected"
    if (result.get("selected_round", 1) != best + 1
            or any(result[k] != rounds[best][k] for k in ("training", "rollout_seeds", "multilayer"))
            or result["status"] != expected
            or (expected == "pending" and result["pending"]["adapter_sha256"] != rounds[-1]["multilayer"]["adapter_sha256"])
            or (accepted and result["compact"]["adapter_sha256"] != selected["adapter_sha256"])):
        raise ValueError(f"Selected screening round disagrees with stored weights: {name}")


def run(pool, source_root, output, scratch, profile, offset, limit, normal, recovery, epochs,
        batch_size, focus, device, max_bytes, *, actions_per_observation=10, retry_epochs=0, retry_lr=None,
        keep_pending=False, prefetch=False, initial_manifest=None):
    tasks, caps = read_pool(pool)
    if (min(limit, normal, recovery, epochs, batch_size) < 1 or max(normal, recovery) > 500
            or offset < 0 or offset + limit > len(tasks) or not np.isfinite(focus) or focus < 1):
        raise ValueError("Choose a valid training range and positive collection and training counts")
    if actions_per_observation not in (10, 50):
        raise ValueError("Choose 10 or 50 actions per observation")
    if retry_epochs < 0 or (retry_lr is not None and (
            not retry_epochs or not np.isfinite(retry_lr) or not 0 < retry_lr <= LEARNING_RATE)):
        raise ValueError("Use nonnegative retry epochs and a positive retry rate at most the initial rate")
    settings = Profile.load(profile)
    if (list(settings.cameras) != ["wrist"] or settings.units != "radians"
            or settings.fps != 30 or settings.chunk_size != 50):
        raise ValueError("Expected a 30 Hz wrist profile with 50-step radian chunks")
    source_path = source_root / "fit" / "manifest.jsonl" if source_root else None
    sources = indexed(read_rows(source_path)) if source_path else {}
    config = {
        "tasks_sha256": digest(pool / "tasks.jsonl"), "capabilities_sha256": digest(pool / "capabilities.jsonl"),
        "profile_sha256": digest(profile), "initial_manifest_sha256": digest(source_path) if source_path else None,
        "offset": offset, "normal": normal, "recovery": recovery, "epochs": epochs, "batch_size": batch_size,
        "focus": focus, "device": device, "actions_per_observation": actions_per_observation,
    }
    if retry_epochs:
        config.update(retry_epochs=retry_epochs, retry_lr=LEARNING_RATE if retry_lr is None else retry_lr)
    if keep_pending:
        config["keep_pending"] = True
    selected = tasks[offset:offset + limit]
    qualified = qualified_anchors(selected, sources, source_root, initial_manifest, config) if initial_manifest else {}
    for folder in ("tasks", "parts", "traces"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    setup = output / "config.json"
    if setup.exists() and json.loads(setup.read_text()) != config:
        raise ValueError("Changed inputs or settings. Choose a separate output directory")
    save_json(setup, config)
    runner = None
    winners = []
    pending = [] if keep_pending else None
    reason = "complete"
    completed = 0
    if {p.stem for p in (output / "tasks").glob("*.json")} - {t["id"] for t in selected}:
        raise ValueError("Cannot shrink an existing output range")
    used = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    with recording_window(scratch, normal, recovery, actions_per_observation, prefetch) as take:
        for position, task in enumerate(selected):
            index = task["diversity_index"]
            name = task["id"]
            receipt = output / "tasks" / f"{name}.json"
            resumed = receipt.exists()
            if resumed:
                result = json.loads(receipt.read_text())
                verify_rounds(result, task, output, config)
                if initial_manifest and "initialization" in result:
                    _, expected = initial_adapter(task, sources, source_root, config["profile_sha256"], scratch, qualified)
                    if result["initialization"] != expected:
                        raise ValueError(f"Changed specialist initialization: {name}")
                if result["status"] in ("accepted", "pending"):
                    part = result["compact" if result["status"] == "accepted" else "pending"]
                    if (digest(output / part["part"]) != part["part_sha256"]
                            or digest(output / "shared.safetensors") != part["shared_sha256"]):
                        raise ValueError(f"Changed compact adapter: {name}")
            else:
                if used + NEXT_TASK_BYTES > max_bytes or shutil.disk_usage(output).free < NEXT_TASK_BYTES:
                    reason = "storage_limit"
                    break
                started = time.monotonic()
                following = None
                if (prefetch and position + 1 < len(selected)
                        and used + 2 * NEXT_TASK_BYTES <= max_bytes
                        and shutil.disk_usage(output).free >= 2 * NEXT_TASK_BYTES):
                    candidate = selected[position + 1]
                    if not (output / "tasks" / f"{candidate['id']}.json").exists():
                        following = candidate
                with take(task, following) as (work, (normal_paths, normal_record), (fixes, fix_record)):
                    result = {
                        "id": name, "index": index, "status": "insufficient_demonstrations",
                        "normal": normal_record, "recovery": fix_record,
                    }
                    if len(normal_paths) == normal and len(fixes) == recovery:
                        initial, origin = initial_adapter(task, sources, source_root, config["profile_sha256"],
                                                         work, qualified)
                        if runner is None:
                            runner = SO101Policy(settings, device=device, num_steps=1)
                            swap = FullAdapterSwap(runner.policy)
                        adapters = [work / f"{name}.safetensors"]
                        args = (runner, swap, task, normal_paths, fixes)
                        rounds = [screen_round(*args, initial, adapters[0], output, config, False)]
                        if retry_epochs and rounds[0]["multilayer"]["successes"] < MIN_SUCCESSES:
                            (work / "retry").mkdir()
                            adapters.append(work / "retry" / adapters[0].name)
                            rounds.append(screen_round(*args, adapters[0], adapters[1], output, config, True))
                        # Keep the first policy on ties. Each set of weights owns its own evidence.
                        best = max(range(len(rounds)), key=lambda i: rounds[i]["multilayer"]["successes"])
                        result.update(initialization=origin, status="rejected", **rounds[best])
                        if retry_epochs:
                            result.update(rounds=rounds, selected_round=best + 1)
                        if result["multilayer"]["successes"] >= MIN_SUCCESSES:
                            result.update(status="accepted", compact=compact(adapters[best], output))
                        elif keep_pending:
                            # Further training continues from the latest epoch, even if
                            # the first round had a better score on its five starts.
                            result.update(status="pending", pending=compact(adapters[-1], output))
                        verify_rounds(result, task, output, config)
                result["seconds"] = time.monotonic() - started
                save_json(receipt, result)
                print(f"{index} {name}: {result['status']}, {result['seconds']:.1f}s", flush=True)
            if result["status"] == "accepted":
                trial = result["multilayer"]
                winners.append(dict(caps[name], **result["compact"], successes=trial["successes"], trials=trial["trials"]))
            elif result["status"] == "pending":
                rounds = result.get("rounds", [result])
                trial = rounds[-1]["multilayer"]
                pending.append(dict(caps[name], **result["pending"], status="pending", pending_round=len(rounds),
                                    successes=trial["successes"], trials=trial["trials"]))
            completed += 1
            if not resumed:
                used = progress(output, winners, completed, offset, "running", pending)["bytes"]
    summary = progress(output, winners, completed, offset, reason, pending)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("train", help="Collect and train one setting at a time")
    fit.add_argument("--pool", type=Path, required=True, help="New tasks.jsonl and capabilities.jsonl directory")
    fit.add_argument("--source-root", type=Path, help="Legacy training fits, omit to start from unchanged base")
    fit.add_argument("--initial-manifest", type=Path,
                     help="Use qualified full specialists from accepted.jsonl, falling back to each anchor's fit")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--scratch", type=Path, required=True)
    fit.add_argument("--profile", type=Path, default=PROFILE_PATH)
    fit.add_argument("--offset", type=int, default=0)
    fit.add_argument("--limit", type=int, default=12)
    fit.add_argument("--normal", type=int, default=8)
    fit.add_argument("--recovery", type=int, default=4)
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--actions-per-observation", type=int, choices=(10, 50), default=10)
    fit.add_argument("--retry-epochs", type=int, default=0, help="Extra epochs only for specialists below 4/5")
    fit.add_argument("--retry-lr", type=float, help="Retry learning rate, default is the initial rate")
    fit.add_argument("--keep-pending", action="store_true",
                     help="Save the latest weak weights in pending.jsonl for further training")
    fit.add_argument("--prefetch", action="store_true",
                     help="Record the next setting in one spawned process during the current fit and screen")
    fit.add_argument("--batch-size", type=int, default=10)
    fit.add_argument("--focus", type=float, default=2.0)
    fit.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cuda")
    fit.add_argument("--max-bytes", type=int, default=6_000_000_000)
    unpack = modes.add_parser("restore", help="Rebuild the standard adapter files and accepted.jsonl")
    unpack.add_argument("--input", type=Path, required=True)
    unpack.add_argument("--output", type=Path, required=True)
    unpack.add_argument("--pending", action="store_true", help="Restore pending weights and pending.jsonl only")
    torch.set_num_threads(4)
    mode = vars(parser.parse_args())
    {"train": run, "restore": restore}[mode.pop("mode")](**mode)


if __name__ == "__main__":
    main()
