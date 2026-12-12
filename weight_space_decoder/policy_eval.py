"""Compare SmolVLA's predicted positions to synchronized demonstration frames."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .corpus import convert
from .policy import Profile, SO101Policy, source_schema
from .so101 import JOINTS

# These datasets omit a unit field. The recordings use either calibrated ranges
# or degree increments. See docs/policy.md for the evidence and limitations.
UNITS = {
    "purple-cube-in-box": "normalized", "orange-on-plate": "normalized",
    "red-block-in-slot": "degrees", "wipe-spilled-water": "degrees",
    "grab-brain": "normalized", "yellow-purple-target": "degrees",
    "matchbox-on-box": "degrees", "stack-wipes": "normalized",
    "insert-peg": "degrees", "green-beige-box": "degrees",
    "clip-in-container": "normalized", "pick-pen-by-color": "degrees",
    "sequence-five-blocks": "degrees", "marked-object-in-bin": "degrees",
}


def profile_from_source(source: Path, info: dict, units: str) -> Profile:
    """Use the fine-tuned model's published statistics and training view order."""
    cfg = json.loads((source / "config.json").read_text())
    train = json.loads((source / "train_config.json").read_text())
    reverse = {v: k for k, v in train["rename_map"].items()}
    order = [reverse.get(k, k) for k in cfg["input_features"]]
    cameras = tuple(k.removeprefix("observation.images.") for k in order
                    if k.startswith("observation.images.") and k in info["features"])
    for key in ("observation.state", "action"):
        if info["features"][key]["names"] != [f"{joint}.pos" for joint in JOINTS]:
            raise ValueError("Unexpected joint order in the recorded demonstrations")
    pre = load_file(next(source.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")))
    post = load_file(next(source.glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors")))
    return Profile(
        cameras, units, tuple(pre["observation.state.mean"].tolist()), tuple(pre["observation.state.std"].tolist()),
        tuple(post["action.mean"].tolist()), tuple(post["action.std"].tolist()),
        info["fps"], cfg["empty_cameras"], cfg["chunk_size"],
    )


def _frames(path: Path, required: list[int], fps: int):
    import av

    requested = set(required)
    images = {}
    with av.open(path) as file:
        for frame in file.decode(video=0):
            index = round(frame.time * fps)
            if index in requested:
                images[index] = frame.to_ndarray(format="rgb24")
            if index >= max(requested):
                break
    if set(images) != requested:
        raise ValueError(f"Missing camera frames in {path}: {requested - images.keys()}")
    return np.stack([images[i] for i in required])


def prepare(row: dict, source: Path, output: Path):
    """Prepare three episodes, sampling four evenly spaced starting times in each."""
    import pyarrow.parquet as pq

    dataset = output / "dataset"

    def get(name: str):
        path = dataset / name
        if not path.is_file():
            hf_hub_download(row["dataset"], name, repo_type="dataset", revision=row["dataset_revision"],
                            local_dir=dataset, token=False)
        return path

    info = json.loads(get("meta/info.json").read_text())
    profile = profile_from_source(source, info, UNITS[row["id"]])
    horizon = profile.chunk_size
    episodes = pq.read_table(get("meta/episodes/chunk-000/file-000.parquet"))[:3].to_pylist()
    data = pq.read_table(get("data/chunk-000/file-000.parquet"))
    end = episodes[-1]["dataset_to_index"]
    actions = np.array(data["action"][:end].to_pylist())
    states = np.array(data["observation.state"][:end].to_pylist())
    cameras = {c: [] for c in profile.cameras}
    indices, commands = [], []
    for ep in episodes:
        for offset in np.linspace(0, ep["length"] - horizon, 4, dtype=int):
            i = ep["dataset_from_index"] + offset
            if (data["episode_index"][i].as_py() != ep["episode_index"]
                    or data["episode_index"][i + horizon - 1].as_py() != ep["episode_index"]
                    or data["frame_index"][i].as_py() != offset or ep["tasks"] != [row["prompt"]]):
                raise ValueError("Episode, task or frame mismatch")
            indices.append(i)
            commands.append(ep["tasks"][0])
            for camera in cameras:
                prefix = f"videos/observation.images.{camera}"
                if ep[f"{prefix}/chunk_index"] != 0 or ep[f"{prefix}/file_index"] != 0:
                    raise ValueError("Expected the first video shard for each of these observations")
                cameras[camera].append(round(ep[f"{prefix}/from_timestamp"] * profile.fps) + offset)
    images = {
        c: _frames(get(f"videos/observation.images.{c}/chunk-000/file-000.mp4"), ids, profile.fps)
        for c, ids in cameras.items()
    }
    profile.save(output / "profile.json")
    convert(source, row, source_schema(row["source_rank"]), output / "reference.safetensors")
    np.savez(output / "samples.npz", **images, indices=indices, commands=commands,
             states=profile.to_radians(states[indices]),
             actions=profile.to_radians(np.stack([actions[i:i+horizon] for i in indices])))
    (output / "source.json").write_text(json.dumps(row, indent=2) + "\n")


def errors(prediction, target):
    delta = np.abs(target - prediction)
    return {
        "mae_rad": float(delta.mean()),
        "first_10_mae_rad": float(delta[:, :10].mean()),
        "per_joint_mae_rad": delta.mean(axis=(0, 1)).tolist(),
        "per_observation_mae_rad": delta.mean(axis=(1, 2)).tolist(),
    }


def score(data: Path, adapter: Path | None, device: str, seed: int):
    profile = Profile.load(data / "profile.json")
    runner = SO101Policy(profile, adapter, seed, device)
    with np.load(data / "samples.npz") as sample:
        states, actions = sample["states"], sample["actions"]
        views = {k: sample[k] for k in profile.cameras}
        predictions = np.stack([
            runner.predict({k: frames[i] for k, frames in views.items()}, state, command)
            for i, (state, command) in enumerate(zip(states, sample["commands"], strict=True))
        ])
        return {
            "task_id": data.name, "device": device, "seed": seed, "joint_names": JOINTS,
            "indices": sample["indices"].tolist(), "horizon": profile.chunk_size,
            "adapter": str(adapter) if adapter else None,
            "sha256": hashlib.sha256(adapter.read_bytes()).hexdigest() if adapter else None,
            "model": errors(predictions, actions),
            "hold_current_position": errors(states[:, None, :], actions),
            "mean_action": errors(profile.to_radians(profile.action_mean), actions),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    parser.add_argument("tasks", choices=UNITS, nargs="+")
    parser.add_argument("--manifest", type=Path, default=Path("examples/grouped.jsonl"))
    parser.add_argument("--peft", type=Path, default=Path(".runs/corpus/peft"))
    parser.add_argument("--data", type=Path, default=Path(".runs/policy-eval-data"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--adapters", type=Path, help="Directory of <task_id>.safetensors")
    selection.add_argument("--reference", action="store_true", help="Use full original LoRAs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, help="Directory for the score JSONs")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = {row["id"]: row for row in map(json.loads, args.manifest.read_text().splitlines())}
    for task in args.tasks:
        data = args.data / task
        if args.command == "prepare":
            prepare(rows[task], args.peft / task, data)
            print(task, data, flush=True)
            continue
        if not args.output:
            parser.error("score requires an --output directory")
        adapter = None
        if args.reference:
            adapter = data / "reference.safetensors"
        if args.adapters:
            adapter = args.adapters / f"{task}.safetensors"
        report = score(data, adapter, args.device, args.seed)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"{task}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(task, report["model"]["mae_rad"], flush=True)


if __name__ == "__main__":
    main()
