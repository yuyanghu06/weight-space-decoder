"""Cache the frozen visual tokens of training demonstrations, with no simulator state."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .general_layouts import GROUPS
from .vla_device import camera_device
from .vla_encoder import SCHEMA, VISION_WIDTH, FrozenEncoder

ROOT = Path(".runs/vla")
ALL = (*GROUPS, "sort_boxes")


def _views(episodes):
    for path in episodes:
        with np.load(path) as episode:
            yield episode["front"], episode["wrist"]


def _project(encoder, root=ROOT):
    """Fix a common patch projection using only the first eight training starts per skill."""
    path = root / "dense" / "channels.pt"
    if path.exists():
        cached = torch.load(path, weights_only=True, map_location="cpu")
        if cached["encoder"] != SCHEMA or cached["channels"].shape != (VISION_WIDTH, 32):
            raise ValueError("Regenerate the VLA feature cache for this encoder")
        return cached["channels"]
    files = [root / "data" / f"{g}-train-{i:05d}.npz" for g in GROUPS for i in range(8)]
    views = [(f[0].copy(), w[0].copy()) for f, w in _views(files)]
    front, wrist = (np.stack(v) for v in zip(*views, strict=True))
    x = torch.cat([encoder.images(f, w) for f, w in zip(
        np.array_split(front, 5), np.array_split(wrist, 5), strict=True
    )]).reshape(-1, VISION_WIDTH)
    x = x - x.mean(0)
    _, vectors = torch.linalg.eigh(x.T @ x)
    channels = vectors[:, -32:].contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(path, {"encoder": SCHEMA, "channels": channels})
    return channels


def _setup(root):
    device = camera_device()
    torch.set_num_threads(2)
    encoder = FrozenEncoder().to(device)
    channels = _project(encoder, root)
    digest = sha256(channels.contiguous().cpu().numpy().tobytes()).hexdigest()
    return encoder, channels, digest


def _encode(encoder, channels, front, wrist, batch):
    return torch.cat([
        encoder.images(front[i:i+batch], wrist[i:i+batch]) @ channels
        for i in range(0, len(front), batch)
    ])


def _save(output, data):
    tmp = output.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(output)


def _pending(paths, paired, digest):
    missing = []
    for i, path in paths.items():
        if not path.exists():
            missing.append(i)
            continue
        existing = torch.load(path, weights_only=True, mmap=True)
        if bool(existing.get("order")) != paired:
            raise ValueError(f"{path} has a different --paired setting. Use separate indices.")
        if existing["channels_sha256"] != digest or existing["encoder"] != SCHEMA:
            raise ValueError(f"{path} was prepared with a different encoder or projection")
    return missing


@torch.inference_mode()
def prepare_dense(root, groups, split, start, count, batch=24, paired=False):
    """Replay every turn and save only projected features, labels and provenance."""
    from .vla_data import episodes

    if paired and not set(groups) <= {"sort", "sort_three"}:
        raise ValueError("--paired requires --groups sort and/or sort_three")
    encoder, channels, digest = _setup(root)
    cache = root / "dense" / "features"
    cache.mkdir(parents=True, exist_ok=True)
    for group in groups:
        orders = ("", "-reverse") if paired else ("",)
        for suffix in orders:
            paths = {
                i: cache / f"{group}-{split}-{i:05d}{suffix}.pt"
                for i in range(start, start + count)
            }
            missing = _pending(paths, paired, digest)
            for i, ep in episodes(
                group, split, missing, dense=True, paired=paired, reverse=bool(suffix)
            ):
                data = {
                    "images": _encode(encoder, channels, ep["front"], ep["wrist"], batch),
                    "steps": torch.tensor(ep["steps"], dtype=torch.long),
                    "actions": torch.tensor(ep["actions"], dtype=torch.float32),
                    "command": ep["command"], "success": ep["success"],
                    "channels_sha256": digest, "encoder": SCHEMA,
                }
                if paired:
                    data["order"] = ep["order"]
                _save(paths[i], data)
                print(paths[i], len(data["steps"]), "pairs, success", data["success"], flush=True)


@torch.inference_mode()
def prepare(root=ROOT, batch=24):
    encoder, channels, digest = _setup(root)
    cache = root / "sparse" / "features"
    cache.mkdir(parents=True, exist_ok=True)
    for group in ALL:
        sources = sorted(p for sub in ("data", "initial") for p in (root / sub).glob(
            f"{group}-train-*.npz"))
        paths = _pending({p: cache / (p.stem + ".pt") for p in sources}, False, digest)
        if not paths:
            continue
        for start in range(0, len(paths), 32):
            block = paths[start:start+32]
            cameras = list(_views(block))
            lengths = [len(a) for a, _ in cameras]
            front, wrist = (np.concatenate(v) for v in zip(*cameras, strict=True))
            images = _encode(encoder, channels, front, wrist, batch)
            for path, image in zip(block, images.split(lengths), strict=True):
                with np.load(path) as ep:
                    data = {
                        "images": image.clone(), "steps": torch.tensor(ep["steps"], dtype=torch.long),
                        "actions": torch.tensor(ep["actions"], dtype=torch.float32),
                        "channels_sha256": digest, "encoder": SCHEMA,
                    }
                _save(cache / (path.stem + ".pt"), data)
        print(group, len(paths), "episodes cached", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dense", action="store_true", help="Replay and encode every control step.")
    parser.add_argument("--paired", action="store_true", help="Demonstrate both pad pickup orders.")
    parser.add_argument("--groups", nargs="+", choices=ALL, default=ALL)
    parser.add_argument("--split", choices=("train", "guard", "test"), default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    if args.paired and not args.dense:
        parser.error("--paired requires --dense")
    if args.dense:
        if args.start < 0 or not args.count or args.count < 1:
            parser.error("Dense replay needs a nonnegative --start and positive --count")
        prepare_dense(
            args.root, args.groups, args.split, args.start, args.count, args.batch, args.paired
        )
    else:
        prepare(args.root, args.batch)
