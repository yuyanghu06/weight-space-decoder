"""Evaluate simulated placements with a learned pickup and a separate transfer model."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .full_adapter import FullAdapterSwap
from .grasp_camera import camera_inputs, load_reach
from .grasp_camera_evaluate import Aim
from .grasp_pickup import load_pickup
from .grasp_transfer import _apply, compare, direction, predict
from .multilayer_evaluate import SEED_STRIDE, load_settings, verify_export, write_json
from .multilayer_generator import digest
from .policy import Profile, SO101Policy
from .synthetic_rollout import play
from .synthetic_scene import FPS, SyntheticScene


class PickupOnly:
    """Return to the generated policy after lifting. Fade the pose difference over 27 commands."""

    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def __call__(self, start, states, images, draws):
        if start == 0:
            self.path = self.model(camera_inputs(states, images)).double()
            return self.path[:, None, :50]
        if start == 50:
            raw = draws.mean(1).double()
            delta = self.path[:, 61] - raw[:, 11]
            raw[:, :12] = self.path[:, 50:62]
            fade = torch.from_numpy(.5 + .5 * np.cos(np.pi * np.arange(1, 28) / 27))
            raw[:, 12:39] += delta[:, None] * fade[None, :, None]
            self.pan = raw[:, 39:50, 0].mean(1)
            return raw[:, None]
        return draws


def validation(runner, task, scenes, pickup, models, reach):
    seeds = [scene.seed for scene in scenes]
    curve = PickupOnly(pickup)
    methods = {}
    callbacks = dict(raw=None, reach=Aim(reach, "reach", task["destination"] == "hold"), curve=curve)
    for name, adjust in callbacks.items():
        for scene, seed in zip(scenes, seeds, strict=True):
            scene.reset_episode(seed)
        records = play(runner, task, scenes, adjust_prediction=adjust)
        methods[name] = [r["metrics"] for r in records]
    for name, signal in (("transfer", curve.pan), ("reverse", -curve.pan)):
        for scene, seed in zip(scenes, seeds, strict=True):
            scene.reset_episode(seed)
        tail = predict(models, curve.path, signal)
        _apply(scenes, torch.cat((curve.path, tail), dim=1))
        methods[name] = [s.metrics() for s in scenes]
    return dict(id=task["id"], seeds=seeds, methods=methods, pan=curve.pan.tolist(),
                direction=direction(curve.pan).tolist())


def run(split, tasks, exports, profile, pickup, transfer, output, reach=None):
    if split not in ("val", "test") or (split == "val") != (reach is not None):
        raise ValueError("Supply the four-angle model only for validation")
    settings = load_settings(tasks)[split]
    provenance, hashes = verify_export(exports, split, settings)
    config = Profile.load(profile)
    if (config.units != "radians" or config.fps != FPS or config.chunk_size != 50
            or list(config.cameras) != ["wrist"]):
        raise ValueError("Expected 30 Hz wrist images and 50-command radian outputs")
    saved = torch.load(transfer, map_location="cpu", weights_only=True)
    pickup_model = load_pickup(pickup)
    pickup_data = torch.load(pickup, map_location="cpu", weights_only=True)
    if (pickup_model.frames != 62 or pickup_data["groups"] != saved["groups"]
            or pickup_data["accepted_sha256"] != saved["accepted_sha256"]):
        raise ValueError("Pickup and transfer require the same training skills and a 62-command pickup")
    reach_model = load_reach(reach) if reach else None
    base = 93_000_000 if split == "val" else 95_000_000
    summary = dict(split=split, base=base, tasks=digest(tasks), profile=digest(profile),
                   pickup=digest(pickup), transfer=digest(transfer), reach=digest(reach) if reach else None,
                   export=provenance, trials=[], counts={})
    output.mkdir(parents=True, exist_ok=False)
    runner = SO101Policy(config, device="cpu", num_steps=1)
    swap = FullAdapterSwap(runner.policy)
    try:
        for idx, task in settings:
            name = task["id"]
            swap.load(exports / "correct" / f"{name}.safetensors")
            seeds = [base + SEED_STRIDE * idx + i for i in range(5)]
            with ExitStack() as stack:
                scenes = [stack.enter_context(SyntheticScene(task, seed)) for seed in seeds]
                args = (runner, task, scenes, pickup_model, saved["models"])
                trial = validation(*args, reach_model) if reach else compare(*args)
            trial["adapter_sha256"] = hashes["correct", name]
            summary["trials"].append(trial)
            for mode, rows in trial["methods"].items():
                counts = summary["counts"].setdefault(mode, [0, 0, 0])
                for i, key in enumerate(("both_jaws_contact", "grasped_lift_3cm", "success")):
                    counts[i] += sum(int(r[key]) for r in rows)
            write_json(output / "summary.json", summary)
    finally:
        swap.restore()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    for argument in ("tasks", "exports", "profile", "pickup", "transfer", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--reach", type=Path, help="Four-angle checkpoint, for validation only")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    print(run(**vars(parser.parse_args()))["counts"])
