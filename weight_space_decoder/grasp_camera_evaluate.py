"""Compare frozen generated policies with an extra wrist model on validation scenes."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .full_adapter import FullAdapterSwap
from .grasp_camera import camera_inputs, load_reach, load_wrist
from .multilayer_evaluate import SEED_STRIDE, load_settings, verify_export, write_json
from .multilayer_generator import digest
from .policy import Profile, SO101Policy
from .synthetic_rollout import play
from .synthetic_scene import FPS, FRAMES, SyntheticScene


def blend_weights(hold):
    """Use the demonstration's approach, close, lift and release times."""
    frames = np.arange(FRAMES)

    def ramp(first, last):
        phase = np.clip((frames - first) / (last - first), 0, 1)
        return .5 - .5 * np.cos(np.pi * phase)

    pan = ramp(0, 17)
    if not hold:
        pan *= 1 - ramp(61, 88)
    arm = ramp(17, 31) * (1 - ramp(43, 61))
    return torch.from_numpy(np.stack([pan, arm, arm, arm], axis=1))


class Aim:
    """Shift the approach once, then let later wrist observations update the policy."""

    def __init__(self, model, kind, hold):
        self.model = model
        self.kind = kind
        self.weights = blend_weights(hold)
        self.delta = None

    @torch.no_grad()
    def __call__(self, start, states, images, draws):
        raw = draws.mean(1).double()
        if start == 0:
            target = self.model(camera_inputs(states, images)).double()
            if self.kind == "wrist":
                # The nominal pickup radius is 211.2 mm in the original scenes.
                target = -torch.asin(target[:, None] / 211.2)
            self.delta = target - raw[:, 32, :target.shape[1]]
        if self.kind == "refresh" and start:
            if start == 50:
                # Match the last command at the join. Hand control back over 12 actions.
                delta = self.previous - raw[:, 0, :4]
                fade = torch.from_numpy(.5 + .5 * np.cos(np.pi * np.arange(12) / 11))
                raw[:, :12, :4] += delta[:, None] * fade[None, :, None]
            return raw[:, None]
        width = self.delta.shape[1]
        offset = self.delta[:, None, :] * self.weights[start:start + 50, :width]
        if self.kind == "wrist":
            # The original pan experiment shifted each draw before averaging.
            result = draws.to(torch.float64, copy=True)
            result[:, :, :, :1] += offset[:, None]
            return result
        raw[:, :, :width] += offset
        if self.kind == "refresh":
            self.previous = raw[:, -1, :4].clone()
        return raw[:, None]


def run(tasks, exports, profile, checkpoint, output, *, kind, seed_base, device):
    if kind not in {"wrist", "reach", "refresh"} or seed_base not in {87_000_000, 88_000_000, 89_000_000}:
        raise ValueError("Choose a camera experiment and a camera validation seed range")
    settings = load_settings(tasks)["val"]
    provenance, hashes = verify_export(exports, "val", settings)
    config = Profile.load(profile)
    if (config.units != "radians" or config.fps != FPS or config.chunk_size != 50
            or list(config.cameras) != ["wrist"]):
        raise ValueError("Expected a 30 Hz wrist camera profile with radians and 50-action chunks")
    output.mkdir(parents=True, exist_ok=False)
    model = (load_wrist if kind == "wrist" else load_reach)(checkpoint)
    runner = SO101Policy(config, device=device, num_steps=1)
    swap = FullAdapterSwap(runner.policy)
    summary = dict(split="val", kind=kind, base=seed_base, trials_per_task=10, export=provenance,
                   probe=digest(checkpoint), tasks=digest(tasks), profile=digest(profile), batches=[],
                   counts={"raw": [0, 0, 0], "assisted": [0, 0, 0]})
    try:
        for index, task in settings:
            name = task["id"]
            swap.load(exports / "correct" / f"{name}.safetensors")
            for pos in (0, 5):
                seeds = [seed_base + SEED_STRIDE * index + pos + j for j in range(5)]
                adjust = Aim(model, kind, task["destination"] == "hold")
                with ExitStack() as stack:
                    scenes = [stack.enter_context(SyntheticScene(task, seed)) for seed in seeds]
                    raw = play(runner, task, scenes)
                    for scene, seed in zip(scenes, seeds, strict=True):
                        scene.reset_episode(seed)
                    assisted = play(runner, task, scenes, adjust_prediction=adjust)
                for before, after in zip(raw, assisted, strict=True):
                    if (before["initial_rad"] != after["initial_rad"]
                            or before["object_xyz"][0] != after["object_xyz"][0]):
                        raise ValueError("The two methods saw different starting positions")
                path = output / f"{index}-{pos}.json"
                write_json(path, dict(id=name, group=task["group"], seeds=seeds, raw=raw, assisted=assisted,
                                      adapter_sha256=hashes["correct", name], correction_rad=adjust.delta.tolist()))
                counts = {}
                for label, records in (("raw", raw), ("assisted", assisted)):
                    counts[label] = [sum(int(r["metrics"][key]) for r in records)
                                     for key in ("both_jaws_contact", "grasped_lift_3cm", "success")]
                    for j, count in enumerate(counts[label]):
                        summary["counts"][label][j] += count
                summary["batches"].append(dict(name=name, seeds=seeds, file=path.name,
                                               sha256=digest(path), counts=counts))
                write_json(output / "summary.json", summary)
    finally:
        swap.restore()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("wrist", "reach", "refresh"))
    for arg in ("tasks", "exports", "profile", "checkpoint", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed-base", type=int, default=87_000_000)
    print(run(**vars(parser.parse_args()))["counts"])


if __name__ == "__main__":
    main()
