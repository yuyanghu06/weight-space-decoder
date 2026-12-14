"""Check a restored training environment with one archived demonstration and VLA."""

import json
from pathlib import Path

import numpy as np
import torch

from . import vla_archive, vla_archive_eval, vla_device, vla_encoder, vla_policy
from .vla_data import Cameras

ROOT = Path(".runs/vla")
SELECTED = ROOT / "archive" / "selected"
EXAMPLE = "synth-blue-cube-gray-box-left-plain"


def _weights(record):
    expected = vla_archive_eval.accepted(SELECTED, record)
    if not expected:
        raise ValueError(f"Missing or unverified selected policy for {record.id} in {SELECTED}")
    digest, weights = vla_archive_eval._policy(SELECTED, record)
    state, channels = vla_policy.unpack(weights)
    # A missing projection must stop the check. Never fit a new one on this machine.
    saved = torch.load(ROOT / "dense/channels.pt", weights_only=True, map_location="cpu")
    if (digest != expected or saved["encoder"] != vla_encoder.SCHEMA
            or not torch.equal(saved["channels"], channels)):
        raise ValueError("Selected policy does not match the verified file and training projection")
    return digest, state, channels


def _replay(record):
    """Only the archived commands move this simulation. Check both cameras during pickup."""
    pairs = []
    with vla_archive.scene(record, record.seeds[0]) as sim, Cameras(sim) as cameras:
        for step, action in enumerate(record.actions[0].numpy()):
            if step in (0, 32):
                pairs.append(cameras.read(sim))
            sim.step(action)
        if not sim.metrics()["success"]:
            raise RuntimeError("The archived demonstration failed in MuJoCo")
    front, wrist = (np.stack(view) for view in zip(*pairs, strict=True))
    if (np.array_equal(front, wrist) or np.array_equal(front[0], front[1])
            or np.array_equal(wrist[0], wrist[1])):
        raise RuntimeError("Expected two distinct camera views that change during pickup")
    return front, wrist


@torch.no_grad()
def check():
    """Run an offline forward pass on the device used to fit individual policies."""
    camera = vla_device.camera_device()
    device = vla_device.training_device()
    record = next(row for row in vla_archive.records() if row.id == EXAMPLE)
    digest, state, channels = _weights(record)
    front, wrist = _replay(record)
    encoder = vla_encoder.FrozenEncoder().to(camera)
    images = encoder.images(front, wrist) @ channels
    instruction, _ = vla_archive_eval._command(record)
    system, command = encoder.text([vla_policy.DEFAULT_SYSTEM, instruction]).to(device)
    model = vla_policy.VLA()
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    # The two observations are independent examples, separated by 32 control steps.
    targets, _ = model(
        images[:, None].to(device), system.expand(2, -1), command.expand(2, -1)
    )
    if targets.shape != (2, 1, 6) or not torch.isfinite(targets).all():
        raise RuntimeError("Expected six finite joint targets per camera pair")
    return {
        "torch": str(torch.__version__),
        "camera_device": str(encoder.mean.device),
        "policy_device": str(targets.device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "teacher_id": record.id,
        "sha256": digest,
        "demonstration_seed": record.seeds[0],
        "demonstration_success": True,
        "camera_pairs": len(front),
        "first_prediction_rad": targets[0, 0].tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps(check(), indent=2, allow_nan=False))
