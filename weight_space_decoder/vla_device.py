"""Select hardware for camera encoding and individual VLA fitting."""

import os

import torch


def _resolve(requested, default):
    if requested is None:
        requested = os.environ.get("WSD_VLA_DEVICE", default)
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (
            device.index is not None and device.index >= torch.cuda.device_count()
        ):
            raise RuntimeError(f"Requested CUDA device {device} is unavailable")
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested MPS device is unavailable")
    elif device.type != "cpu":
        raise ValueError("Choose cpu, mps or cuda for the VLA device")
    return device


def camera_device():
    """Keep the Mac camera default. NVIDIA acceleration requires WSD_VLA_DEVICE=cuda."""
    return _resolve(None, "mps" if torch.backends.mps.is_available() else "cpu")


def training_device(requested=None):
    """A direct trainer argument takes priority over the shared environment setting."""
    return _resolve(requested, "cpu")
