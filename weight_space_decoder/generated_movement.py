"""Run complete generated SO-101 movement weights, one policy per batch row."""

import json
from math import prod
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.torch import save
import torch
from torch.nn import functional as F

from .grasp_aim import MAX_CORRECTION, OBSERVE
from .grasp_camera import camera_inputs
from .grasp_pickup import Pickup
from .grasp_table import saturation_filter
from .so101 import JOINTS
from .synthetic_scene import FPS, FRAMES

PICKUP_FRAMES = 62
TAIL = (FRAMES - PICKUP_FRAMES) * len(JOINTS)
FULL_CORRECTION = 100
_SCHEMA = dict(format="so101-generated-movement-v1", units="radians", joints=list(JOINTS),
               frames=FRAMES, pickup_frames=PICKUP_FRAMES, fps=FPS,
               wrist="rgb-u8-256", mask="saturation-61")
_FEEDBACK_SCHEMA = dict(_SCHEMA, format="so101-generated-movement-v2", feedback_frame=OBSERVE,
                        feedback_inputs=["state_rad", "pan_rad_at_index_100", "rgb_16x16_div_255"],
                        feedback_limit_rad=MAX_CORRECTION, feedback_full_frame=FULL_CORRECTION)


def _layout():
    # Read shapes in training order without allocating parameters or sampling weights.
    with torch.device("meta"):
        pickup = Pickup(PICKUP_FRAMES)
    return {f"pickup.{k}": tuple(v.shape) for k, v in pickup.state_dict().items()} | {
        "transfer.center": (10,), "transfer.scale": (10,),
        "transfer.mean": (TAIL,), "transfer.coefficients": (10, TAIL),
    }


_BASE = _layout()
_SHAPES = {False: _BASE, True: _BASE | {"feedback.weight": (775,), "feedback.bias": (1,)}}
_SIZES = {key: tuple(map(prod, layout.values())) for key, layout in _SHAPES.items()}


def shapes(feedback=False):
    """Return the ordered tensor names and unbatched dimensions of one policy."""
    return _SHAPES[feedback].copy()


def flat_size(feedback=False):
    return sum(_SIZES[feedback])


def flatten(state):
    """Pack one set of named float32 weights in canonical row-major order."""
    layout = _SHAPES["feedback.weight" in state]
    if state.keys() != layout.keys():
        raise ValueError("Missing or unexpected generated movement tensors")
    parts = []
    for name, shape in layout.items():
        value = state[name]
        if value.shape != shape or value.dtype != torch.float32:
            raise ValueError(f"Expected float32 {name} with shape {shape}")
        parts.append(value.reshape(-1))
    return torch.cat(parts)


def unpack(flat):
    """Return differentiable views of a [policies, parameters] matrix."""
    if flat.ndim != 2 or flat.shape[1] not in (flat_size(), flat_size(True)) or flat.dtype != torch.float32:
        raise ValueError(f"Expected a float32 policy matrix with {flat_size()} or {flat_size(True)} columns")
    feedback = flat.shape[1] == flat_size(True)
    parts = flat.split(_SIZES[feedback], dim=1)
    return {name: value.reshape(len(flat), *shape)
            for (name, shape), value in zip(_SHAPES[feedback].items(), parts, strict=True)}


def predict(flat, x):
    """Map B policies and B×S first views to B×S×150×6 unconstrained radian targets."""
    weights = unpack(flat)
    if x.ndim != 3 or x.shape[0] != len(flat) or x.shape[2] != 18 or x.dtype != torch.float32:
        raise ValueError("Expected float32 [B, S, 18] camera inputs for the same B policies")

    def linear(name, inputs):
        bias = weights[f"pickup.{name}.bias"][:, None]
        matrix = weights[f"pickup.{name}.weight"].transpose(1, 2)
        # Match the batched specialist fit, including rounding before the bias add.
        return torch.bmm(inputs, matrix) + bias

    z = (x - weights["pickup.x_mean"][:, None]) / weights["pickup.x_scale"][:, None]
    residual = z
    for layer in (0, 2, 4):
        residual = F.silu(linear(f"residual.{layer}", residual))
    scores = linear("linear", z) + linear("residual.6", residual)
    curve = torch.bmm(scores, weights["pickup.basis"]).unflatten(-1, (PICKUP_FRAMES, 6))
    pickup = weights["pickup.y_mean"][:, None] + weights["pickup.y_scale"][:, None] * curve

    # Same ten inputs as grasp_transfer.features, retaining float32 throughout.
    features = torch.cat((pickup[:, :, 32, :4], pickup[:, :, 61]), dim=-1)
    normalized = (features - weights["transfer.center"][:, None]) / weights["transfer.scale"][:, None]
    tail = weights["transfer.mean"][:, None] + torch.bmm(normalized, weights["transfer.coefficients"])
    return torch.cat((pickup, tail.unflatten(-1, (FRAMES - PICKUP_FRAMES, 6))), dim=2)


def _validate(flat):
    state = unpack(flat.unsqueeze(0))
    if not flat.isfinite().all():
        raise ValueError("Expected finite generated movement weights")
    for name, value in state.items():
        if name.endswith("scale") and (value <= 0).any():
            raise ValueError(f"Expected positive scales in {name}")
    return {name: value[0] for name, value in state.items()}


def save_policy(flat, path):
    """Write a standalone generated policy with its joint order and camera contract."""
    state = _validate(flat.detach().cpu())
    schema = _FEEDBACK_SCHEMA if "feedback.weight" in state else _SCHEMA
    metadata = {"generated_movement": json.dumps(schema, sort_keys=True, separators=(",", ":"))}
    data = save(state, metadata=metadata)
    with Path(path).open("xb") as stream:
        stream.write(data)


def load_policy(path):
    """Load and validate one generated policy on CPU without any other checkpoint."""
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = (handle.metadata() or {}).get("generated_movement", "null")
            expected = _FEEDBACK_SCHEMA if "feedback.weight" in handle.keys() else _SCHEMA
            if json.loads(metadata) != expected:
                raise ValueError("Generated movement metadata does not match the policy format")
            flat = flatten({name: handle.get_tensor(name) for name in handle.keys()})
    except SafetensorError as error:
        raise ValueError("Invalid generated movement safetensors file") from error
    _validate(flat)
    return flat


def _wrist(wrist):
    image = np.asarray(wrist)
    if image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 256×256 uint8 RGB wrist image")
    return image


@torch.inference_mode()
def plan(flat, state, wrist):
    """Use the first view to return a 150×6 NumPy array. The simulator applies limits."""
    x = camera_inputs(np.asarray(state)[None], saturation_filter(_wrist(wrist))[None])
    path = predict(flat[None], x[None].to(flat.device))[0, 0]
    if not path.isfinite().all():
        raise ValueError("Generated movement predicted nonfinite joint angles")
    return path.cpu().numpy()


@torch.inference_mode()
def adjust(flat, path, state, wrist):
    """After 88 commands, correct only the remaining pan using this policy's second view."""
    weights = unpack(flat[None])
    result = np.asarray(path).copy()
    if result.shape != (FRAMES, 6) or not np.isfinite(result).all():
        raise ValueError("Expected a complete finite movement plan")
    if "feedback.weight" not in weights:
        return result

    angles = np.asarray(state, dtype=np.float32)
    if angles.shape != (6,) or not np.isfinite(angles).all():
        raise ValueError("Expected six finite joint angles in radians")
    grid = _wrist(wrist).reshape(16, 16, 16, 16, 3).mean((1, 3)) / 255.
    values = np.r_[angles, result[FULL_CORRECTION, 0], grid.ravel()].astype(np.float32)
    inputs = torch.from_numpy(values).to(flat.device)
    delta = weights["feedback.bias"][0, 0] + torch.dot(inputs, weights["feedback.weight"][0])
    if not delta.isfinite():
        raise ValueError("Generated movement predicted a nonfinite correction")
    ramp = np.linspace(0., 1., FULL_CORRECTION - OBSERVE + 1)
    scale = np.r_[ramp, np.ones(FRAMES - FULL_CORRECTION - 1)]
    result[OBSERVE:, 0] += np.clip(delta.item(), -MAX_CORRECTION, MAX_CORRECTION) * scale
    return result
