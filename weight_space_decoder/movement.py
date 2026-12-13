"""Export and run self-contained SO-101 movement policies in the simulator.

The v0.2.0 installer downloaded one bundle. A saved policy contains the trained pickup,
one transfer direction, and optionally the wrist correction for placements.
Neither file requires a SmolVLA base model or a separate checkpoint at runtime.
"""

import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.torch import save
import torch

from .grasp_aim import OBSERVE, correction
from .grasp_camera import camera_inputs
from .grasp_pickup import Pickup
from .grasp_table import saturation_filter
from .grasp_transfer import features
from .so101 import JOINTS
from .synthetic_scene import FPS, FRAMES

CHECKPOINT = Path(".runs/movement/movement.safetensors")
FORMAT = "so101-movement-v1"
DIRECTIONS = {-1: "left", 0: "hold", 1: "right"}
PICKUP_FRAMES = 62
_SHARED = dict(format=FORMAT, joints=list(JOINTS), fps=FPS, frames=FRAMES, units="radians",
               wrist="rgb-u8-256", pickup_frames=PICKUP_FRAMES, mask="saturation-61")
_BUNDLE = dict(_SHARED, kind="bundle", directions=list(DIRECTIONS), aim_frame=OBSERVE)
_TRANSFER_SHAPES = {"center": (10,), "scale": (10,), "mean": (528,), "coefficients": (10, 528)}
_AIM_SHAPES = {"center": (775,), "scale": (775,), "intercept": (), "coefficients": (775,)}


def _policy_schema(direction, late):
    if type(direction) is not int or direction not in DIRECTIONS or type(late) is not bool:
        raise ValueError("Choose -1 for left, 0 for hold or 1 for right and a boolean wrist option")
    enabled = late and direction != 0
    return dict(_SHARED, kind="policy", direction=direction, late=enabled,
                aim_frame=OBSERVE if enabled else None)


def _read(path, *, bundle):
    """Check the controller type, joint order, tensor names, shapes and units."""
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            schema = json.loads((handle.metadata() or {}).get("movement", "null"))
            if not isinstance(schema, dict):
                raise ValueError("Expected SO-101 movement metadata")
            expected = _BUNDLE if bundle else _policy_schema(schema.get("direction"), schema.get("late"))
            if schema != expected:
                raise ValueError("Movement metadata does not match the requested model format")
            tensors = {name: handle.get_tensor(name) for name in handle.keys()}
    except SafetensorError as error:
        raise ValueError("Invalid movement safetensors file") from error

    # Infer expected pickup tensor shapes from the exact training architecture.
    with torch.random.fork_rng(devices=[]):
        pickup = Pickup(PICKUP_FRAMES)
    specs = {f"pickup.{k}": (v.shape, v.dtype) for k, v in pickup.state_dict().items()}
    for direction in DIRECTIONS if bundle else [schema["direction"]]:
        prefix = f"transfer.{DIRECTIONS[direction]}."
        specs.update({prefix + k: (shape, torch.float64) for k, shape in _TRANSFER_SHAPES.items()})
    if bundle or schema["late"]:
        specs.update({f"aim.{k}": (shape, torch.float64) for k, shape in _AIM_SHAPES.items()})
    if tensors.keys() != specs.keys():
        raise ValueError("Missing or unexpected movement tensors")
    for name, (shape, dtype) in specs.items():
        tensor = tensors[name]
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.isfinite().all():
            raise ValueError(f"Invalid movement tensor {name}")
        if name.endswith("scale") and (tensor <= 0).any():
            raise ValueError(f"Expected positive normalization scales in {name}")
    return schema, tensors, pickup


def validate_bundle(path):
    """Validate an installed multi-direction bundle and return its metadata."""
    return _read(path, bundle=True)[0]


def validate_movement(path):
    """Validate a saved single-direction policy and return its metadata."""
    return _read(path, bundle=False)[0]


def export_movement(source, output, direction: int, *, late=False):
    """Write only the learned weights needed by this task to a new file."""
    schema = _policy_schema(direction, late)
    _, tensors, _ = _read(source, bundle=True)
    prefixes = ("pickup.", f"transfer.{DIRECTIONS[direction]}.")
    if schema["late"]:
        prefixes += ("aim.",)
    selected = {k: v for k, v in tensors.items() if k.startswith(prefixes)}
    metadata = {"movement": json.dumps(schema, sort_keys=True, separators=(",", ":"))}
    data = save(selected, metadata=metadata)
    with Path(output).open("xb") as stream:
        stream.write(data)
    return schema


def _inputs(state_rad, wrist):
    state, image = np.asarray(state_rad, dtype=np.float64), np.asarray(wrist)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Expected six finite joint angles in radians")
    if image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 256×256 uint8 RGB wrist image")
    return state, image


class Movement:
    """Predict absolute joint targets. The simulator applies its own joint limits."""

    def __init__(self, metadata, tensors, pickup):
        self.metadata = metadata
        self.direction = metadata["direction"]
        self.late = metadata["late"]
        pickup.load_state_dict({k: tensors[f"pickup.{k}"] for k in pickup.state_dict()})
        self.pickup = pickup.eval().requires_grad_(False)
        prefix = f"transfer.{DIRECTIONS[self.direction]}."
        self.transfer = {k: tensors[prefix + k] for k in _TRANSFER_SHAPES}
        # torch.linalg.solve returned the training coefficients in column-major
        # order. Restore it after safetensors storage to match CPU rounding.
        self.transfer["coefficients"] = self.transfer["coefficients"].T.contiguous().T
        # Put wrist weights back on PyTorch-aligned storage so the CPU dot
        # product follows the same rounding as the original checkpoint.
        self.aim = tuple(tensors[f"aim.{k}"].clone() for k in _AIM_SHAPES) if self.late else None

    @torch.inference_mode()
    def plan(self, state_rad, wrist):
        """Use the initial state and first wrist view to predict 150 six-joint commands."""
        state, image = _inputs(state_rad, wrist)
        x = camera_inputs(state[None], saturation_filter(image)[None])
        prefix = self.pickup(x).double()
        model = self.transfer
        normalized = (features(prefix) - model["center"]) / model["scale"]
        tail = model["mean"] + normalized @ model["coefficients"]
        path = torch.cat((prefix[0], tail.reshape(-1, 6)))
        if not path.isfinite().all():
            raise ValueError("Movement model predicted nonfinite joint angles")
        return path.numpy()

    @torch.inference_mode()
    def adjust(self, path, state_rad, wrist):
        """After 88 commands, gradually correct the remaining shoulder turn."""
        result = np.array(path, dtype=np.float64, copy=True)
        if result.shape != (FRAMES, 6) or not np.isfinite(result).all():
            raise ValueError("Expected a complete finite movement plan")
        if not self.late:
            return result
        state, image = _inputs(state_rad, wrist)
        grid = image.reshape(16, 16, 16, 16, 3).mean((1, 3)) / 255.
        delta = correction(self.aim, np.r_[state, self.direction, grid.ravel()])
        ramp = np.linspace(0, 1, 13)
        result[OBSERVE:, 0] += delta * np.r_[ramp, np.ones(FRAMES - OBSERVE - len(ramp))]
        return result


def load_movement(path):
    """Load a saved policy on CPU using only the contents of the given file."""
    return Movement(*_read(path, bundle=False))
