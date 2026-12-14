"""A generated arm policy. Only the two camera views and text reach its memory."""

import json
from hashlib import sha256

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .so101 import JOINTS
from .vla_encoder import SCHEMA as ENCODER
from .vla_encoder import TEXT_WIDTH, VISION_WIDTH

DEFAULT_SYSTEM = "Control the robot arm from the scene and wrist cameras. Follow the instruction."


class _View(nn.Module):
    """Learn what to keep at each patch, then read all 64 patches in spatial order."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(32, 8)
        self.spatial = nn.Linear(64 * 8, 32)

    def forward(self, view):
        patches = F.silu(self.patch(F.layer_norm(view, (32,))))
        return self.spatial(patches.flatten(-2)).tanh()


class VLA(nn.Module):
    """Predict absolute joint targets from a consecutive sequence of observations."""

    def __init__(self):
        super().__init__()
        # Align the teachers' starting weights without changing the trainer's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1701)
            self.front = _View()
            self.wrist = _View()
            self.system = nn.Linear(TEXT_WIDTH, 12)
            self.instruction = nn.Linear(TEXT_WIDTH, 12)
            self.memory = nn.GRU(32 + 32 + 12 + 12, 48, batch_first=True)
            self.action = nn.Linear(48, 6)
            # Start some memory units fast and some slow. All gates are trained.
            with torch.no_grad():
                self.memory.bias_ih_l0[48:96].copy_(torch.linspace(-1, 4, 48))

    def forward(self, images, system, instructions, hidden=None):
        """Training uses projected [B,T,2,64,32] tokens. Return [B,T,6] and memory."""
        if images.ndim != 5 or images.shape[2:] != (2, 64, 32):
            raise ValueError("Expected projected front and wrist tokens [B,T,2,64,32]")
        batch, steps = images.shape[:2]
        if system.shape != (batch, TEXT_WIDTH) or instructions.shape not in (
            (batch, TEXT_WIDTH), (batch, steps, TEXT_WIDTH)
        ):
            raise ValueError("Expected a system sentence per episode and instruction per episode or turn")
        # Frozen sentence embeddings have unit length. Set their RMS to one.
        background = self.system(system * TEXT_WIDTH**0.5).tanh()
        task = self.instruction(instructions * TEXT_WIDTH**0.5).tanh()
        if task.ndim == 2:
            task = task[:, None].expand(-1, steps, -1)
        features = torch.cat((
            self.front(images[:, :, 0]), self.wrist(images[:, :, 1]),
            background[:, None].expand(-1, steps, -1), task,
        ), dim=-1)
        states, hidden = self.memory(features, hidden)
        return self.action(states), hidden


# Layer order is also the writer's prediction order. Frozen inputs are separate.
SHAPES = {name: tuple(p.shape) for name, p in VLA().named_parameters()}


def channels_sha256(channels):
    return sha256(channels.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _schema(channels):
    record = {
        "format": "vla-gru-v1", "encoder": ENCODER, "channels_sha256": channels_sha256(channels),
        "layers": list(SHAPES.items()), "joints": JOINTS, "targets": "absolute radians", "hz": 30,
    }
    return torch.tensor(list(json.dumps(record, separators=(",", ":")).encode()), dtype=torch.uint8)


def _check(state, channels):
    if set(state) != set(SHAPES):
        raise ValueError("Expected exactly the complete VLA parameter set")
    for key, shape in {**SHAPES, "channels": (VISION_WIDTH, 32)}.items():
        value = channels if key == "channels" else state[key]
        if value.shape != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Expected finite float32 {key} of shape {shape}")


def pack(state, channels):
    """Snapshot a complete policy as a standalone safetensors-compatible dictionary."""
    weights = {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}
    channels = channels.detach().cpu().contiguous().clone()
    _check(weights, channels)
    return {**weights, "channels": channels, "schema": _schema(channels)}


def unpack(weights):
    """Verify preprocessing, architecture, joint order and the exact projection."""
    if set(weights) != set(SHAPES) | {"channels", "schema"}:
        raise ValueError("Expected the VLA weights, frozen projection and schema")
    state = {k: weights[k] for k in SHAPES}
    channels = weights["channels"]
    _check(state, channels)
    schema = weights["schema"]
    if schema.dtype != torch.uint8 or not torch.equal(schema, _schema(channels)):
        raise ValueError("VLA schema or projection mismatch")
    return state, channels


def save(weights, path):
    unpack(weights)
    save_file(weights, str(path))


def load(path):
    weights = load_file(str(path))
    unpack(weights)
    return weights


class Policy:
    """Keep an independent neural memory for each live rollout in the batch."""

    def __init__(self, weights, system, instructions):
        if not weights or system.shape != (len(weights), TEXT_WIDTH) or instructions.shape != system.shape:
            raise ValueError("Expected one policy, system prompt and instruction per rollout")
        self.system = system
        self.instructions = instructions
        self.models = []
        for tensors in weights:
            state, channels = unpack(tensors)
            if self.models and not torch.equal(channels, self.channels):
                raise ValueError("All policies must use the same frozen projection")
            self.channels = channels
            model = VLA()
            model.load_state_dict(state, strict=True)
            self.models.append(model.eval().requires_grad_(False))
        self.reset()

    def reset(self):
        self.hidden = [None] * len(self.models)

    @torch.inference_mode()
    def step(self, vision, instructions=None):
        """Project fresh tokens exactly once and predict the next six absolute targets."""
        if vision.shape != (len(self.models), 2, 64, VISION_WIDTH):
            raise ValueError(f"Expected unprojected front and wrist tokens [B,2,64,{VISION_WIDTH}]")
        if instructions is not None:
            if instructions.shape != self.system.shape:
                raise ValueError("Expected an updated instruction per rollout")
            self.instructions = instructions
        images = vision @ self.channels
        actions = []
        for i, model in enumerate(self.models):
            targets, self.hidden[i] = model(
                images[i:i+1, None], self.system[i:i+1], self.instructions[i:i+1], self.hidden[i]
            )
            actions.append(targets[0, 0])
        return torch.stack(actions)
