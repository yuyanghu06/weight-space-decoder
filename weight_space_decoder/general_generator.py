"""A shared, prompt-only weight writer for tracked tabletop objects.

The planner and recurrent cell are reused from the 100M movement model. The
output projections are learned from demonstrations, then improved in MuJoCo.
No scene, movement files, teacher library or task index is read at inference.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import general_policy, sorting_generator, sorting_policy
from .general_motor import DIM
from .hybrid_decoder import CODE
from .hybrid_text import ENCODER, REVISION
from .paraphrase_generator import BASE
from .skill_collect import digest

BEST = Path(".runs/general/climb/best.pt")
FORMAT = "so101-shared-tracked-v1"
LAYERS = ("selector", "calibration", "pickup", "transfer")
WIDTH = 48


def load(path=BEST):
    writer = torch.load(path, weights_only=True, map_location="cpu")
    if (
        writer["format"],
        writer["encoder"],
        writer["revision"],
        writer["base"],
        writer["dim"],
    ) != (FORMAT, ENCODER, REVISION, digest(BASE), DIM):
        raise ValueError("Incompatible shared weight generator")
    if writer["sorting"] != digest(sorting_generator.BEST):
        raise ValueError("Incompatible overhead writer")
    return writer


def _step(decoder, plan, index, state, previous):
    pos = decoder.layer[index].expand(len(plan), -1)
    return decoder.cell(torch.cat((plan, pos, previous), dim=1), state)


def _inputs(text, plan, state):
    # Keep a direct language signal for verbs and nouns omitted by the older
    # wording model. Pool the recurrent context to match the plan width.
    pooled = F.adaptive_avg_pool1d(state.unsqueeze(1), 32).squeeze(1)
    return torch.cat((text * 12, F.normalize(plan) * 2, F.normalize(pooled) * 2), dim=1)


def _code(x, writer):
    z = F.gelu(F.linear(x, writer["in_weight"], writer["in_bias"]))
    code = torch.tanh(6 * F.linear(z, writer["out_weight"], writer["out_bias"]))
    if "refine_in" in writer:
        z = F.gelu(F.linear(code, writer["refine_in"], writer["refine_bias"]))
        code = torch.tanh(
            6 * F.linear(z, writer["refine_out"], writer["refine_offset"])
        )
    return code


def _summary(y):
    return F.adaptive_avg_pool1d(y.unsqueeze(1), CODE).squeeze(1)


@torch.inference_mode()
def decode(movement, text, writer):
    """Return all four layer predictions and the features used to write each."""
    plan = movement.encode(text)
    decoder = movement.decoder
    state = text.new_zeros(len(plan), decoder.cell.hidden_size)
    previous = text.new_zeros(len(plan), CODE)
    layers, inputs = {}, {}
    for i, layer in enumerate(LAYERS):
        state = _step(decoder, plan, i, state, previous)
        hidden = _code(_inputs(text, plan, state), writer)
        # A continuous recurrent contribution lets the preceding prediction
        # affect the next layer even for very confident text predictions.
        context = F.adaptive_avg_pool1d(state.unsqueeze(1), WIDTH).squeeze(1)
        inputs[layer] = hidden + 0.001 * context
        layers[layer] = inputs[layer] @ writer[layer]
        previous = _summary(layers[layer])
    return layers, inputs


def unpack(layers, index=0):
    motor = torch.cat(
        [layers[key][index].reshape(DIM, -1) for key in ("pickup", "transfer")], 1
    )
    return {
        "selector": layers["selector"][index].numpy(),
        "calibration": layers["calibration"][index].numpy(),
        "motor": motor.numpy(),
    }


@torch.inference_mode()
def generate(movement, text, writer):
    if len(text) != 1:
        raise ValueError("Expected one instruction")
    # Predict the input sensor format. Both branches generate all movement
    # weights from text before the desktop chooses a simulation environment.
    if (text @ writer["sensor"][:-1] + writer["sensor"][-1]).item() > 0:
        return sorting_policy.KIND, sorting_generator.generate(
            movement, text, sorting_generator.load()
        )
    layers, _ = decode(movement, text, writer)
    return general_policy.KIND, unpack(layers)


def _train_language(features, targets, ids):
    # Learn compact signed projections of the target weights. Each coordinate
    # depends on many motor coefficients. The final readout reconstructs real
    # valued weights. It contains no task ID, classifier or stored trajectories.
    generator = torch.Generator().manual_seed(241)
    flat = targets.flatten(1)
    variable = flat - flat.mean(0)
    variable /= variable.std(0).clamp_min(0.01)
    labels = (variable @ torch.randn(flat.shape[1], WIDTH, generator=generator)).sign()[
        ids
    ]
    torch.manual_seed(928)
    net = nn.Sequential(
        nn.Linear(features.size(1), 192), nn.GELU(), nn.Linear(192, WIDTH)
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.006)
    for step in range(600):
        margins = net(features) * labels
        loss = F.relu(1.5 - margins).square().mean()
        if loss.item() < 1e-9:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(
        "Supervised writer",
        step,
        "minimum margin",
        float(margins.detach().min()),
        flush=True,
    )
    return {
        "in_weight": net[0].weight.detach(),
        "in_bias": net[0].bias.detach(),
        "out_weight": net[2].weight.detach(),
        "out_bias": net[2].bias.detach(),
    }


def _sensor(ordinary, overhead):
    x = F.pad(torch.cat((ordinary, overhead)), (0, 1), value=1.0).double()
    y = x.new_full((len(x),), -1.0)
    y[len(ordinary) :] = 1.0
    return torch.linalg.solve(x.T @ x + 0.15 * torch.eye(x.size(1)), x.T @ y).float()


def training_text():
    """Use language from the training catalog without using its geometry at prediction."""
    from .desktop_research_scenes import INDEX
    from .general_layouts import _ORIGINAL, GROUPS
    from .general_prompts import prompts

    catalog = torch.load(INDEX, weights_only=True, map_location="cpu")
    groups = {v: k for k, v in _ORIGINAL.items()}
    requests = {g: prompts(g, "train") for g in (*GROUPS, "sort_boxes")}
    assigned = {s.casefold() for row in requests.values() for s in row}
    for name, text, _ in catalog["entries"]:
        task = catalog["catalog"][name]["task"]
        g = task["behavior"] if "behavior" in task else groups[task["group"]]
        if text.casefold() not in assigned and len(requests[g]) < 100:
            requests[g].append(text)
            assigned.add(text.casefold())
    return requests


def train(movement, data):
    from .general_layouts import GROUPS
    from .hybrid_text import embed_prompts

    motor = torch.from_numpy(
        np.stack([np.load(data / f"{g}.npz")["motor"] for g in GROUPS])
    )
    examples = training_text()
    requests = [examples[g] for g in GROUPS]
    ids = torch.tensor([i for i, sentences in enumerate(requests) for _ in sentences])
    text = embed_prompts([s for sentences in requests for s in sentences])
    overhead = embed_prompts(
        list(dict.fromkeys(examples["sort_boxes"] + sorting_generator.DESCRIPTIONS))
    )
    sensor = _sensor(
        torch.cat((text, embed_prompts(sorting_generator.OTHER))), overhead
    )
    selector = torch.from_numpy(sorting_policy.fit_selector())
    # A teacher's predictions supply the initial recurrent state during fitting.
    targets = {
        "selector": selector.expand(len(motor), -1),
        "calibration": torch.zeros(len(motor), 4),
        "pickup": motor[:, :, :384].flatten(1),
        "transfer": motor[:, :, 384:].flatten(1),
    }
    with torch.no_grad():
        plan = torch.cat([movement.encode(chunk) for chunk in text.split(32)])
        state = text.new_zeros(len(plan), movement.decoder.cell.hidden_size)
        previous = text.new_zeros(len(plan), CODE)
        features = []
        for i, layer in enumerate(LAYERS):
            state = _step(movement.decoder, plan, i, state, previous)
            features.append(_inputs(text, plan, state))
            previous = _summary(targets[layer])[ids]
    writer = _train_language(torch.cat(features), motor, ids.repeat(len(LAYERS)))
    writer.update(
        format=FORMAT,
        base=digest(BASE),
        revision=REVISION,
        encoder=ENCODER,
        dim=DIM,
        sensor=sensor,
        sorting=digest(sorting_generator.BEST),
    )
    for layer, feature in zip(LAYERS, features, strict=True):
        code = _code(feature, writer).double()
        # Solve in shared feature space. Avoid allocating repeated copies of
        # the full motor matrix for individual wording examples.
        inverse = torch.linalg.solve(code.T @ code + 1e-5 * torch.eye(WIDTH), code.T)
        projection = inverse @ F.one_hot(ids, len(motor)).double()
        writer[layer] = (projection @ targets[layer].double()).float()
    return writer


if __name__ == "__main__":
    from .expanded_generator import load_generator

    torch.set_num_threads(3)
    initial = BEST.parent.parent / "initial.pt"
    writer = train(load_generator(BASE), initial.parent / "data")
    with initial.open("xb") as stream:
        torch.save(writer, stream)
