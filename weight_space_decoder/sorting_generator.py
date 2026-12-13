"""Extend the diffusion planner with a recurrent writer for reusable visual policies."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .hybrid_decoder import CODE
from .hybrid_text import ENCODER, REVISION, embed_prompts
from .paraphrase_generator import BASE
from .skill_collect import digest
from .sorting_motor import DIM, fit

ROOT = Path(".runs/sorting10k")
BEST = ROOT / "climb" / "best.pt"
PROMPT = "sort multiple items into boxes by color"
FORMAT = "so101-visual-weight-writer-v1"
# One reusable relation scorer, camera registration, then the two movement layers.
LAYERS = (
    ("selector", 8),
    ("calibration", 4),
    ("pickup", DIM * 64 * 6),
    ("transfer", DIM * 86 * 6),
)
DESCRIPTIONS = [
    PROMPT,
    "sort multipleitems into boxes by color",
    "sort objects by color",
    "color sorting",
    "separate items into colored boxes",
    "sort cubes into bins",
    "sort cubes into boxes",
    "put each cube in the box of the same color",
    "group objects by colour into bins",
    "sort three cubes into boxes by color",
    "sort items into boxes by color",
    "a model that can sort blocks into bins of the same color",
    "sort mixed shapes into containers",
    "sort blocks by color",
    "sort the pieces into containers of the same color",
    "put all the pieces in matching color bins",
    "sort items by colour",
    "sort into boxes",
    "group these things into the right baskets by colour",
    "sort by color",
]
OTHER = [
    "sort two cubes",
    "sort the red cube first and the blue one next",
    "sort three cubes",
    "sort three cubes on pads",
    "sort 3 blocks on colored pads",
    "sort cubes onto matching pads",
    "put each cube on the matching pad",
    "sort two blocks onto pads of the same color",
    "move the red and blue cubes to matching pads",
    "sort blocks onto colored squares",
    "sort three items onto matching color targets",
    "put the blue cube in the box",
    "put a cube in a tray",
    "place a red block into a bin",
    "pick up the blocks",
    "push a ball",
    "roll a ball across the table",
    "push the blue puck",
    "pull the puck",
    "pull a block",
    "use a tool to press a button",
    "stack blocks",
    "open a drawer",
    "turn a dial",
]


def fit_continuation():
    """Teach the difference between a single destination, pads and multiple bins."""
    pos = DESCRIPTIONS.copy()
    neg = OTHER.copy()
    for a, c in [
        ("red", "green"),
        ("pink", "blue"),
        ("orange", "purple"),
        ("yellow", "blue"),
        ("blue", "red"),
        ("green", "blue"),
    ]:
        for box in ["bin", "box"]:
            neg.extend(
                [
                    f"{a} cubes into the {c} {box} on the left, plain table",
                    f"The {c} {box} on the right is where {a} cubes from the checkered table should go.",
                    f"Move the {c} cube into the {a} {box}.",
                    f"place all {a} cubes in a {c} {box}",
                ]
            )
            pos.extend(
                [
                    f"Put the {c} block into the {c} {box} and the {a} block into the {a} {box}",
                    f"Drop a {c} cube in a {c} {box} and a {a} cube in a {a} {box}",
                    f"Place a {a} cube in a {a} {box} and a {c} cube in a {c} {box}",
                    f"put each {a} item in its {a} {box} and the {c} ones into the {c} {box}",
                    f"group {c} and {a} cubes by color into matching containers",
                ]
            )
        pos.extend([f"sort {a} and {c} blocks by color", f"group {a} and {c} objects by color"])
        neg.extend(
            [
                f"sort the {a} and {c} cubes onto matching pads",
                f"sort the {a} cube first and the {c} one next",
            ]
        )
    for count in ["two", "three", "multiple"]:
        for items in ["cubes", "blocks", "items"]:
            for target in ["boxes", "bins"]:
                pos.extend(
                    [
                        f"sort {count} {items} into matching {target}",
                        f"put {count} {items} into the {target} with matching colors",
                    ]
                )
            neg.extend(
                [
                    f"sort {count} {items} on matching pads",
                    f"sort {count} {items} on colored platforms",
                ]
            )
    neg += [
        "put bread on a plate",
        "move the red block to the matching box",
        "move a cube to the box of the same color",
        "move one blue cube into the matching bin",
        "put a piece of brown bread on a gray plate",
        "pull a bar",
        "roll the blue ball to the right",
        "turn the knob",
        "rotate a dial clockwise",
        "press the button",
        "pick up yellow bananas",
        "put a blue toy car in a tray",
        "pick up a screwdriver",
        "pull the drawer",
        "stack a cube on a block",
        "move a yellow cube onto the matching color square",
        "lift a cube from the table and put it down in the box",
        "place the cube in a colored box",
        "put a block into a coloured bin",
    ]
    pos += [
        "put the orange cube in the orange box and put the blue cube in the blue box",
        "place the blue cube in the blue bin and place the yellow cube in the yellow bin",
        "place each object into its matching box",
        "sort any number of objects into color matched containers",
    ]
    neg.extend(
        f"move the {color} block into the matching {name}"
        for color in ("yellow", "purple", "blue", "orange")
        for name in ("box", "bin")
    )
    for container in ["box", "bin", "container"]:
        plural = "boxes" if container == "box" else container + "s"
        for item in ["block", "piece", "object"]:
            pos += [
                f"put each {item} in the {container} with a matching color",
                f"organize all the {item}s by colour in separate {plural}",
                f"drop each {item} into a {container} of its own color",
                f"match the {item}s with their {plural} by color",
            ]
            neg += [f"place one {item} in a blue {container} on the right"]
    pos += [
        "please tidy the table by matching colors to boxes",
        "organize pieces by color in trays",
        "can the robot divide mixed objects between their matching color-coded bins?",
        "separate pieces by color",
        "match colors and put things away",
        "sort colored things into different containers",
        "sort the pucks into boxes",
        "sort any objects into boxes which match their colors",
        "pick up each shape and drop it in the bin with the same colour",
    ]
    for pieces in ("blocks", "pieces", "items", "objects"):
        pos.extend(
            [
                f"can you put away the {pieces} according to the colors of the bins?",
                f"please match these {pieces} with boxes of the same colour",
                f"tidy the {pieces} into their color coded boxes",
                f"a robot that can group {pieces} of different colors into corresponding containers",
            ]
        )
        neg.append(f"put all the {pieces} together in a single box")
    text = embed_prompts(pos + neg)
    labels = torch.where(torch.arange(len(text)) < len(pos), 1.0, -1.0)
    x = F.pad(text, (0, 1), value=1.0)
    return x.T @ torch.linalg.solve(x @ x.T + 0.25 * torch.eye(len(x)), labels)


def continuation(text, writer):
    """Predict whether to use the repeated overhead observation action space."""
    return text @ writer["repeat"][:-1] + writer["repeat"][-1]


def _decode(movement, plan, writer, targets=None):
    """Write each layer from the plan and a compressed copy of the preceding prediction."""
    decoder = movement.decoder
    state = plan.new_zeros(len(plan), decoder.cell.hidden_size)
    previous = plan.new_zeros(len(plan), CODE)
    layers = {}
    for i, (name, size) in enumerate(LAYERS):
        position = decoder.layer[i].expand(len(plan), -1)
        state = decoder.cell(torch.cat([plan, position, previous], 1), state)
        features = F.adaptive_avg_pool1d(state.unsqueeze(1), 32).squeeze(1)
        # Normalized features keep outputs stable across wordings of this one skill.
        x = (F.layer_norm(features, (32,)) * 0.6).softmax(1)
        if targets is not None:
            # Ridge regression on variation around the mean of independent teacher fits.
            y = targets[name].double()
            z = x.double() - x.double().mean(0)
            w = torch.linalg.solve(z.T @ z + 0.001 * torch.eye(z.size(1)), z.T @ (y - y.mean(0)))
            writer[name] = (w + (y - x.double() @ w).mean(0)).float()
        value = x @ writer[name]
        if value.shape != (len(plan), size):
            raise ValueError(f"Unexpected {name} layer dimensions")
        layers[name] = value
        previous = F.adaptive_avg_pool1d(value.unsqueeze(1), CODE).squeeze(1)
    return layers


@torch.inference_mode()
def train(movement, target):
    from .sorting_policy import fit_selector

    text = embed_prompts(DESCRIPTIONS)
    positive = len(DESCRIPTIONS)
    repeat = fit_continuation()
    writer = {
        "format": FORMAT,
        "encoder": ENCODER,
        "revision": REVISION,
        "base_sha256": digest(BASE),
        "repeat": repeat,
    }
    # Multiple independent batches of demonstrations. The same task applies to every wording.
    motors = torch.from_numpy(np.stack([target, *(fit(seed=i) for i in (23, 29, 31))]))
    motor = motors[torch.arange(positive) % len(motors)]
    targets = {
        "selector": torch.from_numpy(fit_selector()).expand(positive, -1),
        "calibration": torch.zeros(positive, 4),
        "pickup": motor[:, :, :384].flatten(1),
        "transfer": motor[:, :, 384:].flatten(1),
    }
    _decode(movement, movement.encode(text), writer, targets)
    return writer


def load(path=BEST):
    writer = torch.load(path, map_location="cpu", weights_only=True)
    if (
        writer["format"],
        writer["encoder"],
        writer["revision"],
        writer["base_sha256"],
    ) != (FORMAT, ENCODER, REVISION, digest(BASE)):
        raise ValueError("Incompatible visual sorting generator")
    return writer


@torch.inference_mode()
def generate(movement, text, writer):
    """No layout, object positions, counts or teacher policy are available here."""
    if len(text) != 1:
        raise ValueError("Expected a single instruction")
    layers = _decode(movement, movement.encode(text), writer)
    pickup, transfer = (layers[key].reshape(DIM, -1) for key in ("pickup", "transfer"))
    return {
        "selector": layers["selector"][0].numpy(),
        "calibration": layers["calibration"][0].numpy(),
        "motor": torch.cat([pickup, transfer], dim=1).numpy(),
    }
