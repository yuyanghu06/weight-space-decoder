"""Reproducible color-sorting scenes for the SO-101 tabletop simulator.

Each test scene has a red puck, cyan rectangular block or blue cube. All other
splits exclude these combinations but use the same shapes and colors. Pilot
and demo scenes use independent seeds and don't enter the training files.
"""

import argparse
import json
from colorsys import hsv_to_rgb
from hashlib import sha256
from itertools import combinations, product
from math import cos, sin
from pathlib import Path
from random import Random

COUNTS = {"train": 10_000, "validation": 1_000, "test": 1_000}
_STREAMS = {"train": 0, "validation": 1, "test": 2, "pilot": 3, "demo": 4}
_TEST_ONLY = {(0, "puck"), (180, "block"), (240, "cube")}


def _palettes(count):
    # Neighbors on this color wheel stay at least 76 degrees apart after jitter.
    palettes = {False: [], True: []}
    for hues in combinations(range(0, 360, 30), count):
        if any((b - a) % 360 < 90 for a, b in zip(hues, hues[1:] + hues[:1])):
            continue
        for shapes in product(("cube", "block", "puck"), repeat=count):
            pairs = tuple(zip(hues, shapes, strict=True))
            palettes[bool(_TEST_ONLY.intersection(pairs))].append(pairs)
    return palettes


_PALETTES = {count: _palettes(count) for count in (2, 3)}


def _angles(rng, count, low, high, gap):
    """Sample ordered angles with reserved space between neighbors."""
    slack = high - low - (count - 1) * gap
    offsets = sorted(rng.uniform(0, slack) for _ in range(count))
    return [low + i * gap + offset for i, offset in enumerate(offsets)]


def _xy(angle, radius):
    # World coordinates in meters about the SO-101 shoulder. Yaw uses +y.
    return [0.0388353 + radius * cos(angle), radius * sin(angle)]


def _item(rng, angle, hue, kind):
    rgb = hsv_to_rgb(
        ((hue + rng.uniform(-7, 7)) % 360) / 360,
        rng.uniform(0.82, 0.96),
        rng.uniform(0.81, 0.96),
    )
    width = rng.uniform(0.013, 0.015)  # Half-width along the gripper's closing axis.
    length = rng.uniform(0.016, 0.019) if kind == "block" else width
    height = width if kind == "cube" else rng.uniform(0.013, 0.015)
    return {
        "xy": _xy(angle, rng.uniform(0.191, 0.221)),
        "yaw": angle + rng.uniform(-0.06, 0.06),
        "shape": "cylinder" if kind == "puck" else "box",
        "half": [width, length, height],
        "rgb": list(rgb),
        "mass": rng.uniform(0.020, 0.027),
        "friction": rng.uniform(1.4, 1.8),
    }


def layout(split: str, index: int, *, demo=None) -> dict:
    """Return one scene independent of the order in which scenes are requested."""
    if split not in _STREAMS or index < 0:
        raise ValueError("Expected train, validation, test, pilot or demo and a nonnegative index")
    seed = 620_000_000 + 5 * index + _STREAMS[split]
    rng = Random(seed)
    if demo is not None and split != "demo":
        raise ValueError("Only desktop layouts accept scene preferences")
    options = demo or {}
    count = options.get("count") or rng.choice((2, 3))
    pairs = list(rng.choice(_PALETTES[count][split == "test"]))
    if options:
        hues = options.get("hues", [p[0] for p in pairs])
        pairs = [(hue, options.get("kind", kind)) for hue, (_, kind) in zip(hues, pairs, strict=True)]
    rng.shuffle(pairs)

    # Two bins on the same side need space for both rims (92 mm at maximum).
    # A 0.60 radian gap gives at least 102 mm between centers along x.
    side = rng.choice((-1, 1))
    angles = [side * a for a in _angles(rng, count - 1, 0.90, 1.63, 0.60)]
    angles.append(-side * rng.uniform(0.90, 1.63))
    # Keep the gripper's approach clear. At these radii the minimum center
    # distances are 97 mm from a bin and 68 mm from another object.
    low = max(-0.58, max(a for a in angles if a < 0) + 0.52)
    high = min(0.58, min(a for a in angles if a > 0) - 0.52)
    starts = _angles(rng, count, low, high, 0.36)
    rng.shuffle(starts)
    items = [_item(rng, a, *pair) for a, pair in zip(starts, pairs, strict=True)]

    # Color is the only intended link between the two lists.
    colors = [item["rgb"].copy() for item in items]
    rng.shuffle(colors)
    boxes = [
        {
            "xy": _xy(a, rng.uniform(0.190, 0.220)),
            "rgb": rgb,
            "inner": rng.uniform(0.037, 0.043),
            "wall": rng.uniform(0.012, 0.018),
        }
        for a, rgb in zip(angles, colors, strict=True)
    ]
    return {
        "id": f"sort-{split}-{index:05d}",
        "seed": seed,
        "table": rng.choice(("plain", "checker")),
        "items": items,
        "boxes": boxes,
        "light": rng.uniform(0.8, 1.2),
    }


def write_layouts(output: Path):
    """Freeze each split in index order and record the checksums."""
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for split, count in COUNTS.items():
        path = output / f"{split}.jsonl"
        with path.open("w") as stream:
            for i in range(count):
                print(json.dumps(layout(split, i), separators=(",", ":")), file=stream)
        files[split] = {
            "file": path.name,
            "scenes": count,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    manifest = {
        "splits": files,
        "test_only": "Every test scene includes a red puck, cyan rectangular block or blue cube. "
        "Training and validation exclude all three combinations.",
        "units": "Meters, radians, kilograms. RGB channels range from zero to one. "
        "Box inner is half the opening width. Wall is the height, with 3 mm thickness.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path(".runs/sorting10k"))
    write_layouts(parser.parse_args().output)
