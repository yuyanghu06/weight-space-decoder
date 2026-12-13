"""Pair familiar rotary selectors with new angles between their training marks."""

from random import Random

from .skill_rotate import tasks


def pairs() -> list[tuple[dict, dict]]:
    """Sample 30 catalog tasks and move only the gold mark in each paired scene."""
    catalog = {(t["color"], t["degrees"]): t for t in tasks()}
    colors = sorted({color for color, _ in catalog})
    rng = Random(584)
    rng.shuffle(colors)

    # In each direction, sample three or four of each catalog angle and five
    # of each midpoint. Cycle through all eight dials before repeating a color.
    familiar = (30,) * 4 + (60,) * 3 + (90,) * 4 + (120,) * 4
    midpoints = (45,) * 5 + (75,) * 5 + (105,) * 5
    result = []
    for sign in (-1, 1):
        for old, new in zip(familiar, midpoints, strict=True):
            color = colors[len(result) % len(colors)]
            seen = catalog[color, sign * old]
            unseen = dict(seen, degrees=sign * new)
            unseen["id"] = seen["id"].replace(f"-{old}-", f"-{new}-")
            for key in ("capability_description", "command"):
                unseen[key] = seen[key].replace(f"{old} degrees", f"{new} degrees")
            result.append((seen, unseen))
    rng.shuffle(result)
    return result
