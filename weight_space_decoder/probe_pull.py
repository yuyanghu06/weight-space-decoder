"""Compare familiar tabletop pulls with new distances from identical starts."""

from random import Random

from .skill_pull import tasks


# Each new distance lies between trained values. Moving the target by more
# than the 12 mm scoring tolerance prevents a perfect replay of the paired
# familiar pull from passing just because the goals are close together.
_NEW_MM = {40: 60, 50: 80, 70: 55, 90: 65}


def pairs() -> list[tuple[dict, dict]]:
    """Sample the catalog without replacement or access to benchmark outcomes."""
    result = []
    for seen in Random(583_000_000).sample(tasks(), 30):
        start_mm = round(1000 * seen["start_radius"])
        old_mm = start_mm - round(1000 * seen["goal_radius"])
        new_mm = _NEW_MM[old_mm]
        unseen = dict(seen, id=f"{seen['id'].rsplit('-', 1)[0]}-{new_mm}mm",
                      goal_radius=(start_mm - new_mm) / 1000)
        for key in ("command", "capability_description"):
            unseen[key] = seen[key].replace(f" {old_mm / 10:g} cm ", f" {new_mm / 10:g} cm ")
        result.append((seen, unseen))
    return result
