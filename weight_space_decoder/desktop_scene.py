"""Turn supported desktop prompts into scenes for the SO-101 simulator."""

import re
from math import radians

from .synthetic_scene import COLORS, OBJECTS


# Names map to existing simulator shapes. Container names are kept for the
# viewer, while SyntheticScene handles their shared square or circular geometry.
MOVABLES = {
    **{plural: singular for plural, singular in (
        ("cubes", "cube"), ("blocks", "block"), ("balls", "ball"),
        ("oranges", "orange"), ("fruits", "fruit"), ("apples", "apple"),
        ("bottles", "bottle"), ("cans", "can"), ("cups", "cup"),
        ("bananas", "banana"), ("toys", "toy"), ("sticks", "stick"),
        ("screwdrivers", "screwdriver"),
    )},
    **{name: name for name in OBJECTS},
}
CONTAINERS = {"bowl", "box", "tray", "cup", "bin", "basket"}
SURFACES = {"plate", "target", "mat", "pad", "marker", "coaster", "spot", "mark"}
DESTINATIONS = CONTAINERS | SURFACES

_COLOR = "|".join(COLORS) + "|grey"
_OBJECT = "|".join(sorted(MOVABLES, key=len, reverse=True))
_DESTINATION = "|".join(sorted(DESTINATIONS))
_ARTICLE = r"(?:(?:the|a|an|some) )?"
_PREFIX = re.compile(
    r"^(?:(?:generate|give|show|make|build|create)(?: me)? )?"
    r"(?:(?:a|the) (?:model|policy|robot|arm) (?:that )?can "
    r"|(?:a|the) (?:model|policy|robot|arm) (?:that |to )"
    r"|that can |a simulated so-101 arm with a wrist camera )"
)
_ACTION = re.compile(
    r"^(?P<verb>pick(?:s)? up|place(?:s)?|put(?:s)?|drop(?:s)?|move(?:s)?"
    r"|carry|hold(?:s)?|lift(?:s)?|grab(?:s)?|grasp(?:s)?|pick(?:s)?) "
    + _ARTICLE
    + r"(?:(?:pieces?|slices?) of )?"
    + rf"(?:(?P<color>{_COLOR}) )?(?P<object>{_OBJECT})\b"
)
_GOAL = re.compile(
    r"(?:(?:and )?(?:(?:put|place|move|release|drop|set)(?:s)? (?:it|them) ))?"
    r"(?P<relation>in|into|on|onto|to|beside|next to|near) "
    + _ARTICLE
    + r"(?:(?P<side>left|right) )?"
    + r"(?:(?:flat|square) )?"
    + rf"(?:(?P<color>{_COLOR}) )?"
    + r"(?:(?:flat|square) )?"
    + rf"(?P<destination>{_DESTINATION})\b"
)
_TABLE = re.compile(r"\b(?:on|from) (?:(?:a|the) )?(?:(plain|checkered|checkerboard) )?table\b")
_START = re.compile(r"\bstart(?:s|ing)? (?:about )?(?:(\d+) degrees? )?(?:just )?(left|right) of center\b")
_SIDE = re.compile(r"^(?:on|to|at) the (?:arm's )?(left|right)(?: side)?\b")
_ANGLE = re.compile(r"(?:, )?about (\d+) degrees? from center")
_HOLD = re.compile(
    r"(?:(?:and )?(?:hold(?:s)?|keep(?:s)?) (?:it|them)(?: raised)?)?"
    r"(?: ?(?:above (?:its|their) starting (?:spot|position)|above the table|in the air))?"
)
_VERB_ONLY = {"pick", "picks", "pick up", "picks up", "lift", "lifts", "hold", "holds",
              "grab", "grabs", "grasp", "grasps"}


def _side_pan(side, magnitude):
    return -magnitude if side == "left" else magnitude


def _strip_setting(text):
    """Remove table and source-position phrases before matching the movement."""
    table = _TABLE.search(text)
    surface = "plain" if table and table.group(1) == "plain" else "checker"
    start = _START.search(text)
    pan = 0.0
    if start:
        degrees_text, side = start.groups()
        magnitude = min(radians(int(degrees_text)), .14) if degrees_text else .08
        pan = _side_pan(side, magnitude)
    # The older capability descriptions put the whole start sentence after
    # the action. The newer descriptions attach a table to the picked object.
    text = re.split(r"\.\s+on (?:a|the) ", text, maxsplit=1)[0]
    text = _TABLE.sub("", text)
    text = _START.sub("", text)
    return text.strip(" ,."), surface, pan


def scene_for(prompt):
    """Return a task for a supported motion, or None for unrelated requests."""
    text = " ".join(prompt.lower().replace("’", "'").split()).rstrip(".!?")
    text = _PREFIX.sub("", text, count=1)
    action = _ACTION.match(text)
    if not action:
        return None
    item = MOVABLES[action["object"]]
    color = (action["color"] or "red").replace("grey", "gray")
    text, table, start = _strip_setting(text[action.end():].strip())
    goal = _GOAL.match(text)
    scenery = {"object": item, "color": color, "table": table, "start_pan": start}
    if goal is None:
        if action["verb"] not in _VERB_ONLY or not _HOLD.fullmatch(text):
            return None
        return dict(
            scenery,
            destination="hold",
            destination_color="white",
            pan=0.0,
            scored=True,
            command=f"Lift the {color} {item} and hold it above its starting spot.",
        )

    target = goal["destination"]
    relation = goal["relation"]
    rest = text[goal.end():].strip()
    trailing_side = _SIDE.match(rest)
    direction = goal["side"] or (trailing_side[1] if trailing_side else "right")
    if trailing_side:
        rest = rest[trailing_side.end():].strip()
    angle = _ANGLE.fullmatch(rest)
    if rest and not angle:
        return None
    magnitude = min(.89, max(.53, radians(int(angle[1])))) if angle else .72
    pan = _side_pan(direction, magnitude)
    default_tint = "brown" if target in {"box", "basket"} else "white"
    tint = (goal["color"] or default_tint).replace("grey", "gray")
    # Beside/near and placement on an open container can be viewed. The existing
    # success check only measures being inside a container or on a flat target.
    scored = relation in (
        {"in", "into", "to"} if target in CONTAINERS else {"on", "onto", "to"}
    )
    if scored:
        relation = "into" if target in CONTAINERS else "onto"
    label = f"{tint} {'square mat' if target == 'mat' else target}"
    return dict(
        scenery,
        destination=target,
        destination_color=tint,
        pan=pan,
        scored=scored,
        command=f"Pick up the {color} {item} and move it {relation} the {label} on the arm's {direction}.",
    )
