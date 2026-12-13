"""New descriptions of the two-cube sorting tasks, derived from text alone."""

import re


_LAYOUT = re.compile(
    r"A model that can sort (?P<a>[a-z]+) and (?P<b>[a-z]+) cubes onto matching pads, "
    r"starting with the (?P=a) cube on the (?P<source>left|right)\. "
    r"The cubes are (?P<spacing>spaced apart|close together) on the (?P<cubes>near|far) arc\. "
    r"The pads sit (?P<span>wide apart|closer to the middle) on the (?P<pads>near|far) arc, "
    r"with (?P=a) on the (?P<first>left|right) and (?P=b) on the (?P<second>left|right)\."
)


def variants(task: dict) -> list[str]:
    """Return ten training wordings, one for tuning and one for the final check."""
    match = _LAYOUT.fullmatch(task["capability_description"])
    if not match or match["first"] == match["second"]:
        raise ValueError("Expected an ordered two-cube description with opposite pad locations")
    a, b = match["a"], match["b"]
    source = match["source"]
    other = "right" if source == "left" else "left"
    first, second = match["first"], match["second"]
    cubes, pads = match["cubes"], match["pads"]
    spaced = match["spacing"] == "spaced apart"
    wide = match["span"] == "wide apart"
    gap = "well apart" if spaced else "close together"
    separation = "a wide gap" if spaced else "a small gap"
    spread = "far apart" if wide else "closer to the center"
    layout = "widely separated" if wide else "toward the middle"
    return [
        f"A model that can move the {a} cube from the {source} to the {a} pad on the {first}, "
        f"then the {b} cube from the {other} to the {b} pad on the {second}. The cubes start "
        f"{gap} on the {cubes} arc of a plain table and the pads are {spread} on the {pads} arc.",

        f"Two cubes sit {gap} along the {cubes} arc of a plain tabletop, {a} on the {source} "
        f"and {b} on the {other}. I need a model that picks up {a} first and {b} second, "
        f"placing each on its own color. The pads are {spread} along the {pads} arc, "
        f"with {a} on the {first} and {b} on the {second}.",

        f"I'd like the arm to sort two blocks by color on a plain table. The {a} pad on the "
        f"{first} and the {b} pad on the {second} sit {spread} on the {pads} arc. "
        f"There's {separation} between the cubes on the {cubes} arc. The arm should match "
        f"the {a} cube on the {source} first, followed by the {b} cube on the {other}.",

        f"A robot that can sort cubes in two trips across a plain table. It carries the "
        f"{source} {a} cube to the {first} {a} pad first. On its second trip it takes "
        f"the {other} {b} cube to the {second} {b} pad. The cubes begin {gap} on the "
        f"{cubes} arc, and both pads lie {spread} on the {pads} arc.",

        f"The {cubes} arc has two cubes with {separation} between them. Their pads are "
        f"set {spread} on the {pads} arc. I want a model that can work on this plain table, "
        f"first placing the {a} cube from the {source} on the {a} pad to the {first} "
        f"and then placing the {b} cube from the {other} on the {b} pad to the {second}.",

        f"A model for matching blocks to colored pads on a plain tabletop. It picks up "
        f"the {a} cube from the {source} first, then the {b} cube from the {other}. "
        f"These cubes are {gap} on the {cubes} arc. The matching pads sit {spread} "
        f"on the {pads} arc, {b} on the {second} and {a} on the {first}.",

        f"With the cubes {gap} on the {cubes} arc and the pads {spread} on the {pads} arc, "
        f"the robot can sort one cube at a time on a plain table. First it picks up the "
        f"{a} cube on the {source} and sets it on the {a} pad on the {first}. Next it "
        f"does the same for the {b} cube on the {other} and the {b} pad on the {second}.",

        f"I need a model that can start with {a} and then handle {b} when sorting cubes "
        f"on a plain table. On the {cubes} arc the cubes sit {gap}, with the {b} cube "
        f"on the {other} and the {a} cube on the {source}. Each goes onto its matching "
        f"pad. The pads are {layout} on the {pads} arc, {a} on the {first} and {b} on the {second}.",

        f"A model that can sort by color so the {a} pad on the {first} gets its cube before "
        f"the {b} pad on the {second}. Both pads are {layout} on the {pads} arc of a plain tabletop. "
        f"The arm picks up the cubes in that order, {a} from the {source} and "
        f"{b} from the {other}. They start {gap} on the {cubes} arc.",

        f"On a plain table, the arm can lift the {a} cube on the {source}, set it down "
        f"on the {a} pad on the {first}, and return for the {b} cube on the {other}. "
        f"That second cube belongs on the {b} pad on the {second}. The cubes start on "
        f"the {cubes} arc with {separation} between them. The pads sit {spread} on the {pads} arc.",

        # Tuning uses a question about a particular table arrangement.
        f"Can I get a model that sorts cubes by color on a plain table with {separation} "
        f"between the cubes on the {cubes} arc? The pads sit {spread} on the {pads} arc. "
        f"The first move takes the {a} cube from the {source} to the {a} pad on the {first}. "
        f"The second takes the {b} cube from the {other} to the {b} pad on the {second}.",

        # The held-out description specifies the second move through a prerequisite.
        f"The {b} cube on the {other} should go onto the {b} pad on the {second} only after "
        f"the robot has placed the {a} cube from the {source} on the {a} pad on the {first}. "
        f"I'm looking for a model that can follow that order on a plain table where the cubes "
        f"start {gap} along the {cubes} arc and the pads are {layout} along the {pads} arc.",
    ]
