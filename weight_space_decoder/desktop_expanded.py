"""Describe the expanded desktop training layouts for text retrieval."""

_SURFACES = {
    "checker": "a checkerboard tabletop with dark and light squares",
    "plain": "a plain, light gray tabletop",
}

_OBJECTS = {
    "banana": ("{color} banana with a slight bend", "banana"),
    "block": ("{color} rectangular block shaped like a small brick", "block"),
    "bread": ("rounded piece of {color} bread", "bread"),
    "cube": ("{color} cube shaped like a small square block", "cube"),
    "screwdriver": ("{color}-handled screwdriver with a gray shaft", "screwdriver"),
    "stick": ("{color} stick shaped like a short bar", "stick"),
    "toy": ("small {color} toy with a rounded end", "toy"),
}

_DESTINATIONS = {
    "bowl": ("round {color} bowl", "inside the bowl"),
    "box": ("open {color} box with square sides", "inside the box"),
    "mat": ("flat {color} square mat", "on the mat"),
    "plate": ("flat, round {color} plate", "on the plate"),
    "target": ("flat {color} target square", "on the marked square"),
}


def _side(pan):
    return "left" if pan < 0 else "right"


def _introduce(phrase, color):
    name = phrase.format(color=color)
    article = "An" if name[0] in "aeiou" else "A"
    return f"{article} {name}"


def describe_expanded(row: dict) -> str:
    """Describe the setup and movement from the arm's point of view."""
    task = row.get("task", row)
    surface = _SURFACES[task["table"]]
    item, name = _OBJECTS[task["object"]]
    item = _introduce(item, task["color"])
    start_side = _side(task["start_pan"])
    setting = f"A simulated robot arm with a wrist camera works over {surface}."
    start = f"{item} starts just {start_side} of center from the arm's point of view."
    if task["destination"] == "hold":
        action = f"The arm grabs the {name}, lifts it from the table and holds it above its starting spot."
        return f"{setting} {start} {action}"

    target, place = _DESTINATIONS[task["destination"]]
    target = _introduce(target, task["destination_color"])
    goal_side = _side(task["pan"])
    goal = f"{target} sits well out to the arm's {goal_side}."
    action = f"The arm grips the {name}, lifts it and sets it down {place}."
    return f"{setting} {start} {goal} {action}"
