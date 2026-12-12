"""SO-101 serving, tool placement and grasping tasks for the synthetic study."""

from math import degrees


# Split, object, color, destination, destination color, surface, start and goal
# shoulder angles in radians. Positive angles are to the arm's right.
_FOOD = (
    ("train", "bread", "brown", "plate", "white", "plain", -0.14, -0.87),
    ("train", "bread", "brown", "plate", "blue", "checker", 0.04, -0.54),
    ("train", "bread", "brown", "plate", "white", "checker", -0.09, 0.64),
    ("train", "bread", "brown", "plate", "blue", "plain", 0.12, 0.83),
    ("train", "banana", "yellow", "plate", "blue", "plain", -0.11, -0.74),
    ("train", "banana", "yellow", "plate", "white", "checker", 0.07, -0.61),
    ("train", "banana", "yellow", "plate", "blue", "checker", -0.03, 0.56),
    ("train", "banana", "yellow", "plate", "white", "plain", 0.14, 0.88),
    ("val", "bread", "brown", "plate", "white", "checker", -0.06, -0.70),
    ("test", "banana", "yellow", "plate", "blue", "plain", 0.09, 0.72),
)

_TOOLS = (
    ("train", "screwdriver", "blue", "box", "brown", "checker", -0.13, -0.86),
    ("train", "screwdriver", "red", "box", "brown", "plain", 0.05, -0.56),
    ("train", "screwdriver", "blue", "box", "brown", "plain", -0.08, 0.61),
    ("train", "screwdriver", "red", "box", "brown", "checker", 0.11, 0.81),
    ("train", "screwdriver", "blue", "mat", "black", "plain", -0.10, -0.76),
    ("train", "screwdriver", "red", "mat", "black", "checker", 0.08, -0.64),
    ("train", "screwdriver", "blue", "mat", "black", "checker", -0.04, 0.53),
    ("train", "screwdriver", "red", "mat", "black", "plain", 0.14, 0.89),
    ("val", "screwdriver", "blue", "box", "brown", "checker", 0.07, 0.70),
    ("test", "screwdriver", "red", "mat", "black", "plain", -0.06, -0.71),
)

_GRASP = (
    ("train", "toy", "red", "hold", "white", "plain", -0.14, 0.0),
    ("train", "toy", "blue", "hold", "white", "checker", -0.04, 0.0),
    ("train", "toy", "green", "hold", "white", "plain", 0.05, 0.0),
    ("train", "toy", "orange", "hold", "white", "checker", 0.13, 0.0),
    ("train", "stick", "orange", "hold", "white", "checker", -0.12, 0.0),
    ("train", "stick", "green", "hold", "white", "plain", -0.05, 0.0),
    ("train", "stick", "blue", "hold", "white", "checker", 0.03, 0.0),
    ("train", "stick", "red", "hold", "white", "plain", 0.14, 0.0),
    ("val", "toy", "orange", "hold", "white", "plain", -0.08, 0.0),
    ("test", "stick", "green", "hold", "white", "checker", 0.09, 0.0),
)


def objects():
    """Yield one setting per specialist, with the short command kept separate."""
    for group, settings in (
        ("food-and-drink", _FOOD),
        ("tool-use", _TOOLS),
        ("grasp", _GRASP),
    ):
        for split, item, color, goal, tint, table, start, pan in settings:
            side = "right" if (pan or start) > 0 else "left"
            start_side = "right" if start > 0 else "left"
            surface = "checkerboard" if table == "checker" else "plain"
            name = f"{color} {item}"
            if goal == "hold":
                label = goal
                command = f"Lift the {name} and hold it above its starting spot."
                action = f"lifts the {name} and holds it above its starting spot"
            else:
                label = f"{tint}-{goal}"
                prep = "into" if goal == "box" else "onto"
                target = "square mat" if goal == "mat" else goal
                destination = f"{prep} the {tint} {target} on the arm's {side}"
                command = f"Pick up the {name} and move it {destination}."
                action = (
                    f"picks up the {name} and releases it {destination}, "
                    f"about {round(degrees(abs(pan)))} degrees from center"
                )
            yield {
                "id": f"synth-{color}-{item}-{label}-{side}-{table}",
                "group": group,
                "split": split,
                "command": command,
                "capability_description": (
                    f"A simulated SO-101 arm with a wrist camera {action}. "
                    f"On a {surface} table, the {item} starts about "
                    f"{round(degrees(abs(start)))} degrees {start_side} of center "
                    "from the arm's perspective."
                ),
                "color": color,
                "object": item,
                "destination": goal,
                "destination_color": tint,
                "table": table,
                "pan": pan,
                "start_pan": start,
            }
