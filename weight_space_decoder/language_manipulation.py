"""Natural descriptions of stacking and plunger tasks, using only visible details."""

import re


_STACK = re.compile(
    r"A model that can stack a ([a-z]+ (?:cube|rectangular block)) "
    r"from the ((?:front|back) (?:left|right)) of the table on top of "
    r"a ((?:short|tall) [a-z]+ base block) on the ((?:far )?(?:left|right))\."
)
_TOOL = re.compile(
    r"A model that can pick up the ((?:short|long) [a-z]+ plunger) "
    r"from the ((?:near|far) (?:left|right)) stand and hold down the "
    r"(recessed [a-z]+ button) on the ((?:low|raised) panel) "
    r"at the ((?:near|far) (?:left|right)) with its tip\."
)


def _stack(table, piece, origin, base, side):
    return [
        f"A robot that lifts the {piece} from the {origin} of a {table} "
        f"and sets it on top of the {base} on the {side}.",

        f"On a {table}, I need the arm to build a stack on the {side} "
        f"by placing the {piece} from the {origin} on the {base}.",

        f"I want a model that uses the {base} on the {side} as the bottom of a stack "
        f"and the {piece} from the {origin} of the {table} as the top.",

        f"The arm should pick up the {piece} at the {origin} of the {table}, "
        f"carry it to the {base} on the {side} and leave it balanced on top.",

        f"A model for stacking two pieces on a {table}, "
        f"with the {piece} from the {origin} resting on the {base} on the {side}.",

        f"From the {origin} of a {table}, the robot can lift the {piece} "
        f"and stack it neatly on the {base} over on the {side}.",

        f"I need the {piece} at the {origin} of the {table} moved onto the top face "
        f"of the {base} on the {side} and released there.",

        f"A model that can make a stable tower on a {table} by topping the {base} "
        f"on the {side} with the {piece} from the {origin}.",

        f"The goal is for the robot to take the {piece} from the {origin} of the {table} "
        f"and center it on top of the {base} on the {side}.",

        f"Using the {base} on the {side} of a {table} as a platform, "
        f"the arm should stack the {piece} from the {origin} on it.",

        # Tuning question, followed by a separate scene and request for the held-out wording.
        f"Can you make a model that stacks the {piece} from the {origin} of a {table} "
        f"on the {base} located on the {side}?",

        f"The {base} sits on the {side} of a {table}. "
        f"I'd like a robot that can complete the stack there by picking up the {piece} "
        f"from the {origin} and putting it on top.",
    ]


def _tool(table, plunger, origin, button, panel, side):
    return [
        f"A robot that lifts the {plunger} from the {origin} stand on a {table} and uses "
        f"its tip to press and hold the {button} in the {panel} on the {side}.",

        f"On a {table}, I need the {button} on the {panel} at the {side} kept down "
        f"with the tip of the {plunger} picked up from the {origin} stand.",

        f"I want a model that takes the {plunger} off the stand on the {origin} of the {table}, "
        f"then uses its tip to keep the {button} depressed in the {panel} on the {side}.",

        f"The arm should collect the {plunger} from the {origin} stand, bring it to the "
        f"{panel} on the {side} of the {table} and hold the {button} down with its tip.",

        f"A model for keeping the {button} depressed in the {panel} on the {side} of a {table} "
        f"by lifting the {plunger} off the {origin} stand and applying pressure with the tip.",

        f"From the stand on the {origin} of a {table}, the robot can retrieve the {plunger} "
        f"and use its tip to push down the {button} on the {panel} at the {side} and hold it there.",

        f"I need an arm that can reach the {panel} on the {side} of the {table} with the "
        f"{plunger} it lifts from the {origin} stand and keep the {button} pressed with the tip.",

        f"A model that can grasp the {plunger} at the {origin} stand on a {table}, lift it free "
        f"and hold down the {button} on the {panel} at the {side} using the plunger tip.",

        f"The goal is to keep the {button} on the {panel} at the {side} of the {table} pressed "
        f"using the tip of the {plunger} the arm picks up from the {origin} stand.",

        f"After lifting the {plunger} from the {origin} stand on a {table}, the arm should "
        f"lower its tip onto the {button} in the {panel} on the {side} and maintain pressure.",

        f"Can you make a model that picks up the {plunger} from the {origin} stand and uses its "
        f"tip to press and hold the {button} on the {panel} at the {side} of a {table}?",

        f"The {panel} on the {side} of a {table} has a {button}. "
        f"I'd like a robot that can lift the {plunger} from the {origin} stand "
        f"and keep that button pushed down with the tip.",
    ]


def variants(task: dict) -> list[str]:
    """Return ten training phrasings, one for tuning and one for an unseen structure."""
    table = {"plain": "plain table", "checker": "checkered table"}[task["table"]]
    if task["behavior"] == "stack":
        pattern, describe = _STACK, _stack
    elif task["behavior"] == "tool":
        pattern, describe = _TOOL, _tool
    else:
        raise ValueError("Expected a stack or tool task")
    match = pattern.fullmatch(task["capability_description"])
    if match is None:
        raise ValueError("Expected the original stacking or plunger description")
    return describe(table, *match.groups())
