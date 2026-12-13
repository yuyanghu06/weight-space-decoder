"""Rephrase visible motion requirements without reading control or scene parameters."""

import re


def _push(piece, start, surface, way, target):
    side = "left" if "left" in way else "right"
    direction = {
        f"forward and slightly {side}": f"forward with a slight shift to the {side}",
        f"diagonally forward to the {side}": f"on a forward diagonal to the {side}",
        f"straight to the {side}": f"directly to the {side}",
        f"to the {side} and slightly toward the arm": f"to the {side} and a little toward the arm",
    }[way]
    return [
        f"I need a model that can push the {piece} {way} into the {target} without lifting it. "
        f"It starts {start} on a {surface}.",
        f"On a {surface}, a {piece} sits {start}. Can the robot slide it {direction} into the "
        f"{target} while keeping it on the table?",
        f"A robot that can slide the {piece} {way} from {start} into the {target}, keeping the "
        f"piece in contact with the {surface} throughout.",
        f"Build a model for pushing a {piece} across a {surface} without picking it up. "
        f"The push goes {way} from {start} into the {target}.",
        f"The {piece} starts {start} on the {surface}. I want an arm that can move it "
        f"{direction} into the {target} without lifting it.",
        f"Can you make a robot that keeps a {piece} on the {surface} as it slides the piece "
        f"{way} from {start} into the {target}?",
        f"Starting with a {piece} {start} on a {surface}, the arm should push it {direction} "
        f"into the {target} without raising it off the table.",
        f"I want the {piece} to stay on the {surface} the whole time. The robot needs to "
        f"slide it from {start} {way} into the {target}.",
        f"A model for sliding a {piece} into the {target} without lifting it off a {surface}. "
        f"From {start}, the piece moves {direction}.",
        f"The arm must be able to push a {piece} {way} into the {target}. The piece starts {start} "
        f"on a {surface} and must never leave the surface.",
        # Tuning
        f"Could a robot get the {piece} into the {target} using only a sliding push? "
        f"The piece rests {start} on the {surface} and needs to move {direction} without leaving the table.",
        # Held out
        f"The {target} is where the {piece} should end up. On the {surface}, reaching it "
        f"from {start} requires a push {way}. The arm must keep the piece on the table.",
    ]


def _pull(piece, lane, distance):
    place = f"on the robot's {lane}"
    return [
        f"A robot that can drag the {piece} on its {lane} {distance} along the tabletop toward its "
        f"base and let go on the orange mark.",
        f"The {piece} sits {place}. I need the arm to pull it {distance} toward the robot's "
        f"base across the table, then release it on the orange mark.",
        f"Can you make a model that draws the {piece} {distance} along the table toward the "
        f"robot's base? It starts {place} and should be released on the orange mark.",
        f"Starting {place}, the {piece} needs to slide {distance} toward the robot's base. "
        f"The arm should pull it along the tabletop and let go on the orange mark.",
        f"Build a robot that can pull the {piece} on its {lane} across the table toward its "
        f"base for {distance} before letting go on the orange mark.",
        f"I want the arm to drag the {piece} {place} toward the robot's base. After {distance} "
        f"along the tabletop, it should release the piece on the orange mark.",
        f"A model for pulling the {piece} {place} along the table. The arm should move it "
        f"{distance} toward the robot's base and let go on the orange mark.",
        f"The robot should be able to take hold of the {piece} on its {lane}, draw it "
        f"{distance} across the tabletop toward its base and release it on the orange mark.",
        f"Can the arm pull the {piece} toward the robot's base without lifting it off the "
        f"table? The piece starts {place} and needs to be released on the orange mark "
        f"after moving {distance}.",
        f"I need a model that can drag a {piece} from the robot's {lane} along the tabletop "
        f"for {distance} toward the robot's base, then let go on the orange mark.",
        # Tuning
        f"How about a robot that pulls a {piece} on its {lane} toward its base? The pull "
        f"should cover {distance} along the table and end with a release on the orange mark.",
        # Held out
        f"The orange mark lies {distance} closer to the robot's base than the {piece} {place}. "
        f"The arm needs to pull the piece that distance along the tabletop toward the base "
        f"and let go on the mark.",
    ]


def _rotate(color, location, amount, direction):
    dial = f"the {color} dial"
    turn = f"{amount} degrees {direction}"
    return [
        f"I need a robot that can grasp {dial} on the {location} and rotate it {turn}, "
        f"leaving the white pointer lined up with the gold mark.",
        f"On the {location} is {dial}. The arm should grip it and turn it {direction} by "
        f"{amount} degrees so its white pointer ends up at the gold mark.",
        f"Can you make a model that grips {dial} on the {location} and turns it {turn} "
        f"until the white pointer lines up with the gold mark?",
        f"The arm needs to take hold of {dial} on the {location}. A {amount}-degree "
        f"{direction} turn should leave its white pointer at the gold mark.",
        f"A model for turning {dial} on the {location} while gripping it. The turn is "
        f"{turn} and should leave the white pointer aligned with the gold mark.",
        f"I want the robot to hold {dial} on the {location} and twist it {direction} "
        f"through {amount} degrees to align the white pointer with the gold mark.",
        f"Build a robot that can line up the white pointer on {dial} with the gold mark "
        f"by gripping the dial on the {location} and turning it {turn}.",
        f"A robot should be able to grip {dial} on the {location} for a {amount}-degree "
        f"{direction} rotation. Its white pointer should finish on the gold mark.",
        f"Can the arm take hold of {dial} on the {location} and rotate it {turn}? "
        f"The white pointer needs to stay aligned with the gold mark afterward.",
        f"The {color} dial is on the {location}. I need a model that can grasp it, turn it "
        f"{turn} and leave the white pointer lined up with the gold mark.",
        # Tuning
        f"Could you have the arm align the white pointer with the gold mark? It needs to "
        f"grip {dial} on the {location} and turn it {direction} by {amount} degrees.",
        # Held out
        f"The gold mark is {turn} from the white pointer on {dial} on the {location}. "
        f"The robot must grasp the dial and turn it that far in that direction so the pointer "
        f"rests on the mark.",
    ]


_PATTERNS = {
    "push": (_push, r"slide a (.+) from (just (?:left|right) of center) on a "
             r"((?:plain|checkered) table) (.+) into the (\w+ square) without lifting it"),
    "pull": (_pull, r"pull the (.+) on the robot's ((?:inner|far) (?:left|right)) (\d+ cm) "
             r"toward its base along the tabletop and release it on the orange mark"),
    "rotate": (_rotate, r"grip the (\w+) dial on the (.+), turn it (\d+) degrees "
               r"(clockwise|counterclockwise) and leave its white pointer aligned with the gold mark"),
}


def variants(task: dict) -> list[str]:
    """Return ten training phrases, one tuning phrase, then one held-out phrasing."""
    function, pattern = _PATTERNS[task["behavior"]]
    match = re.fullmatch("A model that can " + pattern + r"\.", task["capability_description"])
    if not match:
        raise ValueError("Expected a motion capability description")
    return function(*match.groups())
