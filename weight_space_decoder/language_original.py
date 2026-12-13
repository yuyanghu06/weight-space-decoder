"""New descriptions for the original pickup, hold and placement skills."""

from .movement_phrasing import _DESCRIPTION


def variants(task: dict) -> list[str]:
    """Return ten training prompts, one for tuning and one held-out paraphrase.

    Read only the published capability. The original command, scene coordinates
    and file names can reveal details that someone using the app would never see.
    """
    match = _DESCRIPTION.fullmatch(task["capability_description"])
    if not match:
        raise ValueError("Expected an original pickup capability description")
    items = match["items"]
    article = "an" if items.startswith("orange ") else "a"
    item = f"{article} {items.removesuffix('s')}"
    table = f"{match['table']} table"
    side = match["side"]
    if not side:
        return [
            f"I want a model that lifts {items} from a {table} and holds them over the spot they came from.",
            f"On a {table}, the arm should be able to pick up {item} and keep it suspended directly above its original position.",
            f"Can I get a robot that grasps {items} on a {table} and holds each one in the air where it started?",
            f"The goal is to lift {item} off a {table} and keep a steady grip on it above the same spot.",
            f"When {items} are lying on a {table}, I need an arm that can raise them and hold them over their starting positions.",
            f"I'd like to keep {item} suspended over its original spot after the robot picks it up from a {table}.",
            f"My work surface is a {table}. I need a model that can lift {items} and keep each one raised directly over its starting spot.",
            f"A robot for picking up {items} from a {table} should keep holding them above the points where it found them.",
            f"Could the arm lift {item} from a {table} without moving it sideways, then hold it there?",
            f"The skill I need is a steady hold. The arm picks up {item} from a {table} and keeps it above its original spot.",
            # Tuning
            f"Once the arm lifts {item} off a {table}, it should keep its grip and stay over the pickup point.",
            # Held out
            f"Imagine {item} resting on a {table}. What I'd like to see is the arm lifting it straight up and keeping it there, still in its grasp.",
        ]

    destination = match["container"] or match["surface"]
    prep = "in" if match["container"] else "on"
    return [
        f"I want a model that lifts {items} off a {table} and sets them {prep} the {destination} on the {side}.",
        f"On a {table}, the robot should be able to pick up {item} and place it {prep} the {destination} to its {side}.",
        f"Can I get an arm that carries {items} from a {table} {prep}to the {destination} on the {side}?",
        f"The {destination} sits on the {side}. I need a model that can pick up {items} from a {table} and put them {prep} it.",
        f"When {items} are lying on a {table}, the arm should be able to grasp them and set them down {prep} the {destination} on its {side}.",
        f"I'd like {item} to end up {prep} the {destination} on the {side} after the robot lifts it from a {table}.",
        f"My work surface is a {table} with a {destination} on the {side}. I need the arm to pick up {items} and place them {prep} it.",
        f"A robot for handling {items} should lift them from a {table}, carry them to its {side} and set them {prep} the {destination}.",
        f"Could the arm pick up {item} from a {table} and move it {prep}to the {destination} on the {side}?",
        f"The skill I need is picking up {items} from a {table}. Each one should land {prep} the {destination} on the robot's {side}.",
        # Tuning
        f"Once the robot has lifted {item} from a {table}, it should be able to place it {prep} the {destination} to its {side}.",
        # Held out
        f"Imagine {item} resting on a {table}. To the arm's {side} sits a {destination}. I'd like the arm to lift the {items.split()[-1].removesuffix('s')} and gently set it {prep} the {destination.split()[-1]}.",
    ]
