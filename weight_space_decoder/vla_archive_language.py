"""Capability requests for the archived VLAs, separate from live instructions.

Use only the written capability, including any requested distance or turn.
Never consult the demonstration command, IDs, joint targets or scene recipe.
"""

import re


def _read(pattern, text):
    match = re.fullmatch(pattern, text)
    if not match:
        raise ValueError("Unexpected archive capability description")
    return match.groups()


def _table_variants(table):
    if table == "plain table":
        return "solid-colored tabletop", "table with no pattern"
    return "checkerboard tabletop", "table patterned with squares"


def _side(position):
    """Retain the distinction between inner and outer positions."""
    if position.startswith(("inner ", "center ", "center-")):
        side = position.replace("-", " ").split()[-1]
        return f"just {side} of center"
    return f"well to the {position.removeprefix('far ')}"


def _parts(group, text):
    """Reserve two setting descriptions per split, as well as separate goal clauses."""
    if group in ("box", "food", "bowl", "target", "screwdriver", "hold"):
        plural, table, goal = _read(r"pick up (.+) on a (.+ table) and (.+)", text)
        item = "piece of brown bread" if plural == "pieces of brown bread" else plural.removesuffix("s")
        source = f"on the {table}"
        surface, worktop = _table_variants(table)
        reserved = (
            f"the loose item on this {surface} is the {item}",
            f"there's a {surface} with the {item} lying on it",
            f"the arm faces a {worktop}. The object there is the {item}",
            f"you'll find the {item} on a {worktop}",
        )
        if group == "hold":
            return (
                f"the {item} rests {source}",
                f"the {table} has a loose {item} on it",
                *reserved,
            ), (
                f"lift the {item} and hold it over its starting spot",
                "keep the piece suspended above where it was lying",
                f"pick up the {item} and keep it raised in place",
                "grasp the object and hold it up directly above its original position",
                f"take the {item} off the table and keep it in the air above that spot",
                "hold the piece up for inspection right where it started",
                f"lift the {item} straight up and keep the fingers closed around it",
                "pick up the loose piece and pause above the same place without letting go",
                "raise the item and wait with it still in the gripper over that spot",
                f"keep the {item} aloft after picking it up from its original spot",
                f"show me the {item} by holding it in the air above where it started",
                "take the piece in the gripper and suspend it over the pickup point",
                "grip the object and leave it hovering directly above its starting place",
            )
        prep, target = _read(r"put them (in|on) a (.+)", goal)
    elif group == "stack":
        item, position, target = _read(r"stack a (.+) from the (.+) on top of a (.+)", text)
        source, prep = f"at the {position}", "on top of"
        depth, side = position.removesuffix(" of the table").split()
        edge = "near" if depth == "front" else "far"
        reserved = (
            f"the loose {item} sits toward the {depth} on the {side}",
            f"the piece on the {side} near the {depth} is the {item}",
            f"toward the {edge} end of the table, the {item} lies to the {side}",
            f"start with the {item} on the {side} toward the {edge} end of the table",
        )
    else:
        return _other_parts(group, text)

    end = f"{prep} the {target}"
    destination, side = target.rsplit(" on the ", 1)
    tune_end = f"{prep} the {destination} to the {side}"
    test_end = f"{prep} the {destination} over on the {side} side"
    return (
        f"the {item} is {source}",
        f"look for the {item} {source}",
        *reserved,
    ), (
        f"pick up the {item} and leave it {end}",
        f"lift the piece and set it down {end}",
        f"carry the {item} over and release it {end}",
        f"move the object through the air so it comes to rest {end}",
        f"grasp the {item} and place it {end}",
        f"take the loose piece off the table and put it {end}",
        f"lift the {item} and bring it to rest {end}",
        f"pick the piece up and let it go {end}",
        f"transfer the {item} by lifting it and placing it {tune_end}",
        f"grip the loose piece and lower it into place {tune_end}",
        f"get the {item} off the surface and let go once it is {test_end}",
        f"leave the piece resting {test_end} after lifting it off the table",
        f"put the {item} {test_end} by carrying it there in the gripper",
    )


def _other_parts(group, text):
    if group == "sort":
        a, b, side, spacing, pads, first, second = _read(
            r"sort (\w+) and (\w+) cubes onto matching pads, starting with the \1 cube on the "
            r"(\w+)\. The cubes are (.+)\. The pads sit (.+), with \1 on the (\w+) and \2 on the (\w+)",
            text,
        )
        spread, cubes_at = spacing.split(" on the ")
        span, pads_at = pads.split(" on the ")
        cube_gap = "together" if spread == "close together" else "apart"
        pad_gap = "central" if span == "closer to the middle" else "widely separated"
        cube_row = "closer" if cubes_at == "near arc" else "more distant"
        pad_row = "closer" if pads_at == "near arc" else "more distant"
        return (
            (f"the cubes are {spacing}, with {a} on the {side}. The pads sit {pads}, "
            f"with {a} on the {first} and {b} on the {second}"),
            (f"the {first} pad is {a} and the {second} pad is {b}. The pads are {pads}. "
            f"The cubes sit {spacing}, with the {a} cube on the {side}"),
            (f"on the {cubes_at}, the cubes sit {cube_gap}, {a} to the {side}. "
            f"On the {pads_at}, the {pad_gap} pads have {a} to the {first} and {b} to the {second}"),
            (f"the {pad_gap} pads follow the {pads_at}, {a} {first} and {b} {second}. "
            f"The {side} cube is {a}. Both cubes sit {cube_gap} along the {cubes_at}"),
            (f"on the {cube_row} curve, the {side} cube is {a} and the pair sits {cube_gap}. "
            f"The {pad_gap} pads on the {pad_row} curve go {a} {first}, {b} {second}"),
            (f"along the {pad_row} curve are {pad_gap} pads, {b} to the {second}, {a} to the {first}. "
            f"Along the {cube_row} curve the cubes sit {cube_gap}, {a} to the {side}"),
        ), (
            f"sort the cubes onto matching pads, {a} first and {b} second",
            f"put the {a} cube on the {a} pad before matching the {b} one",
            f"move {a} then {b} onto pads of their own colors",
            f"match both cubes to their pads by color, starting with {a}",
            f"carry the {a} cube to its pad and then do the same for {b}",
            f"place {a} before {b}, each on its own color pad",
            f"pair each block with its matching pad in the order {a}, {b}",
            f"match the {a} cube to its pad, then match the {b} cube to its pad",
            f"cover each pad with its matching cube, leaving {b} until after {a}",
            f"pick up {a} before {b} and leave each block on the pad of the same shade",
            f"make two color pairs by placing the {a} cube first and the {b} cube last",
            f"get both cubes onto the pads of their own colors, saving {b} for last",
            f"fill the {a} pad with its matching cube, followed by the {b} pad",
        )

    if group == "push":
        item, start, table, way, target = _read(
            r"slide a (.+) from (.+) on a (\w+ table) (.+) into the (.+) without lifting it", text
        )
        surface, worktop = _table_variants(table)
        side = start.split()[1]
        direction = "left" if "left" in way else "right"
        if way.startswith("forward"):
            test_way = f"mostly ahead with a slight drift to the {direction}"
        elif way.startswith("diagonally"):
            test_way = f"{direction} on a forward diagonal"
        elif way.startswith("straight"):
            test_way = f"directly sideways to the {direction}"
        else:
            test_way = f"mainly {direction} and a little back toward the robot"
        return (
            f"the {item} sits {start} on the {table}",
            f"on the {table}, the {item} starts {start}",
            f"the {item} lies a little to the {side} of the middle of the {surface}",
            f"look on the {surface} for the {item} slightly {side} of center",
            f"the {item} is offset a bit to the {side} on a {worktop}",
            f"there's a {worktop} and the {item} lies near its center on the {side}",
        ), (
            f"slide the {item} {way} into the {target}",
            f"push the piece {way} until it is inside the {target}",
            f"nudge the {item} {way} along the surface to the {target}",
            f"keep the object on the table while pushing it {way} into the {target}",
            f"shove the piece {way} into the {target}",
            f"move the {item} {way} to the {target} by sliding it",
            f"press against the edge to slide the object {way} into the {target}",
            f"slide the loose piece {way} until it fits within the {target}",
            f"send the piece sliding {way} to a stop in the {target}",
            f"push the {item} {way} to reach the {target} without picking it up",
            f"guide the {item} {test_way} with a push so it ends up inside the {target}",
            f"get the piece into the {target} by nudging it {test_way} across the tabletop",
            f"give the object a push {test_way} and leave it within the {target}",
        )

    if group == "pull":
        item, side, amount = _read(
            r"pull the (.+) on the robot's (.+) (\d+ cm) toward its base along the tabletop "
            "and release it on the orange mark", text
        )
        return (
            f"the {item} is on the robot's {side}",
            f"on the robot's {side} there is a loose {item} and an orange mark",
            f"the {item} sits on the {side} of the table as seen from the base",
            f"from the arm's perspective the {item} starts on the tabletop to the {side}",
            f"the {item} lies on the table {_side(side)} from the robot's point of view",
            f"looking across the table from the base, you'll see the {item} {_side(side)}",
        ), (
            f"pull the {item} {amount} toward the base and release it on the orange mark",
            f"grasp the piece and drag it inward {amount} to the orange spot, then let go",
            f"draw the {item} {amount} closer along the table and leave it on the orange mark",
            f"grip the item and slide it back {amount} onto the orange marker before releasing it",
            f"bring the piece {amount} closer by pulling it to the orange spot",
            f"pull the {item} back {amount} along the table and let go at the orange mark",
            f"drag the piece {amount} toward the robot and leave it on the orange spot",
            f"take the {item} in the gripper and pull it inward {amount} to the orange mark",
            f"bring the {item} nearer with a {amount} pull ending on the orange mark",
            f"draw the piece back {amount} in the gripper and let go at the orange marker",
            f"take hold of the piece, move it {amount} toward the arm and let go on the orange spot",
            f"shorten the gap by {amount} with a pull that leaves the {item} on the orange mark",
            f"hold the piece as it slides {amount} inward, then release it at the orange marker",
        )

    if group == "rotate":
        dial, where, turn = _read(
            r"grip the (.+ dial) on the (.+), turn it (\d+ degrees \w+) and leave its white "
            "pointer aligned with the gold mark", text
        )
        reach, side = where.split()
        distance = "close by" if reach == "near" else "farther away"
        depth = "front" if reach == "near" else "back"
        return (
            f"the {dial} is on the {where}",
            f"on the {where} is the {dial} with a white pointer and a gold mark",
            f"the control at the {where} position is the {dial}",
            f"the {dial} occupies the {where} part of the table",
            f"the {dial} sits {distance}, {_side(side)}",
            f"look toward the {depth} for the {dial} {_side(side)}",
        ), (
            f"turn the {dial} {turn} to align the pointer with the gold mark",
            f"twist the knob {turn} until the white and gold lines meet",
            f"rotate the handle {turn} to point at the gold tick",
            f"adjust the {dial} {turn} so the indicator faces the gold line",
            f"line up the marks by twisting the dial {turn}",
            f"bring the pointer to the gold tick by turning the knob {turn}",
            f"grasp the {dial} and twist it {turn} to the gold mark",
            f"rotate the control {turn} until the lines match",
            f"set the white pointer to the gold mark by turning the control {turn}",
            f"give the dial a twist of {turn} to align its white and gold markings",
            f"bring the white line around {turn} to match the gold one",
            f"set the white needle at the gold line with a turn of {turn}",
            f"move the white indicator {turn} so it lines up with the gold reference tick",
        )

    if group == "drawer":
        drawer, handle, where = _read(r"open the (.+ drawer) with a (.+ handle) (on the .+)", text)
        side, depth = _read(r"on the (.+) near the (.+) of the table", where)
        height, color, _ = drawer.split()
        bar = "narrow" if handle == "slim handle" else "thick"
        return (
            f"the {drawer} with a {handle} is {where}",
            f"the {drawer} sits {where} and has a {handle}",
            f"at the {depth} of the table on the {side} is the {drawer} fitted with a {handle}",
            f"look near the {depth} on the {side} for a {drawer} fitted with a {handle}",
            f"toward the {depth}, {_side(side)}, is a {color} drawer. It's {height} with a {bar} grip",
            f"the {bar} pull belongs to a {height} drawer in {color}, {_side(side)} at the {depth}",
        ), (
            f"open the {drawer} using its handle",
            "grip the handle and slide the drawer out",
            f"pull on the {handle} to open the drawer",
            "draw the drawer out of its housing and leave it open",
            f"slide the {drawer} toward the robot by its handle",
            "give the drawer handle a pull to open it",
            f"take hold of the {handle} and pull the drawer out",
            "open the drawer by drawing its front bar toward the arm",
            "make the inside accessible by pulling the drawer toward the arm",
            f"leave the {drawer} open after sliding it out by its handle",
            f"take hold of the {handle} and bring the closed drawer out along its rails",
            "pull the drawer open far enough to see inside",
            "slide the drawer from shut to open using the bar on the front",
        )

    if group == "tool":
        tool, stand, button, panel = _read(
            r"pick up the (.+ plunger) from the (.+ stand) and hold down the (.+ button) "
            "on the (.+) with its tip", text
        )
        stand_depth, stand_side, _ = stand.split()
        height, button_depth, button_side = _read(r"(\w+) panel at the (\w+) (\w+)", panel)
        tool_pos = f"to the {stand_side}, " + ("close by" if stand_depth == "near" else "farther back")
        panel_pos = f"to the {button_side}, " + ("close by" if button_depth == "near" else "farther back")
        return (
            f"the {tool} is in the {stand}. The {button} is on the {panel}",
            f"the {panel} has a {button}. The {stand} holds the {tool}",
            (f"the {button} sits in a {height} panel on the {button_depth} {button_side}. "
            f"Find the {tool} in its holder at the {stand_depth} {stand_side}"),
            (f"at the {stand_depth} {stand_side} a stand carries the {tool}. "
            f"At the {button_depth} {button_side} a {height} panel houses the {button}"),
            f"the stand for the {tool} is {tool_pos}. The {height} panel with the {button} is {panel_pos}",
            (f"look {panel_pos} for a {height} panel containing the {button}. "
            f"The {tool} rests in a holder {tool_pos}"),
        ), (
            "lift the plunger and keep the button pressed with its tip",
            f"take the {tool} out of its holder and use the tip to hold the switch down",
            f"press and hold the {button} with the end of the plunger",
            "reach into the recess with the tool from the stand and keep the switch down",
            f"pick up the {tool} and hold the button down with its tip",
            "use the plunger from the stand to press and hold the button",
            f"depress the {button} with the plunger tip and keep it there",
            "grasp the tool and keep its tip pressed down on the switch",
            "use the tip of the handheld tool to depress the button and maintain pressure",
            f"fetch the {tool} and use it to keep the panel button pushed in",
            "activate the switch by picking up the plunger and holding its tip against the button",
            f"keep the {button} depressed using the tool lifted from the stand",
            "reach the switch with the narrow end of the tool and leave it pressed down",
        )
    raise ValueError(f"Unknown archived VLA group {group!r}")


def prompts(record, split: str) -> list[str]:
    """Use the same goal in all splits, reserving whole clauses and question forms."""
    original = record.task["capability_description"]
    text, = _read(r"A model that can (.+)\.", original)
    scenes, goals = _parts(record.group, text)
    if split not in ("train", "tune", "test"):
        raise ValueError("Expected train, tune or test")
    pos = {"train": 0, "tune": 2, "test": 4}[split]
    scene, alternate = scenes[pos:pos + 2]
    first, second = scene[0].upper() + scene[1:], alternate[0].upper() + alternate[1:]
    train, tune, test = goals[:8], goals[8:10], goals[10:]
    if split == "train":
        rows = []
        for i, goal in enumerate(train):
            if i % 2:
                rows.extend((
                    f"I want the arm to {goal}. {first}.",
                    f"{first}. I need a model that can {goal}.",
                    f"Build a robot that can {goal}. {second}.",
                    f"{second}. How can I get the arm to {goal}?",
                ))
            else:
                rows.extend((
                    f"{first}. {goal.capitalize()}.",
                    f"{goal.capitalize()}. {second}.",
                    f"Can the arm {goal}? {first}.",
                    f"{second}. Teach the robot to {goal}.",
                ))
        rows[0] = original
        return rows
    if split == "tune":
        return [
            f"{first}. I'd like the arm to {tune[0]}.",
            f"A robot should be able to {tune[0]}. {second}.",
            f"{second}. Can you teach a robot to {tune[1]}?",
            f"The skill I have in mind is to {tune[1]}. {first}.",
        ]
    return [
        f"{first}. My request is for the arm to {test[0]}.",
        f"Could a robot learn to {test[0]}? {second}.",
        f"{second}. What I want the arm to do is {test[1]}.",
        f"Is it possible for the gripper to {test[1]}? {first}.",
        f"{first}. Give me an arm that knows how to {test[2]}.",
        f"My goal is to have a model that lets the arm {test[2]}. {second}.",
    ]
