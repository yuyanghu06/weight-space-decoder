"""Separate capability descriptions for weight generation from per-turn instructions.

No layout, scene description or stored demonstration command is needed here.
The only optional scene-specific words are the colors requested by a user for
an explicit pickup sequence. They never enter the generator.
"""

from .general_prompts import prompts as _original

# Add independently phrased requests to the original corpus. In particular,
# distinguish pushing from picking up, and pads from open boxes. The two pad
# skills keep shared sentence forms in the original corpus and get different
# wording here, so the shared forms are not the only way to learn the count.
_TRAIN = {
    "ball": (
        "I want the arm to get a loose ball to stop inside a marked square.",
        "Build a ball roller for a tabletop where the goal can move between games.",
        "The skill I need is steering a sphere across the surface with a gentle push.",
        "Can it aim a rolling ball at a patch on the table and leave it there?",
        "Make a robot that keeps a ball in contact with the table as it nudges it home.",
        "A ball and a goal are on the table. Give me a policy for rolling one to the other.",
        "Help the arm learn how hard to push so a ball comes to rest on its mark.",
        "The robot should play a game of rolling a ball into a square scoring zone.",
    ),
    "sort": (
        "Build a color sorter for a pair of cubes and two flat pads.",
        "My robot should match both blocks to the painted squares by color.",
        "Two cubes are mixed up. I want a skill that puts each onto its own colored patch.",
        "Can the arm learn which of the two pads goes with each cube from the colors?",
        "Give me a model for pairing two colored blocks with like-colored landing pads.",
        "The goal is two occupied pads with the same colors as the cubes sitting on them.",
        "I need both pieces put away on squares that match their colors, one per square.",
        "Teach the robot to tidy a pair of cubes using the colors of the flat pads as a guide.",
    ),
    "sort_three": (
        "The arm should cover three pads using blocks of the corresponding colors.",
        "Give me a model for a tabletop game of matching three cubes with colored squares.",
        "How can I get a robot to put a trio of blocks onto their own colored pads?",
        "Three loose cubes need homes. Each should sit on a flat patch of its own color.",
        "I want a color sorter that handles a set of three cubes and three landing pads.",
        "Teach the arm to compare the pad colors with all three blocks and pair them up.",
        "Each of three painted squares needs a cube of that shade set on top.",
        "Make a robot that can finish three color matches by moving cubes onto pads.",
    ),
    "push": (
        "I need a sliding skill for getting a loose piece entirely inside a marked square.",
        "Make the robot push a flat object to a target while it rests on the table.",
        "Can the arm learn to play a tabletop game where it shoves a puck onto a mark?",
        "Give me a model that moves a tile by pressing its edge until it reaches the goal.",
        "The piece should stay flat as the arm nudges it across the board to a square.",
        "Teach the robot to push a block far enough to clear the boundary of a scoring area.",
        "The goal is to slide a puck across the surface and stop it in the painted zone.",
        "I'd like a policy for moving a tile to a patch of color with a fingertip push.",
    ),
    "pull": (
        "I need the arm to bring a piece within reach by gripping it and sliding it inward.",
        "Teach a robot to drag a small object back along the table to a marker.",
        "The arm should keep hold of the block while drawing it nearer, then let go.",
        "Make a skill for retrieving a puck by pulling it toward the base.",
        "Can the robot pinch a loose piece and slide it back to the near mark?",
        "I want a model for pulling objects closer across a flat surface.",
        "A piece sits beyond a target. The robot should grasp it and drag it back onto the spot.",
        "Learn to draw an item in along the tabletop while keeping it between the fingers.",
    ),
    "stack": (
        "Build a skill for making a stable two-block tower.",
        "Can the robot lift the loose cube and leave it balanced on a taller support?",
        "I need a model that uses one block as the foundation for another.",
        "The arm should put a second level on a tower that starts one block high.",
        "Teach the robot how to pile two pieces up and let go without toppling them.",
        "The finished arrangement should be a cube sitting securely on a base block.",
        "Give me a policy that stacks a piece on supports of different heights.",
        "Make the gripper place the upper block so the lower one can hold it up.",
    ),
    "rotate": (
        "I need an arm that can adjust a rotary control until its indicator meets a mark.",
        "The model should turn a knob either way to reach the requested setting.",
        "Can a robot learn to set a dial by aligning the white and gold lines?",
        "Teach the gripper to twist a handle to point at a tick on the base.",
        "Give me a skill for correcting the angle of a dial using the visible pointer.",
        "I want the arm to bring the pointer around to the gold mark and stop.",
        "A knob controls the direction of a needle. Turn it to the indicated position.",
        "Build a model for setting a rotary dial to match a reference line.",
    ),
    "drawer": (
        "Can you make a robot that gets a drawer open by pulling on the front bar?",
        "I need the arm to slide a closed drawer out and leave it open.",
        "Teach the gripper how to pull out a drawer using the handle on its face.",
        "Give me a skill for getting access to a drawer by drawing it toward the robot.",
        "The arm should take the handle and pull the drawer along its runners.",
        "Build a model that exposes the inside of a cabinet drawer by sliding it out.",
        "The drawer starts shut. I want the robot to bring it out of the cabinet.",
        "I want an arm that can open a small sliding drawer and release its grip.",
    ),
    "tool": (
        "Build a model for reaching a sunken button with a handheld plunger.",
        "The arm should take a tool from its stand and hold down a switch with the tip.",
        "How can I get a robot to push a button at the bottom of a recess using a tool?",
        "Teach the gripper to pick up a plunger and operate the panel switch.",
        "I need a robot that presses the end of a tool into a recessed control.",
        "A button is hard to reach. Have the arm lift the tool and use it to press down.",
        "Give me a skill for activating a switch with the narrow end of a plunger.",
        "The task is to fetch a button pusher from its holder and keep the button depressed.",
    ),
    "hold": (
        "I need a robot that can keep a small object aloft in its grip.",
        "Can the arm lift a loose item and wait with the fingers still closed around it?",
        "Give me a model that takes a toy off the table and keeps it suspended.",
        "The goal is a firm grasp that lasts after the piece leaves the surface.",
        "Teach the arm to pick up and hang on to a stick or block.",
        "I want the gripper to keep a piece raised so I can inspect it.",
        "Build a skill for lifting an item and holding it above where it started.",
        "Make the robot keep the object in its grasp in midair.",
    ),
    "bowl": (
        "My robot needs to lift a cube over the rim of a bowl and let it go inside.",
        "Can the arm learn to leave a piece resting at the bottom of a bowl?",
        "Build a model for loading a small object into an empty bowl.",
        "Teach the gripper to carry a block from the worktop into a bowl.",
        "The robot should leave the cube sitting inside the curved sides of a bowl.",
        "A piece is out on the table. I want the arm to put it away in the bowl.",
        "I need a skill for picking up a cube and releasing it into a bowl.",
        "Give me a policy that can fill a bowl with a single loose cube.",
    ),
    "target": (
        "Give me a model that picks up a block and lands it on a flat colored patch.",
        "The arm needs to lift an item and leave it centered on a tabletop marker.",
        "Can the gripper carry one block through the air to a marked landing spot?",
        "Teach the robot to set a piece down on a flat target after grasping it.",
        "Build a placement skill for lifting a loose block onto a painted area.",
        "I want the arm to pick the piece up and let it go over the target square.",
        "A mark shows where the block belongs. The robot should lift it and place it there.",
        "Learn to grasp an object off the table and release it on a colored marker.",
    ),
    "box": (
        "Make a packing skill that can put one loose cube inside an open box.",
        "Can the arm learn to lift a single piece over the walls of a bin and release it?",
        "I need a robot that loads an empty box with the cube from the table.",
        "One cube, one box. Teach the arm to pack the cube away.",
        "Give me a model for taking a piece off the worktop and depositing it inside a box.",
        "The arm should carry a cube to an open bin and leave it resting inside.",
        "Build a policy for boxing up a single tabletop item.",
        "I want the gripper to bring an object over a box and drop it in.",
    ),
    "food": (
        "A serving robot should move a loose snack from the table onto a plate.",
        "Can the arm learn to plate a piece of bread or a banana?",
        "Teach the robot to pick up food and leave it on a serving dish.",
        "I need a model for loading a plate with the food beside it.",
        "Give me a skill for transferring a single food item onto a plate.",
        "The arm should carry the snack over to an empty dish and let go.",
        "I'd like a robot that can get a banana off the worktop and onto a plate.",
        "Build a policy for serving bread by picking it up and putting it on a dish.",
    ),
    "screwdriver": (
        "Build a model to tidy a screwdriver away in a box or on a tool mat.",
        "I want an arm that returns a loose screwdriver to its storage spot.",
        "Can the gripper pick up a screwdriver and leave it on the marked mat?",
        "A screwdriver is lying out. Teach the robot to put it back in the toolbox.",
        "Give me the skill of relocating a screwdriver by grasping its handle.",
        "The workbench needs clearing. The arm should carry the screwdriver back to its place.",
        "I need a policy for lifting a screwdriver and setting it down in its assigned area.",
        "Make a robot that stows a screwdriver after use.",
    ),
    "sort_boxes": (
        "Give me a model that packs each loose piece into a bin of the same color.",
        "Can a robot learn to sort two or three objects using the colors of the box rims?",
        "I need a skill for putting colored shapes away in matching open boxes.",
        "The robot should compare each item's shade with the bins and drop it in its match.",
        "Build a sorter that uses color to assign cubes, blocks and pucks to containers.",
        "There are several boxes. Teach the arm to put like-colored pieces inside each one.",
        "I want a robot that can clear a table into color-coded bins, one item per bin.",
        "Make the gripper sort a mix of shapes by packing every object into its matching box.",
    ),
}

_TUNE = {
    "ball": "Teach the robot to roll a sphere to a resting place inside a marked region.",
    "sort": "A color-pairing skill should leave two cubes on two matching pads.",
    "sort_three": "I have three cubes for a robot to distribute by color across flat pads.",
    "push": "Build a model that uses a short shove to put a tile within a painted boundary.",
    "pull": "I need the gripper to drag an item inward across the surface to a target.",
    "stack": "My robot should end up with one block balanced on the other after release.",
    "rotate": "The arm has to adjust a dial so the moving line meets the fixed one.",
    "drawer": "Teach the robot to make the contents of a sliding drawer accessible.",
    "tool": "I need a skill for using a plunger as an extension to press a low button.",
    "hold": "Give me a skill that keeps an object raised between the jaws after pickup.",
    "bowl": "A bowl is waiting to receive the piece. I want the arm to load it.",
    "target": "Teach the gripper to lift a piece and deposit it on a flat colored mark.",
    "box": "I want the arm to clear away one object by packing it into a bin.",
    "food": "Build a skill that can load an empty dish with a snack from the worktop.",
    "screwdriver": "I'd like a robot that can restore a screwdriver to its usual place.",
    "sort_boxes": "The arm should load each bin with an object that matches its color.",
}

_TEST = {
    "ball": "Make me an arm that scores by rolling a ball to a stop in a goal square.",
    "sort": "I need a robot to complete two color matches by carrying blocks to pads.",
    "sort_three": "Can the arm pair a trio of painted tiles with cubes of the same shades?",
    "push": "I'd like to send a tile sliding into the scoring zone with a push from the arm.",
    "pull": "Give the arm the ability to reel a piece in across the table using its grip.",
    "stack": "I want the arm to make a pair of blocks stand two high without falling.",
    "rotate": "Can the robot dial in the indicated setting by twisting the control?",
    "drawer": "I need a model for bringing a shut drawer out on its slides by the front grip.",
    "tool": "Make the arm operate the recessed control with a tool it picks up first.",
    "hold": "Build a robot that can show me an object by holding it up above the table.",
    "bowl": "Could the arm put a cube away by lifting it over the lip of a bowl?",
    "target": "I need a model for carrying one block off the surface to a marked landing area.",
    "box": "Teach the robot to load a lone cube into the open carton on the workbench.",
    "food": "Make a model that gets the dish ready to serve by placing the food on it.",
    "screwdriver": "I want an arm that puts the screwdriver back in storage when I'm done.",
    "sort_boxes": "Build a packing robot that can tell which open bin to use from each item's hue.",
}


def prompts(group: str, split: str) -> list[str]:
    """Return 32 training, four validation or six held-out capability descriptions."""
    rows = _original(group, split)
    if split == "train":
        if group == "sort_boxes":
            # The original second entry duplicates the first with a missing space.
            rows[1] = "Teach a robot to sort loose objects into bins that share their color."
        rows.extend(_TRAIN[group])
    else:
        rows.append({"tune": _TUNE, "test": _TEST}[split][group])
    return rows


def systems() -> tuple[str, ...]:
    """Shared system prompts independent of behavior, table and desired pickup order."""
    from .vla_policy import DEFAULT_SYSTEM

    return (
        DEFAULT_SYSTEM,
        "Follow the user's request. Watch the table and the gripper as you move the arm.",
        "Use the front and wrist views to guide the robot through the requested task.",
    )


# Alternative direct instructions apply to every scene of their group. A command
# that asks for a particular object or direction would contradict some recordings.
_COMMANDS = {
    "ball": ("Roll the ball to the marked spot.", "Nudge the ball into the square."),
    "sort": ("Match both cubes to their pads by color.", "Sort two blocks by pad color."),
    "sort_three": ("Match three blocks to pads by color.", "Put all three cubes on matching pads."),
    "push": ("Slide the piece into the square.", "Push the object along the table to the mark."),
    "pull": ("Drag the piece back to the mark.", "Pull the object closer along the tabletop."),
    "stack": ("Lift the piece onto its support.", "Make a stable stack of two blocks."),
    "rotate": ("Twist the dial until the marks align.", "Turn the knob to point at the gold mark."),
    "drawer": ("Open the drawer using its handle.", "Slide the drawer out and leave it open."),
    "tool": ("Press the switch with the tool tip.", "Use the plunger to hold the button down."),
    "hold": ("Keep the item raised in your grip.", "Lift the piece and hold on to it."),
    "bowl": ("Drop the cube into the bowl.", "Take the item off the table and put it in the bowl."),
    "target": ("Carry the block to the marker.", "Lift the piece and set it on the target."),
    "box": ("Put the cube inside the box.", "Lift the single item and pack it into the bin."),
    "food": ("Serve the food on the dish.", "Pick up the snack and leave it on the plate."),
    "screwdriver": ("Put the screwdriver away.", "Return the screwdriver to its storage spot."),
    "sort_boxes": ("Put the pieces in matching bins.", "Sort the items into boxes by color."),
}


def commands(group: str, order=()) -> tuple[str, ...]:
    """Instructions for one fixed VLA, optionally specifying the pad pickup order."""
    if not order:
        return (_original(group, "train")[0], *_COMMANDS[group])
    if len(order) != {"sort": 2, "sort_three": 3}.get(group) or len(set(order)) != len(order):
        raise ValueError("Specify one distinct color per cube in the requested pad sort")
    # Naming the first n-1 colors uniquely determines the order. In particular,
    # the two-cube choice is expressed with a different color word for each order.
    priority = f"{order[0]} first"
    if len(order) == 3:
        priority += f", then {order[1]}"
    return (
        f"Sort the cubes onto matching pads, {priority}.",
        f"Match each block to its pad by color. Move {priority}.",
        f"Put the cubes on their own color pads. Pick up {priority}.",
    )


def live_variants(group, split):
    """Direct commands for the box-versus-hold study. Never read test descriptions."""
    if group not in ("box", "hold") or split not in ("train", "guard"):
        raise ValueError("Expected box or hold training or validation commands")
    if split == "guard":
        return {
            "box": ("Set it inside the bin for me.", "Put the object in the carton please."),
            "hold": ("Lift it up and stay there.", "Keep the object aloft in your grip."),
        }[group]
    # Exclude generation requests and examples naming an object that could
    # contradict the recorded table. The paired trials all share one cube.
    direct = [
        s for s in _original(group, "train")
        if not s.startswith("I need") and "stick" not in s and "toy" not in s
    ]
    extra = {
        "box": (
            "Store the block inside the container.", "Put it in the carton.",
            "Raise the cube and drop it into the container.",
            "Please pack this object into its box.", "Lower it into the open bin.",
            "Move the block into the box and let go.",
        ),
        "hold": (
            "Keep it in your grasp above the surface.", "Show me the block and keep it up.",
            "Hang on to the item once it is off the table.",
            "Please raise the object and wait.", "Grasp it and leave it suspended.",
            "Lift it and keep the gripper closed.",
        ),
    }[group]
    return tuple(dict.fromkeys((*commands(group), *direct, *extra)))
