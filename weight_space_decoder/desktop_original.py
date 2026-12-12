"""Natural-language descriptions of the original desktop training scenes."""

_DESCRIPTIONS = {
    "object-in-box": (
        "A small green object shaped like a rectangular block sits directly in front of the arm on a light tabletop. "
        "An open box with bright orange sides sits to the arm's right. "
        "The arm picks up the green piece and lets it go inside the box."
    ),
    "purple-cube-in-box": (
        "A purple cube is the piece to pick up on a pale table with red, green, and blue blocks nearby. "
        "The arm sorts out the purple cube and drops it into an open brown cardboard-colored box on its right."
    ),
    "blue-lego-in-cup": (
        "A blue building brick with little round studs sits on a dark work mat surrounded by red and yellow bricks and cups. "
        "The sorting goal is to pick up the blue brick and drop it into the matching blue cup to the arm's right."
    ),
    "red-cube-in-box": (
        "One red cube sits near the middle of a plain light tabletop. "
        "A brown open box with raised sides sits to the arm's right. "
        "The arm carries the red cube over the edge and places it inside."
    ),
    "cube-in-bin": (
        "A red cube rests in front of the arm on a clear, light work surface. "
        "A gray open bin on the right is the collection container. "
        "The arm lifts the cube and drops it into the bin."
    ),
    "green-cube-in-bowl": (
        "The arm faces a single green cube on a light tabletop and a round white bowl to its right. "
        "The cube goes inside the bowl, below its rim."
    ),
    "plush-cube-on-bowl": (
        "A yellow cube-shaped plush toy with tiny brown stitches sits on a light table. "
        "A white bowl waits off to the right. "
        "The intended action is to lift the soft toy and set it onto the bowl."
    ),
    "scoop-brown-snack": (
        "A small brown snack piece sits on a light tabletop beside a shallow scooping tray with white pellets and a little shovel. "
        "The brown receiving box is on the arm's left. "
        "This is a setup for scooping and transferring the snack, with the shovel and pellets shown as fixed props."
    ),
    "press-button": (
        "A bright red round push button with a dark collar sits directly in front of the arm on a light table. "
        "The intended action is to reach down and press the red switch. "
        "The button is shown as a simple shape with no working switch mechanism."
    ),
    "press-with-aluminum": (
        "A narrow silver aluminum bar with raised rails lies in front of the arm on a pale table. "
        "A red push button sits near a square yellow return area on the arm's right. "
        "The task is to use the bar to press the button and put the bar back on the yellow mark."
    ),
    "drawer-if-empty": (
        "A blue rectangular block sits in front of the arm on a light worktop. "
        "A gray cabinet and a shallow open drawer with a dark handle sit to the right. "
        "The task is to put the block into the drawer if it is empty. The drawer stays open in this preview."
    ),
    "screwdriver-placement": (
        "A blue-handled screwdriver with a silver shaft lies across a plain light table. "
        "A brown tool box and a flat black square are both visible to the arm's right. "
        "The screwdriver can be moved toward the box or the marked square."
    ),
    "drawer-and-screwdriver": (
        "A blue-handled screwdriver lies in the foreground of a light workbench with a brown box and black square off to the right. "
        "An open gray drawer and a spare blue block are visible in the same setup. "
        "The screwdriver is the movable tool in the preview. The drawer and block show the other work done at this bench."
    ),
    "grab-pooh": (
        "A little yellow plush toy with round ears sits on a dark mat laid over a light tabletop. "
        "The arm reaches for the soft toy, lifts it, and keeps holding it above the mat."
    ),
    "black-blue-goal": (
        "A black cube starts in front of the arm on a plain light surface. "
        "A flat blue square to the right marks where the cube should end up. "
        "The arm moves the cube onto the blue mark."
    ),
    "sort-pills": (
        "A red pill sits in front of a group of white sorting compartments on a pale tabletop. "
        "A red cross, blue circle, yellow triangle, and green square identify different places for the colored pills. "
        "The red pill is the movable piece and belongs at the red cross. The other pills are shown beside the compartments."
    ),
    "toy-car-stations": (
        "A small blue toy car with dark wheels sits on a light tabletop laid out as a repair shop. "
        "Gray, orange, and green work areas, a blue parking bay, and a little duster show where the car can go. "
        "The car is the movable piece in this setup for moving, pushing, or parking between stations."
    ),
    "teabag-cup": (
        "A flat brown tea bag with a small white tag sits in front of the arm on a light table. "
        "An open white cup on the right is ready for the tea bag. "
        "The arm picks up the bag and drops it inside the cup."
    ),
    "bread-plate": (
        "One brown piece of bread sits on a bare light table in front of the arm. "
        "A round white plate on its right is the serving spot. "
        "The arm lifts the bread and sets it down on the plate."
    ),
    "bananas-plate": (
        "Yellow bananas and an empty round white plate sit on a light tabletop. "
        "This scene is for sorting or serving fruit by putting the bananas onto the plate one at a time. "
        "The arm can move the banana in front of it, with another banana displayed beside the plate."
    ),
    "bread-and-bananas": (
        "A light serving table holds brown bread, yellow bananas, and a white plate to the arm's right. "
        "It shows a snack setup for serving bread or arranging fruit on the same plate. "
        "The front banana moves in the preview while the bread and other banana stay beside the plate."
    ),
    "bread-bananas-teabag": (
        "Bread, yellow bananas, and a white plate share a light tabletop with a tea bag and an open white cup. "
        "The scene shows both serving food on a plate and making tea by putting the bag into the cup. "
        "The front banana is the item the arm can move in the preview."
    ),
    "refill-water": (
        "A clear-looking plastic cup sits in front of the arm on a light table near a small white water dispenser. "
        "The dispenser has a dark drip tray and a short nozzle above it. "
        "The cup can move between the table and the dispenser in this setup for refilling water."
    ),
    "orange-on-plate": (
        "A round orange sits alone in front of the arm on a light table. "
        "A round white plate waits to the right. "
        "The arm picks up the orange fruit and sets it on the plate."
    ),
    "yellow-brown-box": (
        "A bright yellow cube sits on a plain pale tabletop with an open brown box on the arm's right. "
        "The task is to lift the yellow cube and put it inside the brown container."
    ),
    "yellow-gray-box": (
        "A yellow cube starts in front of the arm on a light work surface. "
        "The receiving box is gray, with raised walls and an open top on the right. "
        "The yellow cube belongs inside the gray box."
    ),
    "red-brown-box": (
        "A red cube is the only movable piece on the light tabletop. "
        "A brown box stands open to the right of the arm. "
        "The goal is to put the red cube down inside the brown box."
    ),
    "red-gray-box": (
        "The scene pairs a red cube in front of the arm with a gray open box on the right. "
        "Both rest on a plain light tabletop. "
        "The arm lifts the red cube and releases it inside the gray container."
    ),
    "blue-brown-box": (
        "A blue cube sits in the middle of a pale work surface in front of the arm. "
        "There is an open brown box to the right for the blue cube. "
        "The cube goes through the open top and comes to rest inside."
    ),
    "green-gray-box": (
        "A green rectangular block sits on a bare light table within reach of the arm. "
        "The destination is an open gray box to the right. "
        "The arm grasps the green block and sets it down inside the gray box."
    ),
    "yellow-beige-box": (
        "A yellow rectangular block lies in front of the arm on a plain light table. "
        "An open beige box with tan sides sits to the right. "
        "The arm moves the yellow block into the beige container."
    ),
    "sim-place": (
        "A red cube and a shallow red tray sit on a checkerboard table. "
        "The tray is to the arm's right and has a low raised rim. "
        "The arm picks up the red cube and lets it go inside that tray."
    ),
    "sim-hold": (
        "A small red cube sits directly in front of the arm on a checkerboard table. "
        "The task is to lift the red cube and keep it held in the gripper above where it started."
    ),
}


def describe_original(row: dict) -> str:
    """Return the scene description for an original training row."""
    return _DESCRIPTIONS[row["id"]]
