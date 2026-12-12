"""Tabletop props for the original policies' desktop previews."""

import xml.etree.ElementTree as ET
from math import cos, pi, sin

DARK = ".10 .11 .13 1"
WHITE = ".91 .89 .82 1"
RED = ".95 .09 .08 1"
BLUE = ".10 .35 .83 1"
GREEN = ".19 .61 .36 1"
YELLOW = ".99 .80 .14 1"
BROWN = ".45 .26 .13 1"
BEIGE = ".75 .62 .44 1"
SILVER = ".61 .66 .70 1"


def _geom(body, name, kind, size, pos, color, **rotation):
    # Keep visual details out of both contact detection and object inertia.
    ET.SubElement(body, "geom", name=f"prop_{name}", type=kind, size=" ".join(map(str, size)),
                  pos=" ".join(map(str, pos)), rgba=color, contype="0", conaffinity="0", mass="0",
                  **rotation)


def _box(body, name, size, pos, color, **rotation):
    _geom(body, name, "box", size, pos, color, **rotation)


def _tray(body, name, x, y, width, depth, height, color):
    _box(body, f"{name}_floor", (width, depth, .002), (x, y, .002), color)
    for side in (-1, 1):
        _box(body, f"{name}_end_{side}", (.002, depth, height), (x + side * width, y, height), color)
        _box(body, f"{name}_side_{side}", (width, .002, height), (x, y + side * depth, height), color)


def _cup(body, name, x, y, radius, height, color):
    _geom(body, f"{name}_floor", "cylinder", (radius, .002), (x, y, .002), color)
    for i in range(12):
        angle = 2 * pi * i / 12
        _box(body, f"{name}_wall_{i}", (.0015, radius * .27, height / 2),
             (x + radius * cos(angle), y + radius * sin(angle), height / 2), color,
             euler=f"0 0 {angle}")


def _brick_cups(world, block, slot):
    table = world.find("geom[@name='table']")
    table.attrib.pop("material", None)
    table.set("rgba", DARK)
    _box(slot, "dark_work_surface", (.15, .16, .001), (.035, .025, -.001), DARK)
    for i, (x, y) in enumerate(((-.009, -.006), (-.009, .006), (.009, -.006), (.009, .006))):
        _geom(block, f"brick_stud_{i}", "cylinder", (.004, .0016), (x, y, .0136), BLUE)
    for i, (y, color) in enumerate(((-.059, RED), (.051, YELLOW))):
        _cup(slot, f"sorting_cup_{i}", .102, y, .025, .037, color)
        _box(slot, f"loose_brick_{i}", (.012, .008, .008), (.049, y * 1.45, .008), color)


def _button(body, x, y):
    _geom(body, "button_base", "cylinder", (.026, .004), (x, y, .004), DARK)
    _geom(body, "button_collar", "cylinder", (.020, .003), (x, y, .009), SILVER)
    _geom(body, "button_light", "cylinder", (.016, .005), (x, y, .014), RED)


def _drawer(slot, x=0, y=0):
    _box(slot, "drawer_cabinet", (.037, .041, .026), (x - .074, y, .026), SILVER)
    _box(slot, "drawer_face", (.006, .045, .019), (x + .046, y, .019), SILVER)
    _box(slot, "drawer_handle", (.007, .018, .004), (x + .055, y, .020), DARK)


def _snack_station(slot):
    _tray(slot, "scooping_tray", .105, -.012, .034, .042, .010, BEIGE)
    for i in range(12):
        x = .082 + .015 * (i % 4)
        y = -.039 + .017 * (i // 4)
        _geom(slot, f"pellet_{i}", "sphere", (.004,), (x, y, .008), WHITE)
    _box(slot, "scoop_pan", (.017, .016, .003), (.082, -.093, .005), SILVER)
    _box(slot, "scoop_handle", (.026, .004, .004), (.121, -.093, .004), DARK)


def _pills(slot, block):
    sphere = block.find("geom[@name='object_0']")
    sphere.set("type", "ellipsoid")
    sphere.set("size", ".015 .009 .015")
    for i, (y, color) in enumerate(((-.075, BLUE), (0, YELLOW), (.075, GREEN))):
        _tray(slot, f"pill_compartment_{i}", .092, y, .029, .028, .007, WHITE)
        _geom(slot, f"pill_{i}", "ellipsoid", (.010, .005, .005), (.143, y, .006), color)
    _box(slot, "cross_long", (.017, .005, .001), (0, 0, .006), RED)
    _box(slot, "cross_short", (.005, .017, .001), (0, 0, .006), RED)
    _geom(slot, "circle", "cylinder", (.014, .001), (.092, -.075, .006), BLUE)
    for i, (x, y, angle) in enumerate(((.084, .005, pi / 3), (.100, .005, -pi / 3), (.092, -.009, 0))):
        _box(slot, f"triangle_{i}", (.009, .0016, .001), (x, y, .006), YELLOW, euler=f"0 0 {angle}")
    _box(slot, "square", (.013, .013, .001), (.092, .075, .006), GREEN)


def _car_stations(slot, block):
    _box(block, "car_cabin", (.010, .009, .006), (-.003, 0, .016), BLUE)
    for i, (x, y) in enumerate(((-.011, -.012), (.011, -.012), (-.011, .012), (.011, .012))):
        _geom(block, f"wheel_{i}", "cylinder", (.006, .003), (x, y, -.006), DARK,
              euler=f"{pi / 2} 0 0")
    for name, x, y, color in (("painting", .09, -.06, ".96 .36 .09 1"), ("finish", .09, .036, GREEN)):
        _box(slot, name, (.034, .035, .001), (x, y, .001), color)
    _tray(slot, "blue_parking", .008, .105, .029, .031, .005, BLUE)
    _box(slot, "duster_handle", (.019, .003, .003), (.102, .096, .003), BROWN)
    _geom(slot, "duster_head", "ellipsoid", (.014, .009, .008), (.131, .096, .008), BEIGE)


def _side_banana(slot, name, x, y):
    for i, (dx, dy, angle) in enumerate(((-.015, .007, -.5), (0, 0, 0), (.015, .007, .5))):
        _geom(slot, f"{name}_{i}", "ellipsoid", (.011, .008, .008), (x + dx, y + dy, .008),
              YELLOW, euler=f"0 0 {angle}")


def decorate(xml: str, task: dict) -> str:
    """Add supported visual geometry without changing the arm or its joints."""
    preset = task.get("preset")
    if preset not in {
        "purple-cube-in-box", "blue-lego-in-cup", "plush-cube-on-bowl", "scoop-brown-snack",
        "press-button", "press-with-aluminum", "drawer-if-empty", "screwdriver-placement",
        "drawer-and-screwdriver", "grab-pooh", "sort-pills", "toy-car-stations", "teabag-cup",
        "bananas-plate", "bread-and-bananas", "bread-bananas-teabag", "refill-water", "yellow-beige-box",
    }:
        return xml
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    block = world.find("body[@name='block']")
    slot = world.find("body[@name='slot']")
    if slot is None:
        # Hold scenes omit the destination. The viewer also reads stationary
        # props from the slot body, so supply a fixed body with no joint.
        slot = ET.SubElement(world, "body", name="slot", pos=".24 0 0")

    if preset == "purple-cube-in-box":
        for i, (x, y, color) in enumerate(((.078, -.035, GREEN), (.098, .011, RED), (.074, .054, BLUE))):
            _box(slot, f"distractor_{i}", (.012, .012, .012), (x, y, .012), color)
    elif preset == "blue-lego-in-cup":
        _brick_cups(world, block, slot)
    elif preset == "plush-cube-on-bowl":
        for i, y in enumerate((-.005, .005)):
            _geom(block, f"plush_stitch_{i}", "sphere", (.0016,), (-.014, y, .003), BROWN)
    elif preset == "scoop-brown-snack":
        _snack_station(slot)
    elif preset == "press-button":
        button = block.find("geom[@name='object_0']")
        button.set("type", "cylinder")
        button.set("size", ".018 .014")
        button.set("rgba", RED)
        _geom(block, "button_collar", "cylinder", (.022, .003), (0, 0, -.010), DARK)
    elif preset == "press-with-aluminum":
        _button(slot, .040, .103)
        for i, y in enumerate((-.009, .009)):
            _box(block, f"aluminum_rail_{i}", (.020, .0015, .0015), (0, y, .015), SILVER)
    elif preset in {"drawer-if-empty", "drawer-and-screwdriver", "screwdriver-placement"}:
        if preset == "drawer-if-empty":
            _drawer(slot)
        else:
            _box(slot, "black_square", (.039, .039, .001), (.072, .115, .001), DARK)
            if preset == "drawer-and-screwdriver":
                _tray(slot, "drawer_tray", .16, -.075, .039, .040, .012, SILVER)
                _drawer(slot, .16, -.075)
                _box(slot, "blue_block", (.016, .012, .012), (.155, .009, .012), BLUE)
    elif preset == "grab-pooh":
        _box(slot, "dark_mat", (.13, .14, .001), (0, 0, -.001), DARK)
        _geom(block, "plush_head", "sphere", (.010,), (-.010, 0, .017), YELLOW)
        for i, y in enumerate((-.008, .008)):
            _geom(block, f"plush_ear_{i}", "sphere", (.004,), (-.010, y, .024), YELLOW)
            _geom(block, f"plush_eye_{i}", "sphere", (.0014,), (-.019, y / 2, .019), BROWN)
    elif preset == "sort-pills":
        _pills(slot, block)
    elif preset == "toy-car-stations":
        _car_stations(slot, block)
    elif preset == "teabag-cup":
        _box(block, "teabag_tag", (.006, .006, .001), (.021, 0, .007), WHITE)
    elif preset in {"bananas-plate", "bread-and-bananas", "bread-bananas-teabag"}:
        _side_banana(slot, "extra_banana", .103, -.057)
        if preset != "bananas-plate":
            _geom(slot, "bread", "ellipsoid", (.022, .015, .011), (.092, -.006, .011), BEIGE)
        if preset == "bread-bananas-teabag":
            _cup(slot, "tea_cup", .113, .057, .021, .032, WHITE)
            _box(slot, "teabag", (.012, .009, .002), (.072, .107, .002), BROWN)
    elif preset == "refill-water":
        block.find("geom[@name='object_0']").set("rgba", ".72 .87 .93 .38")
        _geom(block, "cup_rim", "cylinder", (.0135, .001), (0, 0, .015), ".82 .92 .97 .72")
        _box(slot, "dispenser_base", (.045, .037, .004), (.11, .065, .004), DARK)
        _box(slot, "dispenser_column", (.013, .033, .065), (.144, .065, .068), WHITE)
        _box(slot, "dispenser_top", (.033, .034, .010), (.124, .065, .123), WHITE)
        _geom(slot, "dispenser_nozzle", "cylinder", (.006, .009), (.104, .065, .107), SILVER)
    elif preset == "yellow-beige-box":
        for geom in slot.findall("geom"):
            geom.set("rgba", BEIGE)
    return ET.tostring(root, encoding="unicode")
