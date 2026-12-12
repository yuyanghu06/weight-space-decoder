"""Score final object behavior in the 150-action SO-101 simulations."""

from math import dist, isfinite

from .synthetic_scene import FRAMES


def _unit(value):
    if not isfinite(value):
        raise ValueError("Expected finite simulator measurements")
    return max(0.0, min(1.0, value))


def _placement_distance(position, goal, destination):
    if destination in {"box", "bin", "basket", "mat", "target"}:
        return max(abs(position[0] - goal[0]), abs(position[1] - goal[1]))
    return dist(position, goal)


def reward(task: dict, metrics: dict) -> float:
    """Give a strict success +1 and grade every failure from -1 to -0.1."""
    if metrics["frames"] != FRAMES:
        raise ValueError(f"Reward requires all {FRAMES} simulation actions")
    if metrics["success"]:
        return 1.0

    final, start = metrics["object_xyz_m"], metrics["start_xyz_m"]
    grasp = float(metrics["both_jaws_contact"])
    raised = grasp * _unit(metrics["peak_lift_m"] / 0.03)
    destination = task["destination"]
    if destination == "hold":
        # Reward the object staying up and near its pickup spot. Touching
        # both jaws or lifting briefly earns less than a sustained hold.
        above_start = grasp * _unit((final[2] - start[2]) / 0.03)
        near_start = _unit(1.0 - dist(final[:2], start[:2]) / 0.04)
        held = _unit(metrics["hold_seconds"] / 1.0)
        progress = 0.10 * grasp + 0.20 * raised + 0.25 * above_start * near_start + 0.45 * held
    else:
        # Compare final distance with the original travel distance, so a
        # stationary object starts at zero progress whatever the layout.
        goal = metrics["goal_xy_m"]
        initial_distance = _placement_distance(start[:2], goal, destination)
        final_distance = _placement_distance(final[:2], goal, destination)
        toward_goal = _unit(1.0 - final_distance / max(initial_distance, 1e-6))
        lifted = float(metrics["grasped_lift_3cm"])
        settled = _unit(metrics["settled_seconds"] / 0.30)
        # Sliding the object can make progress, but transporting it after a
        # measured grasp and lift earns more. Settling is measured by physics.
        transport = toward_goal * (0.40 + 0.60 * lifted)
        progress = 0.10 * grasp + 0.20 * raised + 0.50 * transport + 0.20 * settled

    return min(-0.1, -1.0 + 0.9 * _unit(progress))
