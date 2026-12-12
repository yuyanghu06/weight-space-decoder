"""Production defaults for fitting one action projection per SO-101 task."""

import argparse
import json

PRODUCTION_EPISODES = 50
PILOT_EPISODES = 16
WRIST_VIEWS = 3
ACTIONS_PER_VIEW = 50
DRAWS = 8
BATCH_SIZE = 6
NOISE_SEED = 17
SHARED_LAYERS = 36
ACTION_ROWS = 6
ADAPTER_RANK = 16
POLICY_STEPS = 1
RIDGE = 1.0


def recipe(episodes=PRODUCTION_EPISODES, draws=DRAWS, batch_size=BATCH_SIZE, device="cuda"):
    """Describe the intended settings for a run in JSON-compatible form."""
    return {
        "accepted_episodes_per_task": episodes,
        "wrist_views_per_episode": WRIST_VIEWS,
        "actions_per_view": ACTIONS_PER_VIEW,
        "noise_draws_per_view": draws,
        "views_per_batch": batch_size,
        "noise_seed": NOISE_SEED,
        "policy_steps": POLICY_STEPS,
        "unchanged_adapter_layers": SHARED_LAYERS,
        "fitted_layer": "model.action_out_proj",
        "fitted_action_rows": ACTION_ROWS,
        "adapter_rank": ADAPTER_RANK,
        "fit_method": "direct ridge least-squares solve",
        "ridge": RIDGE,
        "demonstration_passes": 1,
        "device": device,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", default=PRODUCTION_EPISODES, type=int)
    parser.add_argument("--draws", default=DRAWS, type=int)
    parser.add_argument("--batch-size", default=BATCH_SIZE, type=int)
    parser.add_argument("--device", default="cuda", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    if min(args.episodes, args.draws, args.batch_size) < 1:
        parser.error("episode count, draws and batch size must be positive")
    print(json.dumps(recipe(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
