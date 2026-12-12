"""Check the fit recipe against the saved adapter and collection shapes."""

from inspect import signature
import unittest

from weight_space_decoder import synthetic_baseline as baseline
from weight_space_decoder import synthetic_collect, synthetic_fit, synthetic_scene


class BaselineTests(unittest.TestCase):
    def test_production_recipe_matches_collection_and_adapter(self):
        recipe = baseline.recipe()
        schema = synthetic_fit.smolvla_schema(recipe["adapter_rank"], full=True)
        head = schema.layers[-1]
        self.assertEqual(recipe["fitted_layer"], head.name)
        self.assertEqual(recipe["fitted_layer"], synthetic_fit.HEAD)
        self.assertEqual(recipe["unchanged_adapter_layers"], len(schema.layers) - 1)
        self.assertEqual(recipe["fitted_action_rows"], synthetic_fit.empty_stats()["cross"].shape[1])
        self.assertEqual(recipe["wrist_views_per_episode"], len(synthetic_scene.WRIST_FRAMES))
        self.assertEqual(
            recipe["wrist_views_per_episode"] * recipe["actions_per_view"],
            synthetic_scene.FRAMES,
        )
        self.assertEqual(
            recipe["accepted_episodes_per_task"],
            signature(synthetic_collect.collect).parameters["episodes"].default,
        )
        self.assertEqual(
            (recipe["accepted_episodes_per_task"], recipe["noise_draws_per_view"],
             recipe["views_per_batch"], recipe["noise_seed"], recipe["policy_steps"],
             recipe["ridge"], recipe["demonstration_passes"]),
            (50, 8, 6, 17, 1, 1.0, 1),
        )

    def test_recipe_overrides_only_requested_run_settings(self):
        self.assertEqual(
            baseline.recipe(episodes=baseline.PILOT_EPISODES, draws=4, batch_size=3, device="cpu"),
            dict(baseline.recipe(), accepted_episodes_per_task=16, noise_draws_per_view=4,
                 views_per_batch=3, device="cpu"),
        )


if __name__ == "__main__":
    unittest.main()
