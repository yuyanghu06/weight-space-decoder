"""Check optional reinforcement tuning in the convergence command."""

from pathlib import Path
import unittest
from unittest.mock import patch

from weight_space_decoder import multilayer_convergence as convergence


class ReinforcementTuningTests(unittest.TestCase):
    def run_stage(self, stage, **options):
        return convergence.run(
            stage, Path("accepted.jsonl"), Path("source"), Path("output"),
            Path("profile.json"), "cpu", Path("scratch"), **options,
        )

    def test_default_does_not_override_reinforcement_settings(self):
        with patch.object(convergence, "Validation"), patch.object(convergence, "reinforce") as reinforce:
            summary = self.run_stage("reinforced")
        self.assertNotIn("sigma", reinforce.call_args.kwargs)
        self.assertNotIn("lr", reinforce.call_args.kwargs)
        self.assertNotIn("exploration_scale", summary)
        self.assertNotIn("reinforcement_lr", summary)

    def test_explicit_overrides_are_forwarded_and_recorded(self):
        cases = (
            ({"exploration_scale": 0.2}, {"sigma": 0.2}),
            ({"reinforcement_lr": 0.0003}, {"lr": 0.0003}),
            ({"exploration_scale": 0.2, "reinforcement_lr": 0.0003}, {"sigma": 0.2, "lr": 0.0003}),
        )
        for requested, expected in cases:
            with (
                self.subTest(requested=requested),
                patch.object(convergence, "Validation"),
                patch.object(convergence, "reinforce") as reinforce,
            ):
                summary = self.run_stage("reinforced", **requested)
                forwarded = reinforce.call_args.kwargs
                self.assertEqual({key: forwarded[key] for key in ("sigma", "lr") if key in forwarded}, expected)
                self.assertEqual({key: summary[key] for key in requested}, requested)
                self.assertEqual(forwarded["starts"], 2)
                self.assertIsNone(forwarded["steps"])
                self.assertNotIn("seed", forwarded)

    def test_rejects_supervised_and_invalid_values_before_setup(self):
        with patch.object(convergence, "Validation") as validation:
            for flag in ("exploration_scale", "reinforcement_lr"):
                with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "only for reinforcement"):
                    self.run_stage("supervised", **{flag: 0.3})
                for invalid in (0, -0.3, float("nan"), float("inf")):
                    with (
                        self.subTest(flag=flag, invalid=invalid),
                        self.assertRaisesRegex(ValueError, "finite and positive"),
                    ):
                        self.run_stage("reinforced", **{flag: invalid})
            validation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
