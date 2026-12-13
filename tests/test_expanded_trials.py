from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import pad

from weight_space_decoder.expanded_trials import _progress, evaluate, evaluate_pair
from weight_space_decoder.generated_movement import flat_size, flatten, shapes
from weight_space_decoder.movement_trials import trial
from weight_space_decoder.skill_eval import rollout
from weight_space_decoder.skill_scene import BEHAVIORS, SkillScene, family
from weight_space_decoder.skill_train import load_movements, save_movements
from weight_space_decoder.so101 import ASSETS, HOME
from weight_space_decoder.synthetic_scene import SyntheticScene


def fixed_path(actions):
    """Encode known commands into the two mean tensors of a first-view policy."""
    rows = []
    for segment in torch.as_tensor(actions, dtype=torch.float32).split(150):
        tensors = {k: torch.ones(s) if k.endswith("scale") else torch.zeros(s)
                   for k, s in shapes().items()}
        tensors["pickup.y_mean"] = segment[:62]
        tensors["transfer.mean"] = segment[62:].flatten()
        rows.append(flatten(tensors))
    return torch.stack(rows)


def upgrade(v1):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "policy.safetensors"
        save_movements(path, v1)
        loaded = load_movements(path)
    return pad(loaded, (0, flat_size(True) - flat_size()))


class LengthTests(unittest.TestCase):
    def test_length_mismatch_is_a_failure_without_silently_fixing_the_output(self):
        for task, count in [({}, 2), ({"behavior": "sort"}, 1), ({"behavior": "rotate"}, 2)]:
            result = evaluate(task, 7, torch.zeros(count, flat_size(True)))
            self.assertFalse(result["success"])
            self.assertTrue(result["length_mismatch"])
            self.assertEqual(result["frames"], 0)
            self.assertLess(result["reward"], 0)

    def test_pulling_rewards_contact_then_distance_and_measured_drag(self):
        start = dict(start_xy_m=[.1, 0], goal_xy_m=[0, 0], goal_distance_m=.1,
                     both_jaws_contact=False, gripped_slide_m=0., settled_seconds=0.)
        grasp = dict(start, both_jaws_contact=True)
        closer = dict(grasp, goal_distance_m=.05)
        dragged = dict(closer, gripped_slide_m=.05)
        scores = [_progress("pull", m) for m in (start, grasp, closer, dragged)]
        self.assertTrue(all(a < b for a, b in zip(scores, scores[1:])))


@unittest.skipUnless(find_spec("mujoco") and (ASSETS / "so101.xml").is_file(), "Needs MuJoCo arm assets")
class ExpandedTrialTests(unittest.TestCase):
    def test_original_trial_matches_saved_first_view_policy(self):
        task = dict(color="red", object="cube", table="plain", destination="hold", start_pan=0., pan=0.)
        with SyntheticScene(task, 41) as scene:
            policy = fixed_path(np.stack(list(scene.expert_targets())))
        original = trial(task, 41, policy[0])
        self.assertTrue(original["success"])
        self.assertEqual(evaluate(task, 41, upgrade(policy)), original)

    def test_replay_all_families_and_compare_to_idle_on_identical_starts(self):
        for name in BEHAVIORS:
            with self.subTest(behavior=name):
                module = family(name)
                task = module.tasks()[0]
                with module.Scene(task, 41) as scene:
                    original = fixed_path(scene.expert_targets())
                    policy = upgrade(original)
                    expected = rollout(scene, original)
                    expected.pop("seed")
                idle = upgrade(fixed_path(torch.tensor(HOME).repeat(len(policy) * 150, 1)))
                expert, control = evaluate_pair(task, 41, policy, idle)
                json.dumps([expert, control], allow_nan=False)
                self.assertTrue(expert["success"], expert)
                self.assertFalse(control["success"], control)
                self.assertGreater(expert["reward"], 0)
                self.assertLess(control["reward"], 0)
                self.assertEqual(expert["frames"], 150 * len(policy))
                self.assertEqual(expert["clipped"], 0)
                self.assertEqual({k: expert[k] for k in expected}, expected)

    def test_sort_observes_current_state_before_and_during_each_segment(self):
        task = family("sort").tasks()[0]
        idle = upgrade(fixed_path(torch.tensor(HOME).repeat(300, 1)))
        frames = []
        render = SkillScene.wrist_image

        def observe(sim):
            frames.append(sim.frames)
            return render(sim)

        with patch.object(SkillScene, "wrist_image", observe):
            first, second = evaluate_pair(task, 73, idle, idle)
        self.assertEqual(first, second)
        self.assertEqual(frames, [0, 88, 150, 238] * 2)
