"""Check exported policy execution, including attempts shorter than the requested task."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from weight_space_decoder import probe_eval as probe
from weight_space_decoder.generated_movement import flat_size, unpack


def weights(n):
    flat = torch.zeros(n, flat_size(True))
    for name, value in unpack(flat).items():
        if name.endswith("scale"):
            value.fill_(1.)
    return flat


class ProbeEvalTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def test_one_prompt_no_scene_information_and_reload(self):
        model = Mock()
        output = weights(2)
        output[1, 2] = .25
        model.generate_texts.return_value = [(output, "place both")]
        task = dict(id="different", behavior="sort", capability_description="place both")
        row, = probe.export_cases(model, [("seen", "sort", task, (21, 22))], self.folder)
        model.generate_texts.assert_called_once_with(["place both"], include_descriptions=True)
        model.movement.generate.assert_not_called()
        with patch.object(probe, "execute", return_value=dict(success=True)) as run, \
             patch.object(probe, "reference", return_value=dict(success=False)):
            record = probe.replay((self.folder, row))
            self.assertEqual(len(record["trials"]), 2)
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                torch.testing.assert_close(call.args[2], output)
        (self.folder / row["policy"]["file"]).write_bytes(b"bad file")
        with self.assertRaisesRegex(ValueError, "hash"):
            probe.replay((self.folder, row))

    def test_partial_sequence_runs_in_one_scene_without_padding(self):
        sim = Mock(frames=0)
        sim.state = 1
        sim.wrist_image.side_effect = ["first", "second"]
        sim.metrics.return_value = {"success": False, "objects": [{"success": False}] * 3}
        def advance(world, flat, path, frames):
            self.assertIs(world, sim)
            world.frames += frames
            world.state += 1
            return 0
        with patch.object(probe, "scene") as factory, patch.object(probe, "plan") as plan, \
             patch.object(probe, "_replay", side_effect=advance):
            factory.return_value.return_value.__enter__.return_value = sim
            output = probe.execute(dict(behavior="sort_three"), 41, weights(2))
            self.assertEqual(factory.call_count, 1)
            self.assertEqual([c.args[1:] for c in plan.call_args_list], [(1, "first"), (2, "second")])
            self.assertEqual(sim.frames, 300)
            self.assertFalse(output["success"])
            self.assertEqual(len(output["steps"]), 2)

    def test_results_separate_successful_tasks_and_starts(self):
        rows = []
        for passes in (0, 2, 5):
            trials = [dict(generated=dict(success=i < passes, clipped=0), direct=dict(success=True),
                           reference=dict(success=True)) for i in range(5)]
            rows.append(dict(predicted="lift", task=dict(capability_description="lift"),
                             policy=dict(segments=1), trials=trials))
        stats = probe.summarize(rows)
        self.assertEqual((stats["successes"], stats["trials"]), (7, 15))
        self.assertEqual((stats["any_start"], stats["all_starts"]), (2, 1))
        self.assertEqual(stats["reference"], 15)


if __name__ == "__main__":
    unittest.main()
