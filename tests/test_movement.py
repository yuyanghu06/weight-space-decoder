"""The desktop movement download is independently runnable without trained test fixtures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from weight_space_decoder import movement
from weight_space_decoder.grasp_camera import camera_inputs
from weight_space_decoder.grasp_pickup import Pickup
from weight_space_decoder.grasp_table import saturation_filter
from weight_space_decoder.grasp_transfer import predict


class MovementTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bundle = self.root / "movement.safetensors"
        self.saved = self.root / "chosen.safetensors"
        self.state = np.array([.1, .2, -.15, .31, -.2, .45])
        self.image = np.full((256, 256, 3), [120, 145, 170], dtype=np.uint8)
        self.image[53:66, 30:41] = [225, 18, 90]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            self.pickup = Pickup(62)
            self.pickup.basis.normal_(std=.01)
            self.models = {}
            self.weights = {f"pickup.{k}": v for k, v in self.pickup.state_dict().items()}
            for direction, name in movement.DIRECTIONS.items():
                model = dict(center=torch.zeros(10).double(), scale=torch.ones(10).double(),
                             mean=torch.full((528,), direction * .5, dtype=torch.double),
                             coefficients=torch.randn(528, 10, dtype=torch.double).T)
                self.models[direction] = model
                self.weights.update({f"transfer.{name}.{k}": v.contiguous() for k, v in model.items()})
            self.weights.update({
                "aim.center": torch.zeros(775, dtype=torch.double),
                "aim.scale": torch.ones(775, dtype=torch.double),
                "aim.intercept": torch.tensor(.11, dtype=torch.double),
                "aim.coefficients": torch.zeros(775, dtype=torch.double),
            })
            self.weights["aim.coefficients"][6] = .01
            self.weights["aim.coefficients"][-1] = .03
        self.write_bundle()

    def write_bundle(self, **changes):
        schema = dict(movement._BUNDLE, **changes)
        save_file(self.weights, self.bundle, metadata={"movement": json.dumps(schema)})

    @torch.no_grad()
    def test_saved_policy_alone_reproduces_the_chosen_movement(self):
        self.assertEqual(movement.validate_bundle(self.bundle)["directions"], [-1, 0, 1])
        paths = {}
        for direction in (-1, 0, 1):
            paths[direction] = self.root / f"{direction}.safetensors"
            movement.export_movement(self.bundle, paths[direction], direction)
        self.bundle.unlink()
        prefix = self.pickup(camera_inputs(self.state[None], saturation_filter(self.image)[None])).double()
        for direction, file in paths.items():
            with self.subTest(direction=direction):
                model = movement.load_movement(file)
                self.assertEqual(model.direction, direction)
                self.assertFalse(model.late)
                self.assertEqual(movement.validate_movement(file), model.metadata)
                self.assertEqual(set(load_file(file)), {
                    k for k in self.weights if k.startswith(("pickup.", f"transfer.{movement.DIRECTIONS[direction]}."))
                })
                tail = predict(self.models, prefix, torch.tensor([float(direction)]))
                result = model.plan(self.state, self.image)
                np.testing.assert_array_equal(result, torch.cat([prefix, tail], dim=1)[0].numpy())
                np.testing.assert_array_equal(model.adjust(result, self.state, self.image), result)

    def test_late_correction_only_affects_remaining_pan_in_placement(self):
        path = np.zeros((150, 6))
        for direction in (-1, 0, 1):
            with self.subTest(direction=direction):
                file = self.root / f"{direction}.safetensors"
                metadata = movement.export_movement(self.bundle, file, direction, late=True)
                model = movement.load_movement(file)
                self.assertIs(metadata["late"], direction != 0)
                self.assertEqual("aim.center" in load_file(file), direction != 0)
                result = model.adjust(path, self.state, self.image)
                self.assertFalse(path.any())
                self.assertFalse(result[:89].any())
                self.assertFalse(result[:, 1:].any())
                delta = .11 + direction * .01 + .03 * 170 / 255 if direction else 0.
                np.testing.assert_allclose(result[88:101, 0], np.linspace(0, delta, 13))
                np.testing.assert_allclose(result[101:, 0], delta)

    def test_bundle_and_single_direction_files_are_distinct(self):
        with self.assertRaises(ValueError):
            movement.load_movement(self.bundle)
        for bad in [2, True, "left"]:
            with self.assertRaises(ValueError):
                movement.export_movement(self.bundle, self.saved, bad)
        movement.export_movement(self.bundle, self.saved, 0)
        with self.assertRaises(ValueError):
            movement.validate_bundle(self.saved)
        with self.assertRaises(FileExistsError):
            movement.export_movement(self.bundle, self.saved, 1)
        self.assertEqual(movement.load_movement(self.saved).direction, 0)

    def test_rejects_wrong_joint_order_shape_and_invalid_values(self):
        self.write_bundle(joints=list(reversed(movement.JOINTS)))
        with self.assertRaisesRegex(ValueError, "metadata"):
            movement.validate_bundle(self.bundle)
        name = "transfer.right.scale"
        for value in [torch.ones(9).double(), torch.ones(10), torch.zeros(10).double(),
                      torch.full((10,), float("nan"), dtype=torch.double)]:
            self.weights[name] = value
            self.write_bundle()
            with self.assertRaisesRegex(ValueError, name):
                movement.validate_bundle(self.bundle)
        del self.weights[name]
        self.write_bundle()
        with self.assertRaisesRegex(ValueError, "Missing"):
            movement.validate_bundle(self.bundle)

    def test_rejects_invalid_wrist_and_angle_inputs(self):
        movement.export_movement(self.bundle, self.saved, -1, late=True)
        model = movement.load_movement(self.saved)
        with self.assertRaisesRegex(ValueError, "wrist"):
            model.plan(self.state, self.image.astype(float))
        with self.assertRaisesRegex(ValueError, "angles"):
            model.plan(np.full(6, np.nan), self.image)
        with self.assertRaisesRegex(ValueError, "plan"):
            model.adjust(np.zeros((62, 6)), self.state, self.image)
