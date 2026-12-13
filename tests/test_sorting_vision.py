"""Use RGB fixtures with known pixel boundaries, independent of MuJoCo state."""

import unittest

import numpy as np

from weight_space_decoder.sorting_vision import detect


def _table():
    rows, cols = np.indices((384, 384))
    gray = 80 + 60 * ((rows // 24 + cols // 24) % 2)
    return np.repeat(gray[:, :, None], 3, axis=2).astype(np.uint8)


def _rim(image, u, v, color):
    image[v - 30:v + 30, u - 30:u + 30] = color
    image[v - 28:v + 28, u - 28:u + 28] = 195


class SortingVisionTests(unittest.TestCase):
    def test_blended_edges_and_exposure(self):
        image = _table()
        # Shift both the rim and cube right by 1/4 pixel over a gray background.
        _rim(image, 96, 288, (160, 32, 16))
        image[258:318, 66] = (140, 44, 32)
        image[258:318, 126] = (100, 68, 64)
        image[134:154, 231:250] = (200, 40, 20)
        image[134:154, 230] = (170, 50, 35)
        image[134:154, 250] = (110, 70, 65)
        items, boxes = detect(image)
        np.testing.assert_allclose(items, [[.16 + 48.25 * .56 / 384, .07, 1., .2, .1]], atol=1e-6)
        np.testing.assert_allclose(boxes, [[.02 + .25 * .56 / 384, -.14, 1., .2, .1]], atol=1e-6)

    def test_visible_puck_and_rotated_block(self):
        image = _table()
        y, x = np.indices((384, 384)) + .5
        image[(x - 240)**2 + (y - 144)**2 < 100] = (20, 200, 40)
        dx, dy = x - 240, y - 240
        image[(abs(.8 * dx + .6 * dy) < 9) & (abs(.8 * dy - .6 * dx) < 12)] = (200, 20, 40)
        items, boxes = detect(image)
        np.testing.assert_allclose(items, [[.23, .07, .1, 1., .2], [.23, -.07, 1., .1, .2]], atol=1e-6)
        self.assertEqual(boxes.shape, (0, 5))

    def test_occupied_boxes_keep_their_rim_colors(self):
        image = _table()
        _rim(image, 96, 96, (100, 10, 20))
        _rim(image, 96, 288, (20, 40, 200))
        image[86:106, 68:88] = (20, 40, 200)  # Wrong color, touching the rim.
        image[182:202, 230:250] = (200, 20, 40)
        items, boxes = detect(image)
        np.testing.assert_allclose(items, [[.23, 0., 1., .1, .2]], atol=1e-6)
        np.testing.assert_allclose(boxes, [[.02, .14, 1., .1, .2], [.02, -.14, .1, .2, 1.]], atol=1e-6)

        image[182:202, 230:250] = 120
        image[278:298, 86:106] = (200, 20, 40)
        remaining, occupied = detect(image)
        self.assertEqual(remaining.shape, (0, 5))
        np.testing.assert_array_equal(occupied, boxes)
