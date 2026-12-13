"""Read loose objects and box rims from the sorting camera's RGB pixels."""

import numpy as np


def _bounds(mask):
    """Find connected regions in top-to-bottom order, visiting whole pixel runs."""
    y, x = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    rows = {}
    for row, left, right in zip(y[::2].tolist(), x[::2].tolist(), x[1::2].tolist()):
        rows.setdefault(row, set()).add((left, right))

    for top, segments in rows.items():
        while segments:
            left, right = segments.pop()
            bottom = top
            pending = [(top, left, right)]
            while pending:
                row, start, stop = pending.pop()
                for neighbor in (row - 1, row + 1):
                    for a, b in tuple(rows.get(neighbor, ())):
                        # Include diagonal neighbors at the corners of rotated blocks.
                        if a <= stop and b >= start:
                            rows[neighbor].remove((a, b))
                            pending.append((neighbor, a, b))
                            left, right = min(left, a), max(right, b)
                            bottom = max(bottom, neighbor)
            yield left, top, right, bottom + 1


def detect(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return loose items and all boxes as [x meters, y meters, R, G, B] rows.

    The overhead camera returns uint8 RGB over 56 cm centered at (0.16, 0).
    Colors are relative to their brightest channel to remove exposure changes.
    """
    scale = 0.56 / image.shape[0]
    r, g, b = image.transpose(2, 0, 1)
    # A gray table contributes very little to the channel spread, even in shadow.
    spread = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    items, boxes, rims = [], [], []
    for left, top, right, bottom in _bounds(spread > 30):
        width = min(right - left, bottom - top) * scale
        if width < 0.012:
            continue
        u, v = (left + right) / 2, (top + bottom) / 2
        # Each connected rim starts above anything inside it.
        if any(x0 < u < x1 and y0 < v < y1 for x0, y0, x1, y1 in rims):
            continue
        patch = image[top:bottom, left:right]
        strength = spread[top:bottom, left:right].copy()
        # Rims span at least 80 mm, even a rotated block spans less than 50 mm.
        if width > 0.06:
            rims.append((left, top, right, bottom))
            strength[2:-2, 2:-2] = 0
            # Correct the midpoint for unequal pixel coverage at opposite edges.
            u += (strength[:, -1].mean() - strength[:, 0].mean()) / (2.0 * strength.max())
            v += (strength[-1].mean() - strength[0].mean()) / (2.0 * strength.max())
            output = boxes
        else:
            # Edge pixels blend object and table. Weight by colored coverage to
            # estimate the center to a fraction of a pixel at arbitrary yaw.
            rows, cols = np.nonzero(strength > 30)
            weights = strength[rows, cols].astype(float)
            u = left + 0.5 + (cols @ weights) / weights.sum()
            v = top + 0.5 + (rows @ weights) / weights.sum()
            output = items
        rgb = patch[strength >= 0.9 * strength.max()].mean(axis=0)
        output.append(
            [0.16 + (u - image.shape[1] / 2) * scale, (image.shape[0] / 2 - v) * scale, *(rgb / rgb.max())]
        )

    return (
        np.asarray(items, dtype=np.float32).reshape(-1, 5),
        np.asarray(boxes, dtype=np.float32).reshape(-1, 5),
    )
