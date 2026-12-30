"""Check the transverse calculation against explicit three-dimensional FCC links."""

from __future__ import annotations

import runpy
from itertools import product
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/_fcc_floor.py"
reflected = runpy.run_path(str(SCRIPT))["reflected"]
SHAPE = (28, 30, 32)
FLOOR = 14
H = 0.02145


def corners(
    origin: tuple[int, int, int], fraction: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.array(list(product((0, 1), repeat=3)))
    ids = np.ravel_multi_index((origin + 2 * offsets).T, SHAPE)
    a = np.array(fraction)
    return ids, np.prod(np.where(offsets, a, 1 - a), axis=1)


def test_first_return_counts_blocked_links_and_pre_update_sampling() -> None:
    # After injection, one downward step, one changed center update and one upward
    # step give the first difference. Two paths reach the diagonal, one the axis.
    ids = np.stack([corners(p, (0, 0, 0))[0] for p in [(10, 11, 15), (11, 12, 15), (12, 11, 15)]])
    w = np.eye(1, 8)[0]
    c = 0.9
    x = np.array([1, 0, 0, 0, 0])
    args = (ids[0], w, ids[1:], np.stack([w, w]), x, H, c)
    y = reflected(SHAPE, FLOOR, *args)
    np.testing.assert_allclose(y[:, :4], 0, atol=1e-13)
    np.testing.assert_allclose(y[:, 4], c**2 / (2 * H) * (c**2 / 4) ** 2 * c**2 * np.array([2, 1]))
    with pytest.raises(ValueError, match="floor"):
        reflected(SHAPE, FLOOR + 2, *args)


def test_matches_direct_three_dimensional_updates() -> None:
    s, sw = corners((10, 12, 16), (0.25, 0.7, 0.6))
    r1, w1 = corners((10, 12, 20), (0.45, 0.5, 0.1))
    r2, w2 = corners((15, 13, 16), (0.3, 0.9, 0.75))
    r, rw = np.stack([r1, r2]), np.stack([w1, w2])
    c = 0.999
    x = np.zeros(17)
    x[:3] = [0.8, -0.2, 0.5]

    def direct(wall: bool) -> np.ndarray:
        # Across any periodic seam the shortest corner-to-corner path exceeds 17 steps.
        u = np.zeros(SHAPE)
        old = np.zeros_like(u)
        y = np.empty((2, len(x)))
        for n, value in enumerate(x):
            y[:, n] = np.sum(u.ravel()[r] * rw, axis=1)
            laplacian = np.zeros_like(u)
            for step in product((-1, 0, 1), repeat=3):
                if sum(abs(d) for d in step) != 2:
                    continue
                difference = np.roll(u, step, axis=(0, 1, 2)) - u
                if wall and step[2]:
                    difference[:, :, FLOOR - (step[2] < 0)] = 0
                laplacian += difference
            old, u = u, 2 * u - old + c**2 / 4 * laplacian
            u.ravel()[s] += c**2 / (2 * H) * value * sw
        return y

    result = reflected(SHAPE, FLOOR, s, sw, r, rw, x, H, c)
    np.testing.assert_allclose(result, direct(True) - direct(False), atol=1e-13, rtol=0)
