"""Synthetic checks for the isolated CPU spherical-wave diagnostic."""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu

SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_free_field.py"))


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("upper", [True, False])
def test_support_uses_every_corner_and_each_exterior_face(axis: int, upper: bool) -> None:
    shape = np.array([30, 32, 34])
    corners = np.tile(shape // 2, (4, 1))
    corners[:, axis] = [7, 5, 9, 8]
    if upper:
        corners[:, axis] = shape[axis] - 1 - corners[:, axis]
    ids = np.ravel_multi_index(corners.T, shape)
    check = SCRIPT["check_support"]
    # Nearest source and receiver corners are 4 and 7 links from the same face.
    check(shape, ids[:2], ids[2:], 11)
    with pytest.raises(ValueError, match="face"):
        check(shape, ids[:2], ids[2:], 12)
    corners[1, axis] = shape[axis] - 2 if upper else 1
    face_id = np.ravel_multi_index(corners[1], shape)
    with pytest.raises(ValueError, match="face"):
        check(shape, np.array([face_id]), ids[2:], 2)


def test_time_and_level_reference_on_two_exact_delays() -> None:
    time = np.arange(140) / 40_000
    x = SCRIPT["pulse"](time)
    assert x.sum() == pytest.approx(1)
    # At 343.2 m/s these delays are exactly 20 and 40 samples.
    r = np.array([0.1716, 0.3432])
    y = np.stack([np.roll(x, d) for d in (20, 40)]) / (4 * np.pi * r[:, None])
    compare = SCRIPT["compare"]
    ratio, change = compare(time, x, y, r)
    assert ratio.shape == (2, 113)
    np.testing.assert_allclose(ratio, 1, rtol=0, atol=1e-13)
    assert change == 0
    for corrupted in (y * 2, np.roll(y, 1, axis=1), y[::-1], -y):
        with pytest.raises(ValueError, match="level or phase"):
            compare(time, x, corrupted, r)
    with pytest.raises(ValueError, match="drive"):
        compare(time, np.zeros_like(x), y, r)
    y[0, -1] = 1e-4
    with pytest.raises(ValueError, match="window"):
        compare(time, x, y, r)
    with pytest.raises(ValueError, match="distances"):
        compare(time, x, y, -r)


def test_lossless_plateau_is_only_valid_in_free_space() -> None:
    work = np.array([0, 1, 3, 3, 3, 3])
    energy = work[:-1]
    loss = np.zeros_like(work)
    cpu.check_balance(energy, loss, work, 2)
    with pytest.raises(ValueError, match="decay"):
        cpu.check_energy(energy, loss, work, 2)
    with pytest.raises(ValueError, match="energy"):
        cpu.check_balance(energy + 1, loss, work, 2)
