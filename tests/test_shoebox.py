"""Analytic checks on the rectangular image-source beamforming reference."""

import runpy
from itertools import product
from pathlib import Path

import pytest

pytest.importorskip("pyroomacoustics", minversion="0.11.1")
import numpy as np

pytestmark = pytest.mark.solvers_cpu

SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/_shoebox.py"))
steering = SCRIPT["steering"]
impulses = SCRIPT["impulses"]
LENGTHS = np.array([3.32, 1.60, 1.42])
SOURCES = np.array([[1.027, -0.433, 0.976], [2.64, 0.264, 1.122]])
MICS = np.array([[0.65, -0.31, 1.21], [1.7, 0, 1.18], [2.73, 0.399, 1.23]])
HZ = np.array([4000, 0, 500, 1430, 1430])


def test_steering_matches_unfolded_cells() -> None:
    speed = 341.75
    direct, total = steering(LENGTHS, SOURCES, MICS, HZ, speed)
    assert direct.shape == total.shape == (2, 3, len(HZ))
    assert direct.dtype == total.dtype == np.complex128

    # In the infinite tiling, each odd-indexed cell reverses that coordinate.
    origin = np.array([0, -LENGTHS[1] / 2, 0])
    local = SOURCES - origin
    expected = np.zeros_like(total)
    count = 0
    for index in product(range(-2, 3), repeat=3):
        order = sum(map(abs, index))
        if order > 2:
            continue
        count += 1
        cell = np.array(index)
        images = origin + cell * LENGTHS + np.where(cell % 2, LENGTHS - local, local)
        d = np.linalg.norm(images[:, None] - MICS, axis=-1)[..., None]
        green = np.exp(-2j * np.pi * HZ * d / speed) / (4 * np.pi * d)
        if order == 0:
            np.testing.assert_allclose(direct, green, rtol=0, atol=1e-13)
        expected += np.sqrt((1 - 0.3) * (1 - 0.2)) ** order * green
    assert count == 25
    # PRA stores reflection coordinates and pressure gains in single precision.
    np.testing.assert_allclose(total, expected, rtol=0, atol=4e-6)
    repeat = steering(LENGTHS, SOURCES, MICS, HZ, speed)
    np.testing.assert_array_equal(repeat, (direct, total))
    reverse = steering(LENGTHS, MICS, SOURCES, HZ, speed)
    np.testing.assert_allclose(reverse[1].transpose(1, 0, 2), total, rtol=0, atol=4e-6)


def test_impulses_match_steering_with_common_latency() -> None:
    pytest.importorskip("h5py")
    speed = 341.75
    direct, total = impulses(LENGTHS, SOURCES, MICS, speed)
    assert direct.shape == total.shape == (2, 3, 1280)
    assert direct.dtype == total.dtype == np.float64
    flight = np.linalg.norm(SOURCES[:, None] - MICS, axis=-1) / speed
    np.testing.assert_array_equal(direct.argmax(axis=-1), np.rint((flight + 0.015) * 16000))
    before = np.arange(1280) < flight[..., None] * 16000
    assert not direct[before].any() and not total[before].any()

    hz = np.arange(400, 6001)
    # At DC the analytical pressure is the sum of the positive path gains.
    expected = steering(LENGTHS, SOURCES, MICS, np.r_[0, hz], speed)
    for samples, target in zip((direct, total), expected, strict=True):
        measured = np.fft.rfft(samples, 16000)[..., hz]
        error = measured - target[..., 1:] * np.exp(-2j * np.pi * hz * 0.015)
        assert np.all(abs(error) < 1e-4 * abs(target[..., :1]))

    reordered = impulses(LENGTHS, SOURCES[::-1], MICS[[2, 0, 1]], speed)
    np.testing.assert_array_equal(reordered, np.stack((direct, total))[:, ::-1, [2, 0, 1]])


def test_impulses_reject_reflections_outside_record() -> None:
    pytest.importorskip("h5py")
    with pytest.raises(ValueError, match="80 ms"):
        impulses(np.array([12.0, 1.60, 1.42]), SOURCES[:1], MICS[:1], 343.0)


@pytest.mark.parametrize(
    "field, value",
    [
        ("lengths", [1, 2]),
        ("lengths", [3, 0, 2]),
        ("sources", [[0, 0, 1]]),
        ("sources", [[1, -0.8, 1]]),
        ("microphones", [[1, 0.8, 1]]),
        ("microphones", [[1, 0, 1.43]]),
        ("microphones", [[1, 0, 1.42 - 1e-10]]),
        ("microphones", [[1, 0, np.nan]]),
        ("microphones", SOURCES[:1]),
        ("frequencies", []),
        ("frequencies", [-1]),
        ("frequencies", [8001]),
        ("frequencies", [500, True]),
        ("c0", 0),
        ("c0", np.inf),
        ("c0", True),
    ],
)
def test_reject_invalid_inputs(field: str, value: object) -> None:
    args = dict(lengths=LENGTHS, sources=SOURCES, microphones=MICS, frequencies=HZ, c0=343.0)
    args[field] = value
    with pytest.raises(ValueError):
        steering(**args)
