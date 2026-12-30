"""Analytic path checks independent of geometry and the wave engine."""

from math import ceil
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.materials import Air, load_material_profile
from cabinrir.rendering._early_signal import frequencies_hz, synthesize

PROFILE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
AIR = Air(c0=343.2)


@pytest.fixture(params=[16000, 48000])
def rate(request: pytest.FixtureRequest) -> int:
    return request.param


def test_material_grid() -> None:
    f = frequencies_hz()
    assert f.dtype == np.float64
    np.testing.assert_array_equal(f, np.arange(200, 7001))


@pytest.mark.parametrize("delay", [0.000002, 0.0019374, 0.049123])
def test_direct_gain_and_fractional_arrival(rate: int, delay: float) -> None:
    distance = AIR.c0 * delay
    gain = 1 / (4 * np.pi * distance)
    transfer = gain * np.exp(-2j * np.pi * frequencies_hz() * delay)
    y = synthesize(transfer, delay, distance, rate)
    assert y.dtype == np.float64 and y.shape == (round(0.080 * rate),)
    assert not y[: ceil(rate * delay)].any()
    assert y.argmax() == round(rate * (delay + 0.015))

    # Include half-Hz bins absent from both synthesis and the internal check.
    f = np.fft.rfftfreq(2 * rate, 1 / rate)
    response = np.fft.rfft(y, 2 * rate) / gain
    error = abs(response - np.exp(-2j * np.pi * f * (delay + 0.015)))
    assert error[(400 <= f) & (f <= 6000)].max() < 6e-5
    assert error[(1200 <= f) & (f <= 1800)].max() < 6e-6
    assert abs(response[(f <= 200) | (f >= 7000)]).max() < 6e-5


@pytest.mark.parametrize("tag", ["seat_fabric", "seat_leather", "carpet"])
def test_oblique_reflection_phase(rate: int, tag: str) -> None:
    surface = load_material_profile(PROFILE).surfaces[tag]
    distance = 1.23
    delay = distance / AIR.c0
    f = frequencies_hz()
    reflection = surface.specular_gain(f, incidence_cosine=0.6, air=AIR)
    transfer = reflection * np.exp(-2j * np.pi * f * delay) / (4 * np.pi * distance)
    y = synthesize(transfer, delay, distance, rate)
    assert not y[: ceil(rate * delay)].any()
    check = np.arange(400.5, 6000, 1)
    z = surface.model.surface_impedance(check, air=AIR)
    expected = np.sqrt(1 - surface.scattering) * (z - AIR.z0 / 0.6) / (z + AIR.z0 / 0.6)
    expected *= np.exp(-2j * np.pi * check * (delay + 0.015))
    measured = np.fft.rfft(y, 2 * rate)[801:12000:2]
    np.testing.assert_allclose(4 * np.pi * distance * measured, expected, atol=6e-5, rtol=0)


def test_late_and_aliased_paths_fail_instead_of_wrapping(rate: int) -> None:
    f = frequencies_hz()
    with pytest.raises(ValueError, match="80 ms"):
        synthesize(np.exp(-2j * np.pi * f * 0.051), 0.051, 1.0, rate)
    delay = 1 / AIR.c0
    transfer = np.exp(-2j * np.pi * f * delay) / (4 * np.pi)
    # A hidden half-second delay is invisible at every even Hz.
    aliased = transfer * np.exp(-2j * np.pi * f * 0.5)
    with pytest.raises(ValueError, match="passband"):
        synthesize(aliased, delay, 1.0, rate)
    assert not synthesize(transfer * 0, delay, 1.0, rate).any()
