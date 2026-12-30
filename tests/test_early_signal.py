"""Analytic path checks independent of geometry and the wave engine."""

from math import ceil
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.materials import Air, load_material_profile
from cabinrir.rendering._early_signal import frequencies_hz, passband_hz, synthesize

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


@pytest.mark.parametrize(
    "band, usable",
    [
        ((500, 4000), (700, 3800)),
        ((501, 3999), (701, 3799)),
        ((313, 1948), (513, 1748)),
        ((1000, 6751), (1200, 6000)),
    ],
)
def test_restricted_interval(rate: int, band: tuple[int, int], usable: tuple[int, int]) -> None:
    low, high = band
    assert passband_hz(band) == usable
    f = frequencies_hz(band)
    np.testing.assert_array_equal(f, np.arange(low, high + 1))
    delay = 1.17 / AIR.c0
    gain = 1 / (4 * np.pi * 1.17)
    transfer = gain * np.exp(-2j * np.pi * f * delay)
    y = synthesize(transfer, delay, 1.17, rate, band)
    assert not y[: ceil(rate * delay)].any()
    bins = np.fft.rfftfreq(2 * rate, 1 / rate)
    measured = np.fft.rfft(y, 2 * rate) / gain
    lo, hi = usable
    keep = (lo <= bins) & (bins <= hi)
    target = np.exp(-2j * np.pi * bins[keep] * (delay + 0.015))
    assert abs(measured[keep] - target).max() < 1e-4
    assert abs(measured[(bins <= low) | (bins >= high)]).max() < 1e-4

    # Synthesis must still use absolute even Hz when the first supplied Hz is odd.
    transfer[f % 2 == 1] *= -1
    with pytest.raises(ValueError, match="passband"):
        synthesize(transfer, delay, 1.17, rate, band)


@pytest.mark.parametrize(
    "band",
    [
        None,
        (),
        (500,),
        (500, 1000, 2000),
        (500.0, 1000),
        (True, 1000),
        (199, 2000),
        (500, 7001),
        (500, 500),
        (1200, 900),
        (500, 900),
        (5800, 7000),
    ],
)
def test_reject_invalid_design_band(band: object) -> None:
    with pytest.raises(ValueError, match="design_band_hz"):
        frequencies_hz(band)
