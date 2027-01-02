"""Offline clock, bandwidth and free-field scaling checks without an FDTD engine."""

from math import ceil

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.solvers import _wave_signal as wave


@pytest.fixture(params=[8, 10, 12])
def ppw(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture(params=["cartesian", "fcc"])
def dt(request: pytest.FixtureRequest, ppw: int) -> float:
    courant = 0.999 if request.param == "fcc" else 0.999 / np.sqrt(3)
    return courant / (2000 * ppw)


@pytest.mark.parametrize("design", [(200, 2000), (500, 2000), (500, 901), (360, 1470)])
def test_drive_is_flat_and_delayed_inside_the_fitted_band(
    dt: float, design: tuple[int, int]
) -> None:
    low, high = design
    drive = wave.drive(dt, design_band_hz=design)
    if design == (200, 2000):
        np.testing.assert_array_equal(drive, wave.drive(dt))
    assert drive.dtype == np.float64 and drive.shape == (ceil(0.030 / dt),)
    assert abs(drive.sum()) < 1e-15
    nfft = 131072
    f = np.fft.rfftfreq(nfft, dt)
    response = np.fft.rfft(drive, nfft)
    band = (f >= low + 200) & (f <= high - 200)
    ideal = np.exp(-2j * np.pi * f[band] * 0.015)
    assert np.max(abs(response[band] - ideal)) < 6e-5
    assert np.max(abs(response[(f <= low) | (f >= high)])) < 6e-5


@pytest.mark.parametrize("design", [(200, 2000), (500, 2000)])
@pytest.mark.parametrize("rate", [16000, 48000])
def test_fractional_arrivals_and_free_field_gain(
    dt: float, rate: int, design: tuple[int, int]
) -> None:
    # Each synthetic path delays the native drive by an integer number of ticks.
    # The output delay is generally fractional. Compare complex gain without fitting.
    offsets = np.array([[11, 20, 39], [23, 14, 37]])
    distance = 343.2 * dt * offsets
    gain = 1 / (4 * np.pi * distance)
    native = np.zeros((2, 3, ceil(0.0815 / dt)))
    drive = wave.drive(dt, design_band_hz=design)
    for path in np.ndindex(offsets.shape):
        start = offsets[path]
        native[path][start : start + drive.size] = gain[path] * drive
    result = wave.resample(native, dt, rate)
    assert result.dtype == np.float64 and result.shape == (2, 3, round(0.080 * rate))
    f = np.fft.rfftfreq(result.shape[-1], 1 / rate)
    band = (f >= design[0] + 200) & (f <= design[1] - 200)
    delay = 0.015 + distance / 343.2
    ideal = np.exp(-2j * np.pi * delay[..., None] * f[band])
    actual = np.fft.rfft(result)[..., band] / gain[..., None]
    assert np.max(abs(actual - ideal)) < 1e-4


@pytest.mark.parametrize("rate", [16000, 48000])
def test_alias_rejection_and_record_edges(dt: float, rate: int) -> None:
    t = np.arange(ceil(0.0815 / dt)) * dt
    native = np.zeros((1, 4, t.size))
    native[0, 0, 0] = 1
    native[0, 1] = 1
    native[0, 2, t >= 0.080] = 1
    # On faster grids 14.5 kHz would fold to 1.5 kHz at 16 kHz output.
    native[0, 3] = np.cos(2 * np.pi * min(14500, 0.45 / dt) * t)
    with pytest.raises(ValueError, match="lookahead"):
        wave.resample(native[..., :-1], dt, rate)
    impulse, constant, tail, stop = wave.resample(native, dt, rate)[0] * (rate * dt)
    margin = round(0.0015 * rate)
    assert impulse[0] == pytest.approx(8000 * dt, rel=5e-5)
    assert not np.any(impulse[margin + 1 :])
    np.testing.assert_allclose(constant[margin:], 1, atol=1e-14, rtol=0)
    assert not np.any(tail[:-margin]) and np.any(tail[-margin:])
    assert np.max(abs(stop[margin:])) < 4e-5


@pytest.mark.parametrize("rate", [16000, 48000])
def test_alignment_across_lowest_crossover(dt: float, rate: int) -> None:
    from cabinrir.solvers.crossover import combine_bands, estimate_delay_samples

    native = np.zeros((1, 1, ceil(0.0815 / dt)))
    taps = wave.drive(dt)
    native[0, 0, : taps.size] = taps
    low = wave.resample(native, dt, rate)
    high = np.zeros_like(low)
    high[0, 0, 0] = 1
    settings = dict(sample_rate_hz=rate, crossover_hz=1500)
    delay = estimate_delay_samples(low[0, 0], high[0, 0], **settings)
    assert delay == pytest.approx(0.015 * rate, abs=0.001)
    # Use the known emission lag. This synthetic pair has no physical path delay.
    total, latency = combine_bands(low, high, wave_delay_samples=0.015 * rate, **settings)
    f = np.fft.rfftfreq(total.shape[-1], 1 / rate)
    overlap = (1200 <= f) & (f <= 1800)
    ideal = np.exp(-2j * np.pi * latency / rate * f[overlap])
    assert np.max(abs(np.fft.rfft(total[0, 0])[overlap] - ideal)) < 1e-4
