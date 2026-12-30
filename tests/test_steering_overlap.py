"""Offline cancellation and continuity checks with analytical two-microphone arrays."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.solvers.crossover import combine_bands, crossover_filters


@pytest.fixture
def analysis(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _steering_overlap

    return _steering_overlap


def mix(a: np.ndarray, b: np.ndarray, rate: int) -> np.ndarray:
    return combine_bands(a, b, sample_rate_hz=rate, crossover_hz=1500, wave_delay_samples=0)[0]


@pytest.mark.parametrize("rate", [16000, 48000])
def test_common_gain_and_phase_do_not_turn_steering(analysis: ModuleType, rate: int) -> None:
    # An echo colors both mics equally. Only their 4 ms relative delay affects the angle.
    lag = rate // 250
    echo = rate // 100
    x = np.zeros((2, 2, rate // 50))
    for i, delay in enumerate([0, lag]):
        x[i, 0, [3, 3 + echo]] = [1, 0.5]
        x[i, 1, [3 + delay, 3 + delay + echo]] = [1, 0.5]
    channel, array, step, angle, _ = analysis.overlap(x, x, mix(x, x, rate), rate)
    power = 1.25 + np.cos(2 * np.pi * np.arange(1200, 1801) * echo / rate)
    # The filters sum to a delay, but their small sidelobes can have opposite signs.
    low, high = crossover_filters(sample_rate_hz=rate, crossover_hz=1500)
    envelope = abs(np.fft.rfft(low, rate)) + abs(np.fft.rfft(high, rate))
    assert channel == pytest.approx(-20 * np.log10(envelope[1200:1801].max()), abs=1e-11)
    assert array == pytest.approx(channel, abs=1e-11)
    assert step == pytest.approx(np.max(abs(np.diff(10 * np.log10(power)))), abs=1e-11)
    assert angle == pytest.approx(180 * lag / rate, abs=1e-10)


def test_opposite_polarity_cancels_one_microphone(analysis: ModuleType) -> None:
    # At the nearest equal-weight bin the second channel nearly vanishes.
    rate = 16000
    a = np.ones((1, 2, 1))
    b = np.array([[[1.0], [-1.0]]])
    channel, array, _, _, worst = analysis.overlap(a, b, mix(a, b, rate), rate)
    assert worst == "S1 M2 1500 Hz"
    low, high = crossover_filters(sample_rate_hz=rate, crossover_hz=1500)
    phase = np.exp(-2j * np.pi * 1500 * np.arange(low.size) / rate)
    residual = abs((low - high) @ phase)
    assert channel == pytest.approx(20 * np.log10(residual), abs=1e-7)
    assert array == pytest.approx(10 * np.log10((1 + residual**2) / 2), abs=1e-10)


def test_missing_path_and_invalid_records(analysis: ModuleType) -> None:
    rate = 16000
    a = np.array([[[1.0], [2.0]]])
    b = np.zeros_like(a)
    y = mix(a, b, rate)
    channel, array, _, angle, _ = analysis.overlap(a, b, y, rate)
    assert (channel, array, angle) == pytest.approx((0, 0, 0), abs=1e-12)
    for wave, early, out, clock in [
        (a, b, y, 24000),
        (a.astype(complex), b, y, rate),
        (a[:, 0], b[:, 0], y, rate),
        (a, b[:, :1], y, rate),
        (a, b, y[..., :-1], rate),
        (a, b, np.roll(y, 1, axis=-1), rate),
        (a, b, y[:, ::-1], rate),
        (a, b, y * np.nan, rate),
        (b, b, y * 0, rate),
    ]:
        with pytest.raises(ValueError):
            analysis.overlap(wave, early, out, clock)


def test_exact_cancellation_is_undefined(analysis: ModuleType) -> None:
    # L * H + H * (−L) vanishes even though both component signals are nonzero.
    low, high = crossover_filters(sample_rate_hz=16000, crossover_hz=1500)
    a, b = high[None, None], -low[None, None]
    with pytest.raises(ValueError, match="undefined"):
        analysis.overlap(a, b, mix(a, b, 16000), 16000)
