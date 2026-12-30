"""Coherent pressure references with known time origins and inter-microphone delays."""

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.solvers.crossover import combine_bands, crossover_filters, estimate_delay_samples

SETTINGS = {"sample_rate_hz": 16000, "crossover_hz": 2000}


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("fc", [1500, 2500, 4000])
def test_complementary_filters_and_full_linear_convolution(rate: int, fc: int) -> None:
    settings = {"sample_rate_hz": rate, "crossover_hz": fc}
    low, high = crossover_filters(**settings)
    n = np.arange(low.size) - low.size // 2
    assert low.ndim == 1 and low.size % 2 == 1
    for taps in (low, high):
        assert np.isrealobj(taps)
        np.testing.assert_allclose(taps, taps[::-1], rtol=0, atol=1e-14)
    np.testing.assert_allclose(low + high, n == 0, rtol=0, atol=1e-14)
    frequencies = np.array([0, fc / 2, fc, 1.5 * fc])
    response = np.exp(-2j * np.pi * np.outer(frequencies, n) / rate) @ low
    np.testing.assert_allclose(response, [1, 1, 0.5, 0], atol=1e-3)

    f = np.fft.rfftfreq(16384, 1 / rate)
    lo, hi = np.fft.rfft([low, high], 16384)
    assert np.max(np.abs(lo[f >= 1.2 * fc])) < 5e-5
    assert np.max(np.abs(hi[f <= 0.8 * fc])) < 5e-5
    np.testing.assert_allclose(np.abs(lo + hi), 1, rtol=0, atol=1e-12)

    # Identical first channel, separate branches at opposite record ends on the second.
    wave = np.zeros((1, 2, 2 * low.size))
    wave[0, 0, [0, -1]] = [0.5, -0.75]
    ray = wave.copy()
    wave[0, 1, 0] = ray[0, 1, -1] = 1
    result, latency = combine_bands(wave, ray, wave_delay_samples=0, **settings)
    assert latency == low.size // 2
    assert result.shape == (1, 2, wave.shape[-1] + low.size - 1)
    expected = np.zeros_like(result)
    expected[0, 0, latency : latency + wave.shape[-1]] = wave[0, 0]
    expected[0, 1, latency + n] = low
    expected[0, 1, latency + n + wave.shape[-1] - 1] = high
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("rate", "fc"), [(16000, 4000), (48000, 1500)])
@pytest.mark.parametrize("delay", [-11, -3.375, -0.5, 0.5, 2.25, 9])
def test_common_delay_and_reciprocal_order(rate: int, fc: int, delay: float) -> None:
    settings = {"sample_rate_hz": rate, "crossover_hz": fc}
    arrivals = np.array([[512, 520, 701], [880, 845, 967]])[..., None]
    offsets = np.arange(2048) - arrivals
    gains = np.array([1, -0.5, 0.25])[:, None]
    ray = gains * (offsets == 0)
    # Independent, long cosine-windowed ideal delays approximate the broadband references.
    t = offsets - delay
    wave = gains * np.sinc(t) * np.where(abs(t) < 384, np.cos(np.pi * t / 768) ** 4, 0)
    measured = estimate_delay_samples(wave[0, 0], ray[0, 0], **settings)
    assert measured == pytest.approx(delay, abs=1e-8)
    result, latency = combine_bands(wave, ray, wave_delay_samples=measured, **settings)
    expected = np.zeros_like(result)
    expected[..., latency : latency + ray.shape[-1]] = ray
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5)
    # Complex error detects a phase step even when the magnitude stays flat.
    assert np.max(np.abs(np.fft.rfft(result - expected))) < 2e-5
    reverse, other_latency = combine_bands(
        wave.swapaxes(0, 1), ray.swapaxes(0, 1), wave_delay_samples=measured, **settings
    )
    assert latency == other_latency
    np.testing.assert_allclose(result, reverse.swapaxes(0, 1), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("rate", "fc"), [(24000, 2000), (16000, 1499), (48000, 4001), (16000, np.nan)]
)
def test_invalid_filter_design(rate: int, fc: float) -> None:
    with pytest.raises(ValueError):
        crossover_filters(sample_rate_hz=rate, crossover_hz=fc)


def test_unreliable_references() -> None:
    ray = np.zeros(2048)
    ray[256] = 1
    tone = np.sin(2 * np.pi * np.arange(ray.size) / 8)
    echo = ray + 0.5 * np.roll(ray, 10)
    for wave in (ray[None, :], ray[:-1], -ray, 0 * ray, tone, echo, np.full_like(ray, np.nan)):
        with pytest.raises(ValueError):
            estimate_delay_samples(wave, ray, **SETTINGS)


def test_invalid_tensors_and_offsets() -> None:
    x = np.ones((2, 3, 128))
    for wave in (x[0], x[:, :1], x[..., :-1], x.astype(complex), np.full_like(x, np.inf)):
        with pytest.raises(ValueError):
            combine_bands(wave, x, wave_delay_samples=0, **SETTINGS)
    for offset in (128, -128, True, np.nan, np.inf):
        with pytest.raises(ValueError):
            combine_bands(x, x, wave_delay_samples=offset, **SETTINGS)


@pytest.mark.parametrize("amplitude", [1.0, 1e-315, 1e300])
def test_integer_estimate_uses_no_fractional_latency(amplitude: float) -> None:
    reference = np.zeros(256)
    reference[12] = amplitude
    delayed = np.roll(reference, 9)
    lag = estimate_delay_samples(delayed, reference, **SETTINGS)
    assert lag == 9
    _, latency = combine_bands(
        delayed[None, None, :], reference[None, None, :], wave_delay_samples=lag, **SETTINGS
    )
    assert latency == len(crossover_filters(**SETTINGS)[0]) // 2 + 9
