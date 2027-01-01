"""Finite, band-limited digital impulse weights for one geometric path."""

from math import ceil

import numpy as np
from numpy.typing import NDArray

from ..solvers.early_frequencies import DESIGN_BAND_HZ, frequencies_hz, passband_hz

LATENCY_S = 0.015
DEFAULT_PATH_DURATION_S = 0.080


def path_samples(path_duration_s: float, sample_rate_hz: int) -> int:
    """Extend the 80 ms record without reaching the 2 Hz grid's 500 ms period."""
    if (
        type(path_duration_s) not in (int, float)
        or not DEFAULT_PATH_DURATION_S <= path_duration_s < 0.5
    ):
        raise ValueError("path_duration_s must be at least 0.08 and below 0.5 seconds")
    samples = round(path_duration_s * sample_rate_hz)
    if samples >= sample_rate_hz // 2:
        raise ValueError("path_duration_s must round to less than the 500 ms synthesis period")
    return samples


def _bandpass(rate: int, design_band_hz: tuple[int, int] = DESIGN_BAND_HZ) -> NDArray[np.float64]:
    lo, hi = passband_hz(design_band_hz)
    low, high = design_band_hz
    radius = round(LATENCY_S * rate)
    t = np.arange(-radius, radius + 1) / rate
    window = np.kaiser(t.size, 8.6)

    def lowpass(cutoff: float) -> NDArray[np.float64]:
        taps = np.sinc(2 * cutoff * t) * window
        return taps / taps.sum()

    return lowpass((high + hi) / 2) - lowpass((low + lo) / 2)


def synthesize(
    transfer: NDArray[np.complex128],
    delay_s: float,
    distance_m: float,
    sample_rate_hz: int,
    design_band_hz: tuple[int, int] = DESIGN_BAND_HZ,
    *,
    path_duration_s: float = DEFAULT_PATH_DURATION_S,
) -> NDArray[np.float64]:
    """Retain the complex gain and flight time already present in the path transfer."""
    f = frequencies_hz(design_band_hz)
    low, high = design_band_hz
    if transfer.shape != f.shape or not np.isfinite(transfer).all():
        raise ValueError("expected a finite path transfer on the full frequency grid")
    taps = _bandpass(sample_rate_hz, design_band_hz)
    result = np.zeros(path_samples(path_duration_s, sample_rate_hz))
    start = ceil(delay_s * sample_rate_hz)
    if start < 0 or start + taps.size > result.size:
        raise ValueError(
            f"path and filter must fit in the {1000 * result.size / sample_rate_hz:g} ms record"
        )

    # Even Hz give a 500 ms synthesis period. Remove the integer delay before
    # inversion, then place the taps linearly at the first sample on or after arrival.
    nfft = sample_rate_hz // 2
    band = np.fft.rfft(taps, nfft)
    bins = slice((low + 1) // 2, high // 2 + 1)
    even = slice(low % 2, None, 2)
    advance = np.exp(2j * np.pi * f[even] * (start / sample_rate_hz))
    spectrum = np.zeros_like(band)
    spectrum[bins] = band[bins] * transfer[even] * advance
    result[start:] = np.fft.irfft(spectrum, nfft)[: result.size - start]

    # Include withheld odd Hz to detect time aliasing or excessive ringing.
    # Measure error relative to free-space gain so reflection nulls are safe.
    measured = np.fft.rfft(result, sample_rate_hz)
    lo, hi = passband_hz(design_band_hz)
    keep = (lo <= f) & (f <= hi)
    target = transfer[keep] * np.exp(-2j * np.pi * LATENCY_S * f[keep])
    error = abs(measured[lo : hi + 1] - target)
    lower, upper = abs(measured[: low + 1]), abs(measured[high:])
    scale = 4 * np.pi * distance_m
    limit = 1e-4
    if not scale * max(error.max(), lower.max(), upper.max()) < limit:
        peak = error.argmax()
        stop = lower.argmax() if lower.max() >= upper.max() else high + upper.argmax()
        raise ValueError(
            f"finite path response failed | passband error {scale * error[peak]:.6g} "
            f"at {lo + peak} Hz | stopband magnitude {scale * abs(measured[stop]):.6g} "
            f"at {stop} Hz | both must be < {limit:g} relative to free-space gain"
        )
    return result
