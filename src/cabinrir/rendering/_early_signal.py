"""Finite, band-limited digital impulse weights for one geometric path."""

from math import ceil

import numpy as np
from numpy.typing import NDArray

LATENCY_S = 0.015
OUTPUT_S = 0.080
PASSBAND_HZ = (400, 6000)
DESIGN_BAND_HZ = (200, 7000)
_LOW, _HIGH = DESIGN_BAND_HZ


def frequencies_hz() -> NDArray[np.float64]:
    """Evaluate materials only on the design interval, including the transition bands."""
    return np.arange(_LOW, _HIGH + 1, dtype=np.float64)


def _bandpass(rate: int) -> NDArray[np.float64]:
    radius = round(LATENCY_S * rate)
    t = np.arange(-radius, radius + 1) / rate
    window = np.kaiser(t.size, 8.6)

    def lowpass(cutoff: float) -> NDArray[np.float64]:
        taps = np.sinc(2 * cutoff * t) * window
        return taps / taps.sum()

    return lowpass(6500) - lowpass(300)


def synthesize(
    transfer: NDArray[np.complex128], delay_s: float, distance_m: float, sample_rate_hz: int
) -> NDArray[np.float64]:
    """Retain the complex gain and flight time already present in the path transfer."""
    f = frequencies_hz()
    if transfer.shape != f.shape or not np.isfinite(transfer).all():
        raise ValueError("expected a finite path transfer on the full frequency grid")
    taps = _bandpass(sample_rate_hz)
    result = np.zeros(round(OUTPUT_S * sample_rate_hz))
    start = ceil(delay_s * sample_rate_hz)
    if start < 0 or start + taps.size > result.size:
        raise ValueError("path and filter must fit in the 80 ms record")

    # Even Hz give a 500 ms synthesis period. Remove the integer delay before
    # inversion, then place the taps linearly at the first sample on or after arrival.
    nfft = sample_rate_hz // 2
    band = np.fft.rfft(taps, nfft)
    bins = slice(_LOW // 2, _HIGH // 2 + 1)
    advance = np.exp(2j * np.pi * f[::2] * (start / sample_rate_hz))
    spectrum = np.zeros_like(band)
    spectrum[bins] = band[bins] * transfer[::2] * advance
    result[start:] = np.fft.irfft(spectrum, nfft)[: result.size - start]

    # Include withheld odd Hz to detect time aliasing or excessive ringing.
    # Measure error relative to free-space gain so reflection nulls are safe.
    measured = np.fft.rfft(result, sample_rate_hz)
    lo, hi = PASSBAND_HZ
    keep = (lo <= f) & (f <= hi)
    target = transfer[keep] * np.exp(-2j * np.pi * LATENCY_S * f[keep])
    error = np.max(abs(measured[lo : hi + 1] - target))
    stop = max(np.max(abs(measured[: _LOW + 1])), np.max(abs(measured[_HIGH:])))
    if not 4 * np.pi * distance_m * max(error, stop) < 1e-4:
        raise ValueError("finite path response failed the passband or stopband check")
    return result
