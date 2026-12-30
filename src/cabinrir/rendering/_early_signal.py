"""Finite, band-limited digital impulse weights for one geometric path."""

from math import ceil

import numpy as np
from numpy.typing import NDArray

LATENCY_S = 0.015
OUTPUT_S = 0.080
DESIGN_BAND_HZ = (200, 7000)


def passband_hz(design_band_hz: tuple[int, int]) -> tuple[int, int]:
    """Reserve both filter transitions and stay inside the original usable band."""
    if (
        not isinstance(design_band_hz, tuple)
        or len(design_band_hz) != 2
        or not all(type(hz) is int for hz in design_band_hz)
    ):
        raise ValueError("design_band_hz must be a pair of integer frequencies in Hz")
    low, high = design_band_hz
    if not DESIGN_BAND_HZ[0] <= low < high <= DESIGN_BAND_HZ[1]:
        raise ValueError("design_band_hz must increase within 200–7000 Hz")
    lo, hi = low + 200, min(high - 200, 6000)
    if lo >= hi:
        raise ValueError("design_band_hz leaves no passband after transitions below 6000 Hz")
    return lo, hi


def frequencies_hz(design_band_hz: tuple[int, int] = DESIGN_BAND_HZ) -> NDArray[np.float64]:
    """Evaluate materials only on the design interval, including the transition bands."""
    passband_hz(design_band_hz)
    low, high = design_band_hz
    return np.arange(low, high + 1, dtype=np.float64)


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
) -> NDArray[np.float64]:
    """Retain the complex gain and flight time already present in the path transfer."""
    f = frequencies_hz(design_band_hz)
    low, high = design_band_hz
    if transfer.shape != f.shape or not np.isfinite(transfer).all():
        raise ValueError("expected a finite path transfer on the full frequency grid")
    taps = _bandpass(sample_rate_hz, design_band_hz)
    result = np.zeros(round(OUTPUT_S * sample_rate_hz))
    start = ceil(delay_s * sample_rate_hz)
    if start < 0 or start + taps.size > result.size:
        raise ValueError("path and filter must fit in the 80 ms record")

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
    error = np.max(abs(measured[lo : hi + 1] - target))
    stop = max(np.max(abs(measured[: low + 1])), np.max(abs(measured[high:])))
    if not 4 * np.pi * distance_m * max(error, stop) < 1e-4:
        raise ValueError("finite path response failed the passband or stopband check")
    return result
