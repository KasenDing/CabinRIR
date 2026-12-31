"""Band-limited excitation and clock conversion for PFFDTD point responses."""

from math import ceil

import numpy as np
from numpy.typing import NDArray

LATENCY_S = 0.015
DRIVE_S = 2 * LATENCY_S
PASSBAND_HZ = (400, 1800)
OUTPUT_S = 0.080
LOOKAHEAD_S = 0.0015

Samples = NDArray[np.float64]


def _lowpass(t: Samples, cutoff_hz: float, radius_s: float) -> Samples:
    """Unit-DC Kaiser-windowed sinc on each actual sampling phase."""
    radius = np.abs(t) / radius_s
    window = np.i0(8.6 * np.sqrt(np.maximum(0, 1 - radius**2)))
    taps = np.where(radius <= 1, window * np.sinc(2 * cutoff_hz * t), 0)
    # Normalization includes the native time step and cancels the window scale.
    return taps / taps.sum(axis=-1, keepdims=True)


def drive(time_step_s: float) -> Samples:
    """Return native FIR taps with zero DC and a fixed 15 ms emission delay."""
    # The filter center need not fall on a native sample.
    t = np.arange(ceil(DRIVE_S / time_step_s)) * time_step_s - LATENCY_S
    return _lowpass(t, 1900, LATENCY_S) - _lowpass(t, 300, LATENCY_S)


def resample(samples: Samples, time_step_s: float, sample_rate_hz: int) -> Samples:
    """Convert impulse weights on the last axis to the output clock."""
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    if not np.isfinite(samples).all():
        raise ValueError("native wave samples must be finite")
    if samples.shape[-1] < ceil((OUTPUT_S + LOOKAHEAD_S) / time_step_s):
        raise ValueError("native wave response needs the full interpolation lookahead")
    times = np.arange(round(OUTPUT_S * sample_rate_hz)) / sample_rate_hz
    half = ceil(LOOKAHEAD_S / time_step_s)
    centers = np.floor(times / time_step_s).astype(np.intp)
    indices = centers[:, None] + np.arange(-half, half + 1)
    taps = _lowpass(times[:, None] - indices * time_step_s, 4000, LOOKAHEAD_S)
    # Before t=0 the field is zero. Normalize the whole kernel before excluding it.
    outside = (indices < 0) | (indices >= samples.shape[-1])
    taps[outside] = 0
    indices[outside] = 0
    # Digital impulse weights include dt. Replace it with the output sample interval.
    taps /= sample_rate_hz * time_step_s
    output = np.empty((*samples.shape[:-1], times.size), dtype=np.float64)
    for path in np.ndindex(samples.shape[:-1]):
        output[path] = np.einsum("ij,ij->i", samples[path][indices], taps)
    return output
