"""Band-limited excitation and clock conversion for PFFDTD point responses."""

from math import ceil

import numpy as np
from numpy.typing import NDArray

LATENCY_S = 0.015
DRIVE_S = 2 * LATENCY_S
DESIGN_BAND_HZ = (200, 2000)
FMAX_RANGE_HZ = (2000, 6000)
_TRANSITION_HZ = 200
OUTPUT_S = 0.080
LOOKAHEAD_S = 0.0015

Samples = NDArray[np.float64]


def validate_fmax_hz(fmax_hz: int) -> int:
    """Validate the FDTD grid ceiling frequency in Hz."""
    if type(fmax_hz) is not int or not FMAX_RANGE_HZ[0] <= fmax_hz <= FMAX_RANGE_HZ[1]:
        raise ValueError(
            f"fmax_hz must be an integer between {FMAX_RANGE_HZ[0]} and {FMAX_RANGE_HZ[1]} Hz"
        )
    return fmax_hz


def validate_duration_s(duration_s: float) -> float:
    """Validate the output wave duration in seconds (0.08 <= duration_s < 0.5)."""
    if (
        type(duration_s) not in (int, float)
        or not np.isfinite(duration_s)
        or not OUTPUT_S <= float(duration_s) < 0.5
    ):
        raise ValueError("duration_s must be at least 0.08 and below 0.5 seconds")
    return float(duration_s)


def passband_hz(
    design_band_hz: tuple[int, int],
    *,
    name: str = "design_band_hz",
    fmax_hz: int = DESIGN_BAND_HZ[1],
) -> tuple[int, int]:
    """Reserve the two transitions inside the fitted interval on the selected grid."""
    validate_fmax_hz(fmax_hz)
    if (
        not isinstance(design_band_hz, tuple)
        or len(design_band_hz) != 2
        or not all(type(hz) is int for hz in design_band_hz)
    ):
        raise ValueError(f"{name} must be a pair of integer frequencies in Hz")
    low, high = design_band_hz
    if not DESIGN_BAND_HZ[0] <= low < high <= fmax_hz:
        raise ValueError(f"{name} must increase within {DESIGN_BAND_HZ[0]}–{fmax_hz} Hz")
    if high - low <= 2 * _TRANSITION_HZ:
        raise ValueError(f"{name} leaves no passband after two 200 Hz transitions")
    return low + _TRANSITION_HZ, high - _TRANSITION_HZ


PASSBAND_HZ = passband_hz(DESIGN_BAND_HZ)


def _lowpass(t: Samples, cutoff_hz: float, radius_s: float, *, beta: float = 8.6) -> Samples:
    """Unit-DC Kaiser-windowed sinc on each actual sampling phase."""
    radius = np.abs(t) / radius_s
    window = np.i0(beta * np.sqrt(np.maximum(0, 1 - radius**2)))
    taps = np.where(radius <= 1, window * np.sinc(2 * cutoff_hz * t), 0)
    # Normalization includes the native time step and cancels the window scale.
    return taps / taps.sum(axis=-1, keepdims=True)


def drive(
    time_step_s: float,
    *,
    design_band_hz: tuple[int, int] = DESIGN_BAND_HZ,
    fmax_hz: int = DESIGN_BAND_HZ[1],
) -> Samples:
    """Return native FIR taps with zero DC and a fixed 15 ms emission delay."""
    low, high = passband_hz(design_band_hz, fmax_hz=fmax_hz)
    # Preserve the reference drive. On shorter bands the two filters' ripple
    # can add, so use a stronger taper with the same duration and delay.
    beta = 8.6 if design_band_hz == DESIGN_BAND_HZ else 9.4
    # The filter center need not fall on a native sample.
    t = np.arange(ceil(DRIVE_S / time_step_s)) * time_step_s - LATENCY_S
    half = _TRANSITION_HZ / 2
    return _lowpass(t, high + half, LATENCY_S, beta=beta) - _lowpass(
        t, low - half, LATENCY_S, beta=beta
    )


def resample(
    samples: Samples,
    time_step_s: float,
    sample_rate_hz: int,
    *,
    cutoff_hz: float = 4000.0,
    duration_s: float = OUTPUT_S,
) -> Samples:
    """Convert impulse weights on the last axis to the output clock."""
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    duration_s = validate_duration_s(duration_s)
    if not np.isfinite(cutoff_hz) or not 0 < cutoff_hz < 0.5 * sample_rate_hz:
        raise ValueError("cutoff_hz must be positive and below output Nyquist")
    if not np.isfinite(samples).all():
        raise ValueError("native wave samples must be finite")
    if samples.shape[-1] < ceil((duration_s + LOOKAHEAD_S) / time_step_s):
        raise ValueError("native wave response needs the full interpolation lookahead")
    times = np.arange(round(duration_s * sample_rate_hz)) / sample_rate_hz
    half = ceil(LOOKAHEAD_S / time_step_s)
    centers = np.floor(times / time_step_s).astype(np.intp)
    indices = centers[:, None] + np.arange(-half, half + 1)
    taps = _lowpass(times[:, None] - indices * time_step_s, cutoff_hz, LOOKAHEAD_S)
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
