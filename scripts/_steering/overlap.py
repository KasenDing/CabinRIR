"""Inspect the 1500 Hz steering crossover on a 1 Hz grid, without measured data."""

from typing import NamedTuple

import numpy as np

from cabinrir.solvers._arrays import finite_numbers
from cabinrir.solvers.crossover import crossover_filters


class Overlap(NamedTuple):
    channel_db: float
    array_db: float
    step_db: float
    angle_deg: float
    worst_channel: str


def overlap(wave: np.ndarray, early: np.ndarray, combined: np.ndarray, rate: int) -> Overlap:
    """Return worst channel and array cancellation, level step (dB) and steering step (°)."""
    low, high = crossover_filters(sample_rate_hz=rate, crossover_hz=1500)
    wave = finite_numbers(wave, "wave")
    early = finite_numbers(early, "early")
    combined = finite_numbers(combined, "combined")
    if wave.ndim != 3 or wave.shape != early.shape or not wave.size:
        raise ValueError("expected matching nonempty [source, microphone, sample] inputs")
    length = wave.shape[-1] + low.size - 1
    if combined.shape != (*wave.shape[:2], length) or length > rate:
        raise ValueError("expected the full zero-offset convolution up to one second")

    # Keep both FIR phases. Validate the whole record before selecting the overlap.
    u = np.fft.rfft(wave, rate) * np.fft.rfft(low, rate)
    v = np.fft.rfft(early, rate) * np.fft.rfft(high, rate)
    y = np.fft.rfft(combined, rate)
    scale = np.max(abs(u) + abs(v), axis=-1)
    error = np.max(abs(y - (u + v)), axis=-1)
    if not np.isfinite(scale).all() or not np.all(error <= 1e-11 * scale):
        raise ValueError("combined pressure disagrees with the filtered inputs")
    u, v, y = (x[..., 1200:1801] for x in (u, v, y))

    # The sum of magnitudes is the upper bound for constructive addition.
    # A missing early path is valid when the wave contribution is nonzero.
    magnitude = abs(u + v)
    if not np.all(magnitude > 0):
        raise ValueError("undefined cancellation at a silent channel")
    ratios = magnitude / (abs(u) + abs(v))
    seat, mic, bin_index = np.unravel_index(ratios.argmin(), ratios.shape)
    worst = f"S{seat + 1} M{mic + 1} {1200 + bin_index} Hz"

    def level(x: np.ndarray) -> np.ndarray:
        return np.hypot.reduce(abs(x), axis=1)

    array = np.min(level(u + v) / (level(u) + level(v)))
    pressure = level(y)
    if not np.isfinite(pressure).all() or not np.all(pressure > 0):
        raise ValueError("undefined steering for a silent array")
    step = np.max(abs(np.diff(20 * np.log10(pressure), axis=-1)))

    # A common phase rotation has no effect on the beamformer's output power.
    unit = y / pressure[:, None]
    # Resolve the orthogonal component to avoid loss of precision near zero angle.
    left, right = unit[..., :-1], unit[..., 1:]
    dot = np.sum(left.conj() * right, axis=1)
    sine = level(right - left * dot[:, None])
    angle = np.degrees(np.max(np.arctan2(sine, abs(dot))))
    return Overlap(
        float(20 * np.log10(ratios.min())),
        float(20 * np.log10(array)),
        float(step),
        float(angle),
        worst,
    )
