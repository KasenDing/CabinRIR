"""Single-talk echo identification for the 16 kHz measured replay experiment."""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve

from cabinrir.solvers._arrays import finite_numbers

Real = NDArray[np.float64]


def _input(data: Real, name: str, ndim: int) -> Real:
    values = finite_numbers(data, name)
    if values.ndim != ndim or not values.size:
        raise ValueError(f"expected nonempty {ndim}-dimensional {name}")
    return values


def tap_weights(impulses: Real, length: int) -> Real:
    """Mix a uniform prior with simulated energy smoothed over 1 ms (16 samples)."""
    taps = _input(impulses, "impulses", 2)
    if type(length) is not int or length < taps.shape[1]:
        raise ValueError("filter length must accommodate the entire simulated response")
    # Scale first so a quiet prediction is distinguishable from a silent path.
    peak = np.max(np.abs(taps), axis=1, keepdims=True)
    normalized = taps / np.where(peak > 0, peak, 1)
    power = np.pad(normalized**2, ((0, 0), (0, length - taps.shape[1])))
    power = gaussian_filter1d(power, 16, axis=1, mode="constant")
    total = power.sum(axis=1, keepdims=True)
    distribution = np.divide(power, total, where=total > 0, out=np.full_like(power, 1 / length))
    return 0.5 + 0.5 * length * distribution


def adapt(pilot: Real, echoes: Real, weights: Real) -> Real:
    """Train one diagonal normalized LMS filter per path from the pilot alone."""
    x = _input(pilot, "pilot", 1)
    y = _input(echoes, "echoes", 2)
    diagonal = _input(weights, "weights", 2)
    if y.shape != (len(diagonal), len(x)) or np.any(diagonal <= 0):
        raise ValueError("expected matching paths, pilot duration and positive weights")
    coefficients = np.zeros_like(diagonal)
    history = np.pad(x, (diagonal.shape[1] - 1, 0))
    windows = np.lib.stride_tricks.sliding_window_view(history, diagonal.shape[1])
    with np.errstate(over="raise", invalid="raise"):
        for recent, observed in zip(windows, y.T, strict=True):
            # Newest sample multiplies tap zero. Predict before the current update.
            u = recent[::-1]
            residual = observed - np.einsum("ij,j->i", coefficients, u)
            direction = diagonal * u
            scale = np.einsum("ij,j->i", direction, u) + 1e-8
            coefficients += (0.5 * residual / scale)[:, None] * direction
    return coefficients


def erle_db(speech: Real, plant: Real, coefficients: Real) -> Real:
    """Score a fresh playback with fixed taps, including the full convolution tail."""
    x = _input(speech, "speech", 1)
    h = _input(plant, "plant", 2)
    fitted = _input(coefficients, "coefficients", 2)
    if h.shape != fitted.shape:
        raise ValueError("plant and filter must have identical [path, tap] shapes")

    def energy(taps: Real) -> Real:
        output = fftconvolve(taps, x[None], axes=-1)
        power = np.sum(output**2, axis=1)
        if not np.all(np.isfinite(power) & (power > 0)):
            raise ValueError("silent or nonfinite echo or residual")
        return power

    # For a frozen linear filter, the difference of the impulse responses is
    # the impulse response of the residual, including any exact cancellation.
    return 10 * (np.log10(energy(h)) - np.log10(energy(h - fitted)))
