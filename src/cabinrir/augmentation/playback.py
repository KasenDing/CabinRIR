"""Optional deterministic processing of playback tracks before acoustic rendering."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..solvers._arrays import finite_numbers


def _tracks(signals: ArrayLike) -> NDArray[np.float64]:
    tracks = finite_numbers(signals, "signals")
    if tracks.ndim != 2 or not tracks.size:
        raise ValueError("expected nonempty signals with shape [sources, samples]")
    return tracks


def clip_playback(
    signals: ArrayLike, *, mode: Literal["hard", "soft"], threshold: float
) -> NDArray[np.float64]:
    """Limit each playback sample symmetrically, preserving the source and time axes."""
    tracks = _tracks(signals)
    if not isinstance(mode, str) or mode not in ("hard", "soft"):
        raise ValueError("mode must be 'hard' or 'soft'")
    limit = finite_numbers(threshold, "threshold")
    if limit.ndim or not np.isfinite(limit) or limit <= 0:
        raise ValueError("threshold must be a positive scalar")
    if mode == "hard":
        return np.clip(tracks, -limit, limit)
    # Extreme drive can overflow the ratio, where tanh already saturates.
    with np.errstate(over="ignore"):
        return limit * np.tanh(tracks / limit)


def memory_polynomial(signals: ArrayLike, *, coefficients: ArrayLike) -> NDArray[np.float64]:
    """Filter each real power independently and return the complete causal tail.

    coefficients[s, p - 1, k] multiplies source s raised to power p at delay k
    samples. A bank of K taps extends each source by K - 1 samples.
    """
    tracks = _tracks(signals)
    bank = finite_numbers(coefficients, "coefficients")
    if bank.ndim != 3 or not bank.size or bank.shape[0] != tracks.shape[0]:
        raise ValueError("expected coefficients with shape [sources, powers, taps]")

    sources, samples = tracks.shape
    output = np.zeros((sources, samples + bank.shape[2] - 1), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for source, filters in enumerate(bank):
            for power, taps in enumerate(filters, start=1):
                if np.any(taps):
                    output[source] += np.convolve(tracks[source] ** power, taps, mode="full")
    if not np.isfinite(output).all():
        raise ValueError("nonfinite playback samples, check input levels and coefficients")
    return output
