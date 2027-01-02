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
    signals: ArrayLike,
    *,
    mode: Literal["hard", "soft"],
    threshold: float,
    neg_threshold: float | None = None,
) -> NDArray[np.float64]:
    """Limit each playback sample, supporting optional asymmetric excursion thresholds."""
    tracks = _tracks(signals)
    if not isinstance(mode, str) or mode not in ("hard", "soft"):
        raise ValueError("mode must be 'hard' or 'soft'")
    pos_limit = finite_numbers(threshold, "threshold")
    if pos_limit.ndim or not np.isfinite(pos_limit) or pos_limit <= 0:
        raise ValueError("threshold must be a positive scalar")
    pos_val = float(pos_limit)
    if neg_threshold is None:
        neg_val = pos_val
    else:
        neg_limit = finite_numbers(neg_threshold, "neg_threshold")
        if neg_limit.ndim or not np.isfinite(neg_limit) or neg_limit <= 0:
            raise ValueError("neg_threshold must be a positive scalar")
        neg_val = float(neg_limit)

    if mode == "hard":
        return np.clip(tracks, -neg_val, pos_val)
    # Extreme drive can overflow the ratio, where tanh already saturates.
    with np.errstate(over="ignore"):
        if neg_val == pos_val:
            return pos_val * np.tanh(tracks / pos_val)
        return np.where(
            tracks >= 0.0,
            pos_val * np.tanh(tracks / pos_val),
            neg_val * np.tanh(tracks / neg_val),
        )


def dc_block_playback(signals: ArrayLike, *, pole: float = 0.995) -> NDArray[np.float64]:
    """Apply a causal 1st-order AC-coupling DC blocker along the time axis."""
    tracks = _tracks(signals)
    r = finite_numbers(pole, "pole")
    if r.ndim or not np.isfinite(r) or not (0.0 <= float(r) < 1.0):
        raise ValueError("pole must lie in [0, 1)")
    from scipy.signal import lfilter

    return np.ascontiguousarray(
        lfilter([1.0, -1.0], [1.0, -float(r)], tracks, axis=-1), dtype=np.float64
    )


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
