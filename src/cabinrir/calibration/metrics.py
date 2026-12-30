"""Metrics for synchronized RIRs from one source. See docs/specs/rir_metrics.md."""

from itertools import combinations
from math import isfinite, log10, sqrt
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal

_Vector = NDArray[np.float64]


def _fit(loss: _Vector, start: int, stop: int, fs: int, min_span: int) -> float | None:
    """Extrapolate a resolved, approximately linear decay interval to 60 dB."""
    first, last = np.searchsorted(loss, [start, stop])
    if last == len(loss) or last - first < max(8, min_span):
        return None
    # A discrete echo can jump over a limit without supplying a usable decay.
    if loss[first] > start + 1 or loss[last] > stop + 1:
        return None
    segment = loss[first : last + 1]
    y = segment - segment.mean()
    t = (np.arange(len(y)) - (len(y) - 1) / 2) / fs
    slope = (t @ y) / (t @ t)
    residual = y - slope * t
    if slope <= 0 or residual @ residual > 0.10 * (y @ y):
        return None
    return float(60 / slope)


def _decay(x: _Vector, fs: int, half_width: int = 0) -> dict[str, float | None]:
    """Schroeder integration with a conservative stationary tail-noise bound."""
    result: dict[str, float | None] = dict.fromkeys(("edt_s", "t20_s", "t30_s", "t60_s"))
    if len(x) < 10:
        return result
    power = x**2
    energy = np.cumsum(power[::-1])[::-1]
    if energy[0] == 0:
        return result
    # A fade can suppress the final block. Reserve both blocks and use the louder one.
    tail = len(x) // 10
    noise = max(power[-tail:].mean(), power[-2 * tail : -tail].mean()) * len(x)
    usable = energy[: -2 * tail]
    loss = 10 * (np.log10(energy[0]) - np.log10(usable[usable > 0]))
    for name, start, stop in (("edt_s", 0, 10), ("t20_s", 5, 25), ("t30_s", 5, 35)):
        if noise <= energy[0] * 10 ** (-(stop + 10) / 10):
            result[name] = _fit(loss, start, stop, fs, half_width)
    result["t60_s"] = result["t30_s"] or result["t20_s"]
    return result


def _octaves(fs: int) -> dict[str, _Vector]:
    """Symmetric finite filters, with four center-frequency periods per side."""
    bands = {}
    for center in (125, 250, 500, 1000, 2000, 4000, 8000, 16000):
        if center * sqrt(2) >= fs / 2:
            break
        bands[str(center)] = signal.firwin(
            2 * round(4 * fs / center) + 1,
            [center / sqrt(2), center * sqrt(2)],
            fs=fs,
            window=("kaiser", 8),
            pass_zero=False,
        )
    return bands


def _ratio_db(x: _Vector, split: int) -> float | None:
    early, late = x[:split], x[split:]
    first, second = early @ early, late @ late
    if first == 0 or second == 0:
        return None
    return 10 * (log10(first) - log10(second))


def _msc(x: _Vector, fs: int) -> dict[str, object]:
    """One-sided Welch spectra using identical, onset-preserving windows for all mics."""
    length = round(0.016 * fs)
    frequency = np.fft.rfftfreq(length, 1 / fs)
    pairs = []
    if len(x) > 1 and x.shape[1] >= length * 3 // 2:
        # Center the first Hann window at sample zero so that the direct pulse survives.
        _, _, spectrum = signal.stft(
            x, fs, window="hann", nperseg=length, noverlap=length // 2, boundary="zeros"
        )
        power = np.abs(spectrum) ** 2
        total = power.sum(axis=-1)
        # A single impulse can light up two overlapping Hann windows. Require
        # energy in at least two disjoint windows per microphone and bin.
        active = power > total[..., None] * 1e-12
        first = active.argmax(axis=-1)
        last = active.shape[-1] - 1 - active[..., ::-1].argmax(axis=-1)
        valid = active.any(axis=-1) & (last - first >= 2)
        for i, j in combinations(range(len(x)), 2):
            cross = (spectrum[i] * spectrum[j].conj()).sum(axis=-1)
            values = np.zeros_like(frequency)
            denominator = total[i] * total[j]
            mask = valid[i] & valid[j] & (denominator > 0)
            np.divide(np.abs(cross) ** 2, denominator, out=values, where=mask)
            pairs.append(
                {
                    "channels": [i, j],
                    "values": [min(1.0, float(v)) if ok else None for v, ok in zip(values, mask)],
                }
            )
    return {"frequency_hz": frequency.tolist(), "pairs": pairs}


def evaluate_rirs(
    rirs: ArrayLike,
    fs: int,
    *,
    onsets: ArrayLike | None = None,
    direct_window_s: float = 0.0025,
) -> dict[str, object]:
    """Evaluate one source's real, synchronous (channels, samples) RIRs at 16, 24 or 48 kHz.

    Supply one zero-based onset sample per channel or use the first crossing of
    -20 dB relative to each channel's absolute peak. Undefined metrics are None.
    The result can be serialized with json.dumps(..., allow_nan=False).
    """
    if not isinstance(fs, Integral) or fs not in (16000, 24000, 48000):
        raise ValueError("fs must be 16000, 24000 or 48000 Hz")
    fs = int(fs)
    x = np.asarray(rirs)
    if x.ndim != 2 or not x.size or x.dtype.kind not in "iuf":
        raise ValueError("rirs must be a nonempty real array of shape (channels, samples)")
    x = x.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("rirs must contain only finite samples")
    error = "direct_window_s must be finite and span at least one sample"
    if not isinstance(direct_window_s, Real) or isinstance(direct_window_s, bool):
        raise ValueError(error)
    try:
        width = float(direct_window_s) * fs
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not isfinite(width) or width < 1:
        raise ValueError(error)
    direct = round(width)

    if onsets is None:
        amplitude = np.abs(x)
        starts = np.argmax(amplitude >= 0.1 * amplitude.max(axis=1, keepdims=True), axis=1)
    else:
        # Preserve mixed types so [True, 0] cannot silently become integer indices.
        starts = np.asarray(onsets, dtype=object)
        if starts.shape != (len(x),) or any(
            not isinstance(n, Integral) or isinstance(n, bool) for n in starts
        ):
            raise ValueError("onsets must contain one integer sample index per channel")
        if np.any((starts < 0) | (starts >= x.shape[1])):
            raise ValueError("onsets must be within the recording")

    bands = _octaves(fs)
    channels = []
    for channel, index in zip(x, starts):
        onset = int(index)
        channel[:onset] = 0
        peak = np.max(np.abs(channel))
        if peak:
            channel /= peak
        # Exact trailing zeros can be storage padding. Exclude them from noise estimation.
        active = channel[onset : np.flatnonzero(channel)[-1] + 1] if peak else channel[:0]
        octaves = {}
        for center, taps in bands.items():
            filtered = signal.oaconvolve(active, taps, mode="same") if peak else active
            octaves[center] = _decay(filtered, fs, len(taps) // 2)
        channels.append(
            {
                "onset_sample": onset if peak else None,
                "drr_db": _ratio_db(active, direct),
                "c50_db": _ratio_db(active, fs // 20),
                "broadband": _decay(active, fs),
                "octaves": octaves,
            }
        )
    return {
        "fs": fs,
        "direct_window_samples": direct,
        "channels": channels,
        "msc": _msc(x, fs),
    }
