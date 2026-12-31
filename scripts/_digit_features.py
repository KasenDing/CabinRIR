"""Per-path log mel features for full, latency-aligned digit replays."""

import numpy as np
from scipy.fft import rfft
from scipy.signal import fftconvolve, resample_poly
from scipy.signal.windows import hann

from cabinrir._arrays import finite_numbers

_WINDOW = hann(320, sym=False)
_HOP = 160
_FFT = 512
_SEGMENTS = 8


def _mel_bank() -> np.ndarray:
    """Unit-height triangles linear in Hz, with edges equally spaced in log(1 + f/700)."""
    edges = np.geomspace(700 + 400, 700 + 3500, 26) - 700
    hz = np.fft.rfftfreq(_FFT, 1 / 16000)[:, None]
    slope = (hz - edges[:-1]) / np.diff(edges)
    return np.maximum(0, np.minimum(slope[:, :-1], 1 - slope[:, 1:]))


_BANK = _mel_bank()


def _signal(data: np.ndarray, name: str, ndim: int) -> np.ndarray:
    values = finite_numbers(data, name)
    if values.ndim != ndim or not values.size:
        raise ValueError(f"expected nonempty {ndim}D {name}")
    peak = np.max(abs(values), axis=-1, keepdims=True)
    if np.any(peak == 0):
        raise ValueError(f"silent {name}")
    # A constant gain cancels in the relative power. Scale before squaring for range.
    return values / peak


def features(clip: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """Convolve one 8 kHz clip with 16 kHz FIR rows, returning [path, 8 × 24] time first."""
    speech = resample_poly(_signal(clip, "clip", 1), 2, 1)
    taps = _signal(paths, "paths", 2)
    audio = fftconvolve(speech[None, :], taps, axes=-1, mode="full")

    # Cover the final sample, with at least one frame per segment even for short fixtures.
    length = audio.shape[-1]
    pad = max(-length % _HOP, len(_WINDOW) + (_SEGMENTS - 1) * _HOP - length)
    audio = np.pad(audio, ((0, 0), (0, pad)))
    frames = np.lib.stride_tricks.sliding_window_view(audio, len(_WINDOW), axis=-1)[:, ::_HOP]
    power = abs(rfft(frames * _WINDOW, n=_FFT)) ** 2 @ _BANK
    peak = power.max(axis=(1, 2), keepdims=True)
    if not np.all(np.isfinite(peak) & (peak > 0)):
        raise ValueError("expected finite nonzero mel energy on every path")
    log_power = np.log(np.maximum(power / peak, 1e-8))

    # The first segments get one extra frame when the count is not divisible by eight.
    segments = np.array_split(log_power, _SEGMENTS, axis=1)
    pooled = np.concatenate([part.mean(axis=1) for part in segments], axis=1)
    return pooled - pooled.mean(axis=1, keepdims=True)
