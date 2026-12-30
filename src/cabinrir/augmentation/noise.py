"""Mix synchronized microphone noise at a specified array-wide SNR."""

from math import log10
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..solvers._arrays import finite_numbers


class NoiseMix(NamedTuple):
    """Mixed microphone samples, linear noise gain and zero-based start in the noise."""

    samples: NDArray[np.float64]
    gain: float
    offset_samples: int


def _rms_db(samples: NDArray[np.float64], name: str) -> float:
    # Scale before squaring so large and small finite recordings remain usable.
    peak = float(np.max(np.abs(samples)))
    if peak == 0:
        raise ValueError(f"{name} is silent across all channels")
    return 20 * log10(peak) + 10 * log10(np.mean(np.square(samples / peak)))


def mix_noise(
    microphones: ArrayLike,
    noise: ArrayLike,
    *,
    sample_rate_hz: int,
    noise_sample_rate_hz: int,
    snr_db: float,
    seed: int,
) -> NoiseMix:
    """Add one contiguous noise segment to synchronized [receiver, sample] tracks.

    Both inputs must use the same receiver order and sample rate. A single gain
    sets the clean-to-noise RMS ratio across all samples, including silence.
    """
    if (
        type(sample_rate_hz) is not int
        or type(noise_sample_rate_hz) is not int
        or sample_rate_hz <= 0
        or sample_rate_hz != noise_sample_rate_hz
    ):
        raise ValueError("sample_rate_hz and noise_sample_rate_hz must be equal positive integers")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    try:
        with np.errstate(over="raise"):
            target = finite_numbers(snr_db, "snr_db")
            clean = finite_numbers(microphones, "microphones")
            background = finite_numbers(noise, "noise")
    except FloatingPointError as exc:
        raise ValueError("inputs must fit in float64") from exc
    if target.ndim:
        raise ValueError("snr_db must be a scalar")
    if clean.ndim != 2 or not clean.size:
        raise ValueError("microphones must have nonempty [receiver, sample] axes")
    channels, length = clean.shape
    if background.ndim != 2 or background.shape[0] != channels or background.shape[1] < length:
        raise ValueError("noise must match the microphone channels and cover the entire recording")

    offset = int(np.random.default_rng(seed).integers(background.shape[1] - length + 1))
    segment = background[:, offset : offset + length]
    gain_db = _rms_db(clean, "microphones") - _rms_db(segment, "noise segment") - float(target)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gain = float(np.power(10.0, gain_db / 20))
        samples = clean + gain * segment
    if not np.isfinite(samples).all() or np.array_equal(samples, clean):
        raise ValueError("requested mix exceeds float64 range or loses the noise to rounding")
    return NoiseMix(samples, gain, offset)
