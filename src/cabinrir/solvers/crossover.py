"""Offline crossover for phase-coherent pressure responses on the same sample clock."""

from math import ceil

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._arrays import finite_numbers

Samples = NDArray[np.float64]
_INTEGER_TOLERANCE = 1e-10  # samples, avoid an extra FIR for numerical roundoff


def _validate(sample_rate_hz: int, crossover_hz: float) -> None:
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    if type(crossover_hz) not in (int, float) or not 1500 <= crossover_hz <= 4000:
        raise ValueError("crossover_hz must be between 1500 and 4000 Hz")


def crossover_filters(*, sample_rate_hz: int, crossover_hz: float) -> tuple[Samples, Samples]:
    """Return low and high FIRs whose sum is a delayed unit impulse."""
    _validate(sample_rate_hz, crossover_hz)
    cutoff = crossover_hz / sample_rate_hz
    half = ceil(12 / cutoff)
    t = np.arange(-half, half + 1)
    low = np.sinc(2 * cutoff * t) * np.kaiser(t.size, 8.6)
    low /= low.sum()
    high = -low
    high[half] += 1
    return low, high


def estimate_delay_samples(
    wave: ArrayLike, ray: ArrayLike, *, sample_rate_hz: int, crossover_hz: float
) -> float:
    """Estimate the wave lag from two isolated broadband references of the same polarity.

    A positive value means the wave response arrives later. Keep the same time
    origin on both references. Use one estimate for the entire coherent array.
    """
    _validate(sample_rate_hz, crossover_hz)
    a = finite_numbers(wave, "wave")
    b = finite_numbers(ray, "ray")
    if a.ndim != 1 or a.shape != b.shape or a.size < 2:
        raise ValueError("expected two equal-length reference signals")

    # At least twice the record length avoids ambiguity between adjacent phases
    # for a delay shorter than the record. Padding adds no spectral information.
    nfft = max(2048, 2 * a.size)
    f = np.fft.rfftfreq(nfft, 1 / sample_rate_hz)
    band = (0.8 * crossover_hz <= f) & (f <= 1.2 * crossover_hz)
    # Scale only the delay references. Output levels remain untouched.
    references = np.stack((a, b))
    peaks = np.max(np.abs(references), axis=1, keepdims=True)
    if not np.all(np.isfinite(peaks) & (peaks > 0)):
        raise ValueError("expected two non-silent finite references")
    spectra = np.fft.rfft(references / peaks, n=nfft)
    level = np.abs(spectra)
    if not np.all(level[:, band] > 0.01 * level.max(axis=1, keepdims=True)):
        raise ValueError("both references need broadband energy throughout the overlap")
    unit = spectra[:, band] / level[:, band]
    cross = unit[0] * unit[1].conj()
    omega = 2 * np.pi * f[band] / sample_rate_hz
    phase = np.unwrap(np.angle(cross))
    centered = omega - omega.mean()
    lag = float(-(centered @ (phase - phase.mean())) / (centered @ centered))
    # Test absolute phase too. A slope alone cannot distinguish reversed polarity.
    residual = np.angle(cross * np.exp(1j * omega * lag))
    if not (abs(lag) < a.size and np.max(np.abs(residual)) <= 0.05):
        raise ValueError("references disagree with a common delay in the crossover band")
    return float(round(lag)) if abs(lag - round(lag)) <= _INTEGER_TOLERANCE else lag


def combine_bands(
    wave: ArrayLike,
    ray: ArrayLike,
    *,
    sample_rate_hz: int,
    crossover_hz: float,
    wave_delay_samples: float,
) -> tuple[Samples, int]:
    """Combine [source, receiver, time] arrays and return full samples and latency.

    Inputs must already share clock, physical channel order and gain. The
    returned integer latency is relative to the ray branch's sample zero.
    No samples are cropped. Directional responses must already be resolved.
    """
    low, high = crossover_filters(sample_rate_hz=sample_rate_hz, crossover_hz=crossover_hz)
    a = finite_numbers(wave, "wave")
    b = finite_numbers(ray, "ray")
    if a.ndim != 3 or not a.size or a.shape != b.shape:
        raise ValueError("expected matching nonempty [source, receiver, time] arrays")
    if type(wave_delay_samples) not in (int, float) or not abs(wave_delay_samples) < a.shape[-1]:
        raise ValueError("wave_delay_samples must be finite and shorter than the record")

    integer = round(wave_delay_samples)
    fraction = wave_delay_samples - integer
    if abs(fraction) > _INTEGER_TOLERANCE:
        # Advance the wave by its residual lag. Match the fractional FIR's
        # center delay on the high branch without filtering its upper octaves.
        t = np.arange(-32, 33)
        kernel = np.sinc(t + fraction) * np.kaiser(t.size, 8.6)
        low = np.convolve(low, kernel / kernel.sum())
        high = np.pad(high, 32)

    start_low, start_high = max(-integer, 0), max(integer, 0)
    latency = high.size // 2 + start_high
    length = a.shape[-1] + low.size - 1
    result = np.zeros((*a.shape[:2], length + abs(integer)))
    for i, j in np.ndindex(a.shape[:2]):
        result[i, j, start_low : start_low + length] = np.convolve(a[i, j], low)
        result[i, j, start_high : start_high + length] += np.convolve(b[i, j], high)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite result after crossover filtering")
    return result, latency
