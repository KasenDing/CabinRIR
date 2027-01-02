"""Offline crossover for phase-coherent pressure responses on the same sample clock."""

from math import ceil
from typing import Any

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


def _aligned_filters(
    *, sample_rate_hz: int, crossover_hz: float, wave_delay_samples: float
) -> tuple[Samples, Samples, int]:
    low, high = crossover_filters(sample_rate_hz=sample_rate_hz, crossover_hz=crossover_hz)
    integer = round(wave_delay_samples)
    fraction = wave_delay_samples - integer
    if abs(fraction) > _INTEGER_TOLERANCE:
        # Advance the wave by its residual lag. Match the fractional FIR's
        # center delay on the high branch without filtering its upper octaves.
        t = np.arange(-32, 33)
        kernel = np.sinc(t + fraction) * np.kaiser(t.size, 8.6)
        low = np.convolve(low, kernel / kernel.sum())
        high = np.pad(high, 32)
    return low, high, integer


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
    _validate(sample_rate_hz, crossover_hz)
    a = finite_numbers(wave, "wave")
    b = finite_numbers(ray, "ray")
    if a.ndim != 3 or not a.size or a.shape != b.shape:
        raise ValueError("expected matching nonempty [source, receiver, time] arrays")
    if type(wave_delay_samples) not in (int, float) or not abs(wave_delay_samples) < a.shape[-1]:
        raise ValueError("wave_delay_samples must be finite and shorter than the record")

    low, high, integer = _aligned_filters(
        sample_rate_hz=sample_rate_hz,
        crossover_hz=crossover_hz,
        wave_delay_samples=wave_delay_samples,
    )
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


def align_and_combine_bands(
    wave: ArrayLike,
    ray: ArrayLike,
    *,
    sample_rate_hz: int,
    crossover_hz: float,
    reference_wave: ArrayLike,
    reference_ray: ArrayLike,
    max_delay_samples: float | None = None,
) -> tuple[Samples, int, float]:
    """Estimate common sub-sample group delay from isolated references and combine bands."""
    if max_delay_samples is not None and (
        type(max_delay_samples) not in (int, float)
        or not np.isfinite(max_delay_samples)
        or max_delay_samples < 0
    ):
        raise ValueError("max_delay_samples must be finite and nonnegative")
    delay = estimate_delay_samples(
        reference_wave,
        reference_ray,
        sample_rate_hz=sample_rate_hz,
        crossover_hz=crossover_hz,
    )
    if max_delay_samples is not None and abs(delay) > max_delay_samples:
        raise ValueError(
            f"estimated delay {delay:.6g} samples exceeds max_delay_samples ({max_delay_samples:g})"
        )
    combined, latency = combine_bands(
        wave,
        ray,
        sample_rate_hz=sample_rate_hz,
        crossover_hz=crossover_hz,
        wave_delay_samples=delay,
    )
    return combined, latency, delay


def crossover_continuity(
    wave: ArrayLike,
    ray: ArrayLike,
    *,
    sample_rate_hz: int,
    crossover_hz: float,
    wave_delay_samples: float = 0.0,
) -> dict[str, Any]:
    """Measure phase coherence and octave-band energy continuity across [0.8*fc, 1.2*fc]."""
    _validate(sample_rate_hz, crossover_hz)
    a = finite_numbers(wave, "wave")
    b = finite_numbers(ray, "ray")
    if a.ndim != 3 or not a.size or a.shape != b.shape:
        raise ValueError("expected matching nonempty [source, receiver, time] arrays")
    if type(wave_delay_samples) not in (int, float) or not abs(wave_delay_samples) < a.shape[-1]:
        raise ValueError("wave_delay_samples must be finite and shorter than the record")

    low, high, integer = _aligned_filters(
        sample_rate_hz=sample_rate_hz,
        crossover_hz=crossover_hz,
        wave_delay_samples=wave_delay_samples,
    )
    start_low, start_high = max(-integer, 0), max(integer, 0)
    length = a.shape[-1] + low.size - 1
    total_len = length + abs(integer)
    # 1 Hz resolution (or finer if signal exceeds 1 s).
    nfft = max(sample_rate_hz, 1 << int(np.ceil(np.log2(max(2, total_len)))))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate_hz)

    ov_lo, ov_hi = 0.8 * crossover_hz, 1.2 * crossover_hz
    overlap_mask = (freqs >= ov_lo) & (freqs <= ov_hi)
    low_adj_mask = (freqs >= 0.5 * crossover_hz) & (freqs < ov_lo)
    high_adj_mask = (freqs > ov_hi) & (freqs <= min(2.0 * crossover_hz, 0.48 * sample_rate_hz))

    channels: list[list[dict[str, float | None]]] = []
    worst_phase: float | None = None
    worst_energy_db: float | None = None
    max_abs_branch_diff_db: float | None = None

    for s in range(a.shape[0]):
        row: list[dict[str, float | None]] = []
        for r in range(a.shape[1]):
            lo_sig = np.zeros(total_len, dtype=np.float64)
            hi_sig = np.zeros(total_len, dtype=np.float64)
            lo_sig[start_low : start_low + length] = np.convolve(a[s, r], low)
            hi_sig[start_high : start_high + length] = np.convolve(b[s, r], high)
            sa = np.fft.rfft(lo_sig, n=nfft)
            sb = np.fft.rfft(hi_sig, n=nfft)
            sc = sa + sb

            raw_a = np.fft.rfft(a[s, r], n=nfft)[overlap_mask]
            raw_b = np.fft.rfft(b[s, r], n=nfft)[overlap_mask]
            e_raw_a = float(np.sum(np.abs(raw_a) ** 2))
            e_raw_b = float(np.sum(np.abs(raw_b) ** 2))
            branch_diff_db = (
                float(10.0 * np.log10(e_raw_b / e_raw_a))
                if e_raw_a > 0.0 and e_raw_b > 0.0
                else None
            )
            if branch_diff_db is not None:
                max_abs_branch_diff_db = (
                    abs(branch_diff_db)
                    if max_abs_branch_diff_db is None
                    else max(max_abs_branch_diff_db, abs(branch_diff_db))
                )

            sa_ov, sb_ov = sa[overlap_mask], sb[overlap_mask]
            active = (np.abs(sa_ov) > 0) & (np.abs(sb_ov) > 0)
            if active.any():
                mag_sum = np.abs(sa_ov[active]) + np.abs(sb_ov[active])
                ratios = np.abs(sa_ov[active] + sb_ov[active]) / mag_sum
                idx = int(ratios.argmin())
                min_ratio = min(float(ratios[idx]), 1.0)
                min_freq = float(freqs[overlap_mask][active][idx])
                mean_ratio = min(float(np.mean(ratios)), 1.0)
                e_comb = float(np.sum(np.abs(sa_ov[active] + sb_ov[active]) ** 2))
                e_coh = float(np.sum(mag_sum**2))
                energy_db = float(10.0 * np.log10(max(e_comb, 1e-30) / max(e_coh, 1e-30)))
                worst_phase = min_ratio if worst_phase is None else min(worst_phase, min_ratio)
                worst_energy_db = (
                    energy_db if worst_energy_db is None else min(worst_energy_db, energy_db)
                )
            else:
                min_ratio = None
                min_freq = None
                mean_ratio = None
                energy_db = None

            e_low = float(np.mean(np.abs(sc[low_adj_mask]) ** 2)) if low_adj_mask.any() else 0.0
            e_high = float(np.mean(np.abs(sc[high_adj_mask]) ** 2)) if high_adj_mask.any() else 0.0
            adj_step_db = (
                float(10.0 * np.log10(e_high / e_low)) if e_low > 0.0 and e_high > 0.0 else None
            )
            row.append(
                {
                    "minimum_phase_ratio": min_ratio,
                    "minimum_phase_frequency_hz": min_freq,
                    "mean_phase_ratio": mean_ratio,
                    "overlap_energy_continuity_db": energy_db,
                    "branch_level_diff_db": branch_diff_db,
                    "adjacent_band_step_db": adj_step_db,
                }
            )
        channels.append(row)

    return {
        "crossover_hz": float(crossover_hz),
        "overlap_hz": [round(ov_lo), round(ov_hi)],
        "wave_delay_samples": float(wave_delay_samples),
        "worst_phase_ratio": worst_phase,
        "worst_energy_continuity_db": worst_energy_db,
        "max_abs_branch_level_diff_db": max_abs_branch_diff_db,
        "channels": channels,
    }
