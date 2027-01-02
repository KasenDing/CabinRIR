"""Deterministic 3D array TDOA registration, cross-frequency polarity physics, and bounded SI checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from .._arrays import finite_numbers
from ..materials import Air, MaterialProfile
from ..materials.candidates import (
    AUTOMOTIVE_SI_LIMITS,
    automotive_material_bounds,
)
from ..solvers.diffuse_tail import DecayModel, octave_diffuse_parameters
from .spatial import fit_candidate, spatial_loss

_Array = NDArray[np.float64]
DEFAULT_POLARITY_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (80.0, 140.0),
    (140.0, 250.0),
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 4000.0),
    (4000.0, 8000.0),
)


def extract_direct_onsets_s(
    rirs: ArrayLike,
    sample_rate_hz: int,
    *,
    threshold_ratio: float = 0.1,
    subsample: bool = True,
) -> _Array:
    """Extract first threshold-crossing direct arrival times in seconds for [S, M, T] RIRs."""
    if type(sample_rate_hz) is not int or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a positive integer")
    if not np.isfinite(threshold_ratio) or not 0.0 < threshold_ratio < 1.0:
        raise ValueError("threshold_ratio must be strictly between 0 and 1")
    x = finite_numbers(rirs, "rirs")
    if x.ndim != 3 or not x.size:
        raise ValueError("rirs must be a nonempty [sources, microphones, samples] array")
    mag = np.abs(x)
    peaks = mag.max(axis=-1, keepdims=True)
    if np.any(peaks <= 0.0):
        raise ValueError("every RIR channel must have nonzero peak amplitude")
    thresh = threshold_ratio * peaks
    idx = np.argmax(mag >= thresh, axis=-1)
    if not subsample:
        return idx.astype(np.float64) / float(sample_rate_hz)
    out = idx.astype(np.float64)
    for s in range(x.shape[0]):
        for m in range(x.shape[1]):
            k = int(idx[s, m])
            if k > 0:
                y0 = float(mag[s, m, k - 1])
                y1 = float(mag[s, m, k])
                thr = float(thresh[s, m, 0])
                if y1 > y0:
                    frac = (thr - y0) / (y1 - y0)
                    out[s, m] = (k - 1) + float(np.clip(frac, 0.0, 1.0))
    return out / float(sample_rate_hz)


@dataclass(frozen=True)
class DirectTDOAResult:
    """Joint 3D array-to-source TDOA offset estimate with leave-one-microphone-out CV."""

    offset_m: tuple[float, float, float]
    c0_m_s: float
    source_clock_offsets_s: tuple[float, ...]
    baseline_rmse_ms: float
    baseline_median_abs_ms: float
    in_sample_rmse_ms: float
    in_sample_median_abs_ms: float
    baseline_lomo_rmse_ms: float
    baseline_lomo_median_abs_ms: float
    lomo_rmse_ms: float
    lomo_median_abs_ms: float
    lomo_per_mic_median_abs_ms: tuple[float, ...]
    lomo_offsets_m: tuple[tuple[float, float, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fit_tdoa_subset(
    sources: _Array,
    mics: _Array,
    arrivals: _Array,
    active_mics: NDArray[np.intp],
    *,
    c0: float,
    estimate_c0: bool,
    bounds_m: float,
) -> tuple[_Array, float, _Array]:
    """Fit rigid 3D mic-array offset (and optional c0) on a microphone subset via variable projection."""
    m_sub = mics[active_mics]  # [M_sub, 3]
    t_sub = arrivals[:, active_mics]  # [S, M_sub]

    def residuals(params: _Array) -> _Array:
        delta = params[:3]
        speed = float(params[3]) if estimate_c0 else c0
        dists = np.linalg.norm((m_sub + delta)[None, :, :] - sources[:, None, :], axis=-1)
        raw = t_sub - dists / speed
        # Analytical variable projection eliminates per-source emission clocks exactly.
        # Scale by c0 (meters) so trust-region tolerances match sub-micrometer precision.
        centered = (raw - raw.mean(axis=1, keepdims=True)) * speed
        return centered.ravel()

    x0 = np.array([0.0, 0.0, 0.0, c0], dtype=np.float64) if estimate_c0 else np.zeros(3)
    lo = (
        np.array([-bounds_m, -bounds_m, -bounds_m, 320.0], dtype=np.float64)
        if estimate_c0
        else np.full(3, -bounds_m, dtype=np.float64)
    )
    hi = (
        np.array([bounds_m, bounds_m, bounds_m, 365.0], dtype=np.float64)
        if estimate_c0
        else np.full(3, bounds_m, dtype=np.float64)
    )
    sol = least_squares(
        residuals, x0, bounds=(lo, hi), method="trf", ftol=1e-13, xtol=1e-13, gtol=1e-13
    )
    delta_opt = sol.x[:3].astype(np.float64)
    speed_opt = float(sol.x[3]) if estimate_c0 else float(c0)
    dists_opt = np.linalg.norm((m_sub + delta_opt)[None, :, :] - sources[:, None, :], axis=-1)
    clocks = np.mean(t_sub - dists_opt / speed_opt, axis=1)
    return delta_opt, speed_opt, clocks


def estimate_direct_tdoa_offset(
    source_positions_m: ArrayLike,
    mic_positions_m: ArrayLike,
    arrival_times_s: ArrayLike,
    *,
    c0: float = 343.2,
    estimate_c0: bool = False,
    bounds_m: float = 0.5,
) -> DirectTDOAResult:
    """Jointly estimate rigid 3D mic-array offset from direct-arrival TDOAs with LOMO CV.

    Solves ``t[s, m] = t0[s] + ||mic[m] + offset - source[s]|| / c0`` by variable projection
    over per-source emission delays ``t0[s]``, and evaluates held-out prediction accuracy by
    leaving each microphone out in turn (re-estimating both offset and clocks without it).
    """
    sources = finite_numbers(source_positions_m, "source_positions_m")
    mics = finite_numbers(mic_positions_m, "mic_positions_m")
    arrivals = finite_numbers(arrival_times_s, "arrival_times_s")
    if sources.ndim != 2 or sources.shape[1] != 3 or len(sources) < 2:
        raise ValueError("source_positions_m must be [S, 3] with at least 2 sources")
    if mics.ndim != 2 or mics.shape[1] != 3 or len(mics) < 4:
        raise ValueError("mic_positions_m must be [M, 3] with at least 4 microphones")
    if arrivals.shape != (len(sources), len(mics)):
        raise ValueError("arrival_times_s must have shape [S, M]")
    if isinstance(c0, bool) or not np.isfinite(c0) or c0 <= 0.0:
        raise ValueError("c0 must be a positive finite scalar")
    if type(estimate_c0) is not bool:
        raise ValueError("estimate_c0 must be a boolean")
    if isinstance(bounds_m, bool) or not np.isfinite(bounds_m) or bounds_m <= 0.0:
        raise ValueError("bounds_m must be a positive finite scalar")

    n_mics = len(mics)
    all_idx = np.arange(n_mics, dtype=np.intp)

    # Zero-offset baseline (in-sample and LOMO clock prediction).
    base_dists = np.linalg.norm(mics[None, :, :] - sources[:, None, :], axis=-1)
    base_raw = arrivals - base_dists / float(c0)
    base_res = (base_raw - base_raw.mean(axis=1, keepdims=True)).ravel()
    base_lomo_errs = []
    for j in range(n_mics):
        train_idx = np.delete(all_idx, j)
        t0_train = base_raw[:, train_idx].mean(axis=1)
        base_lomo_errs.append(arrivals[:, j] - (t0_train + base_dists[:, j] / float(c0)))
    base_lomo_all = np.concatenate(base_lomo_errs)

    # Full fit.
    offset_opt, speed_opt, clocks_opt = _fit_tdoa_subset(
        sources, mics, arrivals, all_idx, c0=float(c0), estimate_c0=estimate_c0, bounds_m=bounds_m
    )
    opt_dists = np.linalg.norm((mics + offset_opt)[None, :, :] - sources[:, None, :], axis=-1)
    opt_res = (arrivals - (clocks_opt[:, None] + opt_dists / speed_opt)).ravel()

    # Leave-one-microphone-out cross-validation.
    lomo_errs: list[_Array] = []
    lomo_per_mic: list[float] = []
    lomo_offsets: list[tuple[float, float, float]] = []
    for j in range(n_mics):
        train_idx = np.delete(all_idx, j)
        d_j, c_j, t0_j = _fit_tdoa_subset(
            sources,
            mics,
            arrivals,
            train_idx,
            c0=float(c0),
            estimate_c0=estimate_c0,
            bounds_m=bounds_m,
        )
        pred_dist_j = np.linalg.norm((mics[j] + d_j)[None, :] - sources, axis=-1)
        err_j = arrivals[:, j] - (t0_j + pred_dist_j / c_j)
        lomo_errs.append(err_j)
        lomo_per_mic.append(float(1000.0 * np.median(np.abs(err_j))))
        lomo_offsets.append(tuple(float(v) for v in d_j))
    lomo_all = np.concatenate(lomo_errs)

    def _rmse_ms(v: _Array) -> float:
        return float(1000.0 * np.sqrt(np.mean(v * v)))

    def _med_ms(v: _Array) -> float:
        return float(1000.0 * np.median(np.abs(v)))

    return DirectTDOAResult(
        offset_m=tuple(float(v) for v in offset_opt),
        c0_m_s=float(speed_opt),
        source_clock_offsets_s=tuple(float(v) for v in clocks_opt),
        baseline_rmse_ms=_rmse_ms(base_res),
        baseline_median_abs_ms=_med_ms(base_res),
        in_sample_rmse_ms=_rmse_ms(opt_res),
        in_sample_median_abs_ms=_med_ms(opt_res),
        baseline_lomo_rmse_ms=_rmse_ms(base_lomo_all),
        baseline_lomo_median_abs_ms=_med_ms(base_lomo_all),
        lomo_rmse_ms=_rmse_ms(lomo_all),
        lomo_median_abs_ms=_med_ms(lomo_all),
        lomo_per_mic_median_abs_ms=tuple(lomo_per_mic),
        lomo_offsets_m=tuple(lomo_offsets),
    )


@dataclass(frozen=True)
class ChannelPolarityReport:
    """Cross-frequency polarity and relative group-delay diagnostic (read-only on RIRs)."""

    n_sources: int
    n_microphones: int
    sample_rate_hz: int
    fit_band_hz: tuple[float, float]
    broadband_onset_median_cosine: tuple[float, ...]
    broadband_onset_negative_counts: tuple[int, ...]
    band_median_cosines: dict[str, tuple[float, ...]]
    band_negative_counts: dict[str, tuple[int, ...]]
    estimated_sign: tuple[int, ...]
    estimated_delay_s: tuple[float, ...]
    coherence_raw: tuple[float, ...]
    coherence_fitted: tuple[float, ...]
    flagged_inverted_indices: tuple[int, ...]
    flagged_delayed_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diagnose_channel_polarity(
    rirs: ArrayLike,
    source_positions_m: ArrayLike,
    mic_positions_m: ArrayLike,
    sample_rate_hz: int,
    *,
    c0: float = 343.2,
    bands_hz: Sequence[tuple[float, float]] = DEFAULT_POLARITY_BANDS_HZ,
    fit_band_hz: tuple[float, float] = (140.0, 2500.0),
    max_delay_s: float = 0.0004,
    onset_threshold: float = 0.1,
    onset_window_s: float = 0.0005,
    delay_flag_s: float = 50e-6,
) -> ChannelPolarityReport:
    """Perform a cross-frequency polarity and relative group-delay diagnostic per microphone.

    Compares each microphone against the leave-one-out array consensus using:
      1. Broadband signed direct-arrival onset snippets (0.5 ms default).
      2. Distance-compensated frequency-band inner products across low-frequency wave modes
         (80–500 Hz) through high-frequency bands (up to Nyquist).
      3. Joint ``(sign in {+1, -1}, delay_s)`` coherence maximization over ``fit_band_hz``
         to separate pure 180-degree polarity inversion from combined polarity + channel lag.
    Never modifies the input waveforms.
    """
    if type(sample_rate_hz) is not int or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a positive integer")
    if isinstance(c0, bool) or not np.isfinite(c0) or c0 <= 0.0:
        raise ValueError("c0 must be positive and finite")
    if isinstance(max_delay_s, bool) or not np.isfinite(max_delay_s) or max_delay_s <= 0.0:
        raise ValueError("max_delay_s must be positive and finite")
    x = finite_numbers(rirs, "rirs")
    sources = finite_numbers(source_positions_m, "source_positions_m")
    mics = finite_numbers(mic_positions_m, "mic_positions_m")
    if x.ndim != 3 or not x.size:
        raise ValueError("rirs must have shape [sources, microphones, samples]")
    n_src, n_mic, n_samp = x.shape
    if n_mic < 3:
        raise ValueError("need at least 3 microphones for leave-one-out polarity consensus")
    if sources.shape != (n_src, 3) or mics.shape != (n_mic, 3):
        raise ValueError("source_positions_m and mic_positions_m must match rirs channels")

    # 1. Broadband direct-arrival onset cosines.
    win = max(4, round(onset_window_s * sample_rate_hz))
    mag = np.abs(x)
    peaks = mag.max(axis=-1, keepdims=True)
    if np.any(peaks <= 0.0):
        raise ValueError("every channel must have nonzero peak amplitude")
    starts = np.argmax(mag >= onset_threshold * peaks, axis=-1)
    if np.any(starts + win > n_samp):
        starts = np.minimum(starts, n_samp - win)
    snips = np.take_along_axis(x, starts[..., None] + np.arange(win), axis=-1)
    snip_norms = np.linalg.norm(snips, axis=-1, keepdims=True)
    u_snips = snips / np.maximum(snip_norms, 1e-12)
    other_snips = u_snips.sum(axis=1, keepdims=True) - u_snips
    other_snips = other_snips / np.maximum(
        np.linalg.norm(other_snips, axis=-1, keepdims=True), 1e-12
    )
    onset_cos = np.sum(u_snips * other_snips, axis=-1)  # [S, M]
    onset_med = tuple(float(v) for v in np.median(onset_cos, axis=0))
    onset_neg = tuple(int(v) for v in np.sum(onset_cos < 0.0, axis=0))

    # 2. Distance-compensated cross-frequency band cosines (1 Hz FFT resolution or finer).
    nfft = max(sample_rate_hz, 1 << int(np.ceil(np.log2(max(2, n_samp)))))
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sample_rate_hz))
    nyq = 0.5 * sample_rate_hz
    dists = np.linalg.norm(mics[None, :, :] - sources[:, None, :], axis=-1)  # [S, M]
    spectra = np.fft.rfft(x, n=nfft, axis=-1)  # [S, M, F]

    band_med: dict[str, tuple[float, ...]] = {}
    band_neg: dict[str, tuple[int, ...]] = {}
    for flo, fhi in bands_hz:
        if fhi > nyq or flo >= fhi or flo <= 0.0:
            continue
        mask = (freqs >= flo) & (freqs <= fhi)
        if not np.any(mask):
            continue
        f_sub = freqs[mask]
        h_comp = (
            spectra[:, :, mask]
            * np.exp(2j * np.pi * dists[:, :, None] * f_sub[None, None, :] / float(c0))
            * np.maximum(dists[:, :, None], 1e-4)
        )
        u_band = h_comp / np.maximum(np.linalg.norm(h_comp, axis=-1, keepdims=True), 1e-12)
        s_tot = u_band.sum(axis=1, keepdims=True)
        other = s_tot - u_band
        other = other / np.maximum(np.linalg.norm(other, axis=-1, keepdims=True), 1e-12)
        cos = np.sum((u_band * other.conj()).real, axis=-1)  # [S, M]
        key = f"{int(round(flo))}-{int(round(fhi))}"
        band_med[key] = tuple(float(v) for v in np.median(cos, axis=0))
        band_neg[key] = tuple(int(v) for v in np.sum(cos < 0.0, axis=0))

    # 3. Joint (sign, group delay) coherence fit on fit_band_hz.
    fit_lo = max(float(fit_band_hz[0]), float(freqs[1]))
    fit_hi = min(float(fit_band_hz[1]), 0.95 * nyq)
    if fit_lo >= fit_hi:
        raise ValueError("fit_band_hz does not overlap (0, Nyquist)")
    fit_mask = (freqs >= fit_lo) & (freqs <= fit_hi)
    f_fit = freqs[fit_mask]
    h_fit = (
        spectra[:, :, fit_mask]
        * np.exp(2j * np.pi * dists[:, :, None] * f_fit[None, None, :] / float(c0))
        * np.maximum(dists[:, :, None], 1e-4)
    )
    u_fit = h_fit / np.maximum(np.linalg.norm(h_fit, axis=-1, keepdims=True), 1e-12)

    # First pass identifies strongly inverted channels so they do not pollute other channels' refs.
    raw_ref = u_fit.sum(axis=1, keepdims=True) - u_fit
    prelim_cos = np.median(np.sum((u_fit * raw_ref.conj()).real, axis=-1), axis=0)
    trusted = prelim_cos >= 0.0
    if int(np.sum(trusted)) < 2:
        trusted = np.ones(n_mic, dtype=bool)

    delay_grid = np.linspace(-max_delay_s, max_delay_s, 321, dtype=np.float64)
    phase_grid = np.exp(2j * np.pi * f_fit[None, :] * delay_grid[:, None])  # [D, F]

    est_signs: list[int] = []
    est_delays: list[float] = []
    coh_raw: list[float] = []
    coh_fit: list[float] = []
    for m in range(n_mic):
        ref_mask = trusted.copy()
        ref_mask[m] = False
        if not np.any(ref_mask):
            ref_mask = np.arange(n_mic) != m
        ref = u_fit[:, ref_mask, :].mean(axis=1)  # [S, F]
        cross = np.sum(u_fit[:, m, :] * ref.conj(), axis=0)  # [F]
        denom = float(np.sum(np.abs(cross)))
        if denom <= 0.0:
            est_signs.append(1)
            est_delays.append(0.0)
            coh_raw.append(0.0)
            coh_fit.append(0.0)
            continue
        raw_score = float(np.real(cross.sum()) / denom)
        coh_raw.append(raw_score)
        best_val = -2.0
        best_sign = 1
        best_dt = 0.0
        for sign in (1, -1):
            scores = np.real(sign * (phase_grid @ cross)) / denom
            k = int(np.argmax(scores))
            if float(scores[k]) > best_val:
                best_val = float(scores[k])
                best_sign = sign
                best_dt = float(delay_grid[k])
        # Refine delay around best_dt to 0.5 us precision.
        step = float(delay_grid[1] - delay_grid[0])
        fine = np.linspace(max(-max_delay_s, best_dt - step), min(max_delay_s, best_dt + step), 41)
        fine_scores = np.real(
            best_sign * (np.exp(2j * np.pi * f_fit[None, :] * fine[:, None]) @ cross)
        )
        fine_scores /= denom
        kf = int(np.argmax(fine_scores))
        est_signs.append(best_sign)
        est_delays.append(float(fine[kf]))
        coh_fit.append(float(fine_scores[kf]))

    flagged_inv = tuple(i for i, s in enumerate(est_signs) if s < 0)
    flagged_del = tuple(i for i, d in enumerate(est_delays) if abs(d) >= delay_flag_s)
    return ChannelPolarityReport(
        n_sources=n_src,
        n_microphones=n_mic,
        sample_rate_hz=sample_rate_hz,
        fit_band_hz=(fit_lo, fit_hi),
        broadband_onset_median_cosine=onset_med,
        broadband_onset_negative_counts=onset_neg,
        band_median_cosines=band_med,
        band_negative_counts=band_neg,
        estimated_sign=tuple(est_signs),
        estimated_delay_s=tuple(est_delays),
        coherence_raw=tuple(coh_raw),
        coherence_fitted=tuple(coh_fit),
        flagged_inverted_indices=flagged_inv,
        flagged_delayed_indices=flagged_del,
    )


@dataclass(frozen=True)
class CabinPlacementCandidate:
    """One feasible rigid 3D cabin translation evaluated against air-cavity clearance."""

    translation_m: tuple[float, float, float]
    all_inside: bool
    min_clearance_m: float
    visible_direct_pairs: int | None = None
    total_pairs: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_cabin_array_placement(
    spec: Any,
    source_positions_m: ArrayLike,
    mic_positions_m: ArrayLike,
    translations_m: Sequence[ArrayLike],
    *,
    seats: bool = True,
    occupants: bool = False,
    seed: int = 19,
    c0: float = 343.2,
    check_direct_visibility: bool = False,
) -> list[CabinPlacementCandidate]:
    """Check rigid 3D array translations for air containment, clearance, and direct visibility."""
    from ..geometry.clearance import inspect_points
    from ..geometry.interior import build_cabin
    from ..solvers.visibility import direct_visibility

    sources = finite_numbers(source_positions_m, "source_positions_m")
    mics = finite_numbers(mic_positions_m, "mic_positions_m")
    if sources.ndim != 2 or sources.shape[1] != 3 or mics.ndim != 2 or mics.shape[1] != 3:
        raise ValueError("source_positions_m and mic_positions_m must be [N, 3] arrays")
    shell = build_cabin(spec, seed=seed, c0=c0, seats=seats, occupants=occupants)

    results: list[CabinPlacementCandidate] = []
    for raw_t in translations_m:
        t = finite_numbers(raw_t, "translation_m")
        if t.shape != (3,):
            raise ValueError("each translation must be a 3-element XYZ vector")
        s_shifted = sources + t[None, :]
        m_shifted = mics + t[None, :]
        pts = np.vstack([s_shifted, m_shifted])
        gaps = inspect_points(shell, spec=spec, positions=pts, c0=c0)
        min_clr = float(min(g.gap_m for g in gaps))
        inside = bool(min_clr > 0.0)
        vis_count: int | None = None
        tot_pairs: int | None = None
        if check_direct_visibility and inside:
            tot_pairs = len(sources) * len(mics)
            vis = direct_visibility(
                shell,
                spec=spec,
                source_positions=s_shifted,
                receiver_positions=m_shifted,
                source_radii_m=np.zeros(len(s_shifted), dtype=np.float64),
                receiver_radii_m=np.zeros(len(m_shifted), dtype=np.float64),
                c0=c0,
            )
            vis_count = int(np.sum(vis.visible))
        results.append(
            CabinPlacementCandidate(
                translation_m=(float(t[0]), float(t[1]), float(t[2])),
                all_inside=inside,
                min_clearance_m=min_clr,
                visible_direct_pairs=vis_count,
                total_pairs=tot_pairs,
            )
        )
    return results


@dataclass(frozen=True)
class ZoneSensitivityEntry:
    """Bounded SI sensitivity of one automotive material zone across literature candidates."""

    zone: str
    n_candidates: int
    t60_min_ms_by_hz: dict[str, float]
    t60_max_ms_by_hz: dict[str, float]
    t60_span_ms_by_hz: dict[str, float]
    best_candidate_index: int
    best_rmse_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundedSISensitivityReport:
    """Strict AUTOMOTIVE_SI_LIMITS sensitivity evaluation against measured octave T60 targets."""

    decay_model: DecayModel
    air_absorption: bool
    target_t60_ms_by_hz: dict[str, float]
    baseline_t60_ms_by_hz: dict[str, float]
    baseline_rmse_ms: float
    best_joint_t60_ms_by_hz: dict[str, float]
    best_joint_rmse_ms: float
    best_zone_candidate_indices: dict[str, int]
    remaining_residual_ms_by_hz: dict[str, float]
    zone_sensitivities: tuple[ZoneSensitivityEntry, ...]
    all_candidates_within_si_limits: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _profile_within_si_limits(profile: MaterialProfile) -> bool:
    """Verify every bounded automotive parameter in profile lies within AUTOMOTIVE_SI_LIMITS."""
    raw = profile.to_dict()["surfaces"]
    for key, (lo, hi) in AUTOMOTIVE_SI_LIMITS.items():
        parts = key.split(".")
        tag = parts[0]
        if tag not in raw:
            continue
        node: Any = raw[tag]
        for part in parts[1:]:
            if isinstance(node, list):
                idx = int(part)
                if idx >= len(node):
                    node = None
                    break
                node = node[idx]
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                node = None
                break
        if node is None:
            continue
        val = float(node)
        if not (lo - 1e-12 <= val <= hi + 1e-12):
            return False
    return True


def evaluate_bounded_si_sensitivity(
    volume_m3: float,
    area_by_tag_m2: Mapping[str, float],
    target_octave_t60_s: Mapping[int, float],
    *,
    sample_rate_hz: int = 48000,
    air: Air = Air(c0=343.2),
    decay_model: DecayModel = "two_zone",
    air_absorption: bool = True,
) -> BoundedSISensitivityReport:
    """Evaluate strictly SI-bounded literature material candidates against target octave T60s.

    Every candidate comes directly from ``automotive_material_bounds()`` (preserving per-specimen
    parameter integrity via ``AUTOMOTIVE_ALLOWED_COMBINATIONS`` and verified against
    ``AUTOMOTIVE_SI_LIMITS``). Reports per-zone sensitivity spans, greedy joint best-in-bounds
    fit, and exact remaining unexplained residuals honestly.
    """
    if not target_octave_t60_s:
        raise ValueError("target_octave_t60_s must be nonempty")
    bounds = automotive_material_bounds()
    base = bounds.profiles[0]
    all_within = all(_profile_within_si_limits(p) for p in bounds.profiles)

    eval_hz = sorted(int(hz) for hz in target_octave_t60_s)
    target_ms = {str(hz): float(1000.0 * target_octave_t60_s[hz]) for hz in eval_hz}

    def _predict_t60_ms(prof: MaterialProfile) -> dict[str, float]:
        params = octave_diffuse_parameters(
            volume_m3,
            area_by_tag_m2,
            prof,
            sample_rate_hz=sample_rate_hz,
            air=air,
            decay_model=decay_model,
            air_absorption=air_absorption,
        )
        centers: list[int] = params["center_frequencies_hz"]  # type: ignore[assignment]
        t60_key = "two_zone_t60_s" if decay_model == "two_zone" else "eyring_t60_s"
        vals: list[float] = params[t60_key]  # type: ignore[assignment]
        lookup = {c: 1000.0 * v for c, v in zip(centers, vals, strict=True)}
        return {str(hz): float(lookup[hz]) for hz in eval_hz if hz in lookup}

    def _rmse(pred: Mapping[str, float]) -> float:
        diffs = [pred[str(hz)] - target_ms[str(hz)] for hz in eval_hz if str(hz) in pred]
        return float(np.sqrt(np.mean(np.square(diffs))))

    base_pred = _predict_t60_ms(base)
    base_rmse = _rmse(base_pred)

    # One-zone-at-a-time sensitivity sweep over all exposed zones.
    exposed_zones = [
        tag for tag in sorted(area_by_tag_m2) if area_by_tag_m2[tag] > 0.0 and tag in base.surfaces
    ]
    zone_entries: list[ZoneSensitivityEntry] = []
    zone_cands: dict[str, tuple[int, ...]] = {}

    for zone in exposed_zones:
        cand_indices = bounds.profile_indices(zone)
        zone_cands[zone] = cand_indices
        preds_by_cand: list[tuple[int, dict[str, float], float]] = []
        for idx in cand_indices:
            donor = bounds.profiles[idx]
            merged_sources = {**base.sources, **donor.sources}
            merged_surfaces = {**base.surfaces, zone: donor.surfaces[zone]}
            trial_prof = MaterialProfile(sources=merged_sources, surfaces=merged_surfaces)
            all_within = all_within and _profile_within_si_limits(trial_prof)
            pred = _predict_t60_ms(trial_prof)
            preds_by_cand.append((idx, pred, _rmse(pred)))
        min_by_hz = {
            str(hz): min(p[str(hz)] for _, p, _ in preds_by_cand)
            for hz in eval_hz
            if str(hz) in base_pred
        }
        max_by_hz = {
            str(hz): max(p[str(hz)] for _, p, _ in preds_by_cand)
            for hz in eval_hz
            if str(hz) in base_pred
        }
        span_by_hz = {k: max_by_hz[k] - min_by_hz[k] for k in min_by_hz}
        best_idx, _, best_err = min(preds_by_cand, key=lambda item: item[2])
        zone_entries.append(
            ZoneSensitivityEntry(
                zone=zone,
                n_candidates=len(cand_indices),
                t60_min_ms_by_hz=min_by_hz,
                t60_max_ms_by_hz=max_by_hz,
                t60_span_ms_by_hz=span_by_hz,
                best_candidate_index=best_idx,
                best_rmse_ms=best_err,
            )
        )

    # Monotone coordinate descent over exposed zones strictly within automotive_material_bounds().
    best_indices = {zone: 0 for zone in exposed_zones}
    joint_surfaces = dict(base.surfaces)
    joint_sources = dict(base.sources)
    joint_pred = base_pred
    joint_rmse = base_rmse
    for _ in range(3):
        improved = False
        for zone in exposed_zones:
            cur_best_idx = best_indices[zone]
            cur_best_rmse = joint_rmse
            cur_best_pred = joint_pred
            for idx in zone_cands[zone]:
                if idx == cur_best_idx:
                    continue
                donor = bounds.profiles[idx]
                trial_sources = {**joint_sources, **donor.sources}
                trial_surfaces = {**joint_surfaces, zone: donor.surfaces[zone]}
                trial_prof = MaterialProfile(sources=trial_sources, surfaces=trial_surfaces)
                pred = _predict_t60_ms(trial_prof)
                err = _rmse(pred)
                if err < cur_best_rmse - 1e-12:
                    cur_best_idx = idx
                    cur_best_rmse = err
                    cur_best_pred = pred
            if cur_best_idx != best_indices[zone]:
                donor = bounds.profiles[cur_best_idx]
                joint_sources.update(donor.sources)
                joint_surfaces[zone] = donor.surfaces[zone]
                best_indices[zone] = cur_best_idx
                joint_rmse = cur_best_rmse
                joint_pred = cur_best_pred
                improved = True
        if not improved:
            break

    joint_prof = MaterialProfile(sources=joint_sources, surfaces=joint_surfaces)
    all_within = all_within and _profile_within_si_limits(joint_prof)
    residuals = {k: joint_pred[k] - target_ms[k] for k in joint_pred}

    return BoundedSISensitivityReport(
        decay_model=decay_model,
        air_absorption=air_absorption,
        target_t60_ms_by_hz={k: target_ms[k] for k in joint_pred},
        baseline_t60_ms_by_hz=base_pred,
        baseline_rmse_ms=base_rmse,
        best_joint_t60_ms_by_hz=joint_pred,
        best_joint_rmse_ms=joint_rmse,
        best_zone_candidate_indices=best_indices,
        remaining_residual_ms_by_hz=residuals,
        zone_sensitivities=tuple(zone_entries),
        all_candidates_within_si_limits=all_within,
    )


@dataclass(frozen=True)
class HeldOutSeatSensitivityResult:
    """Bounded SI candidate selection on training seats evaluated on held-out test seats."""

    training_seats: tuple[int, ...]
    test_seats: tuple[int, ...]
    candidate_labels: tuple[str, ...]
    selected_index: int
    selected_label: str
    baseline_train_loss: float
    selected_train_loss: float
    baseline_test_loss: float
    selected_test_loss: float
    test_improvement: float
    per_seat_baseline_loss: tuple[float, ...]
    per_seat_selected_loss: tuple[float, ...]
    all_candidates_within_si_limits: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_heldout_seat_si_sensitivity(
    candidate_predictions: Sequence[ArrayLike],
    measured_spectra: ArrayLike,
    *,
    training_seats: Sequence[int],
    candidate_labels: Sequence[str] | None = None,
    candidate_profiles: Sequence[MaterialProfile] | None = None,
) -> HeldOutSeatSensitivityResult:
    """Select one SI-bounded candidate on training seats and score on held-out seats.

    Uses ``spatial_loss`` and ``fit_candidate`` so a common complex gain/delay per seat and
    frequency cancels. Index 0 is treated as the default baseline profile.
    """
    if not candidate_predictions:
        raise ValueError("candidate_predictions must be nonempty")
    n_cand = len(candidate_predictions)
    labels = (
        tuple(str(x) for x in candidate_labels)
        if candidate_labels is not None
        else tuple(f"candidate_{i}" for i in range(n_cand))
    )
    if len(labels) != n_cand:
        raise ValueError("candidate_labels length must match candidate_predictions")
    within_limits = True
    if candidate_profiles is not None:
        if len(candidate_profiles) != n_cand:
            raise ValueError("candidate_profiles length must match candidate_predictions")
        within_limits = all(_profile_within_si_limits(p) for p in candidate_profiles)

    losses = np.stack([spatial_loss(pred, measured_spectra) for pred in candidate_predictions])
    n_seats = losses.shape[1]
    train_arr = np.asarray(training_seats, dtype=np.intp)
    selected = fit_candidate(losses, training_seats=train_arr)
    test_seats = tuple(i for i in range(n_seats) if i not in set(train_arr.tolist()))

    base_train = float(losses[0, train_arr].mean())
    sel_train = float(losses[selected, train_arr].mean())
    base_test = float(losses[0, list(test_seats)].mean())
    sel_test = float(losses[selected, list(test_seats)].mean())
    return HeldOutSeatSensitivityResult(
        training_seats=tuple(int(i) for i in train_arr.tolist()),
        test_seats=test_seats,
        candidate_labels=labels,
        selected_index=selected,
        selected_label=labels[selected],
        baseline_train_loss=base_train,
        selected_train_loss=sel_train,
        baseline_test_loss=base_test,
        selected_test_loss=sel_test,
        test_improvement=base_test - sel_test,
        per_seat_baseline_loss=tuple(float(v) for v in losses[0]),
        per_seat_selected_loss=tuple(float(v) for v in losses[selected]),
        all_candidates_within_si_limits=within_limits,
    )
