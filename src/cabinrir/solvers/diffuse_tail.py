"""Deterministic, causal octave-band diffuse tail aligned to Green's 1/(4*pi) convention."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from math import exp, log, pi

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import butter, sosfilt

from ..materials import Air, MaterialProfile
from .energy_bands import octave_centers

Samples = NDArray[np.float64]


def _validate_inputs(
    volume_m3: float,
    area_by_tag_m2: Mapping[str, float],
    profile: MaterialProfile,
    sample_rate_hz: int,
    duration_s: float,
    seed: int,
) -> tuple[float, dict[str, float]]:
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(profile, MaterialProfile):
        raise ValueError("expected a MaterialProfile")
    if not np.isfinite(volume_m3) or volume_m3 <= 0:
        raise ValueError("volume_m3 must be positive and finite")
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive and finite")
    if not isinstance(area_by_tag_m2, Mapping) or not area_by_tag_m2:
        raise ValueError("area_by_tag_m2 must be a nonempty mapping")
    areas: dict[str, float] = {}
    for tag, area in area_by_tag_m2.items():
        if tag not in profile.surfaces:
            raise ValueError(f"surface tag {tag!r} not in material profile")
        if not np.isfinite(area) or area < 0:
            raise ValueError(f"area for {tag!r} must be finite and nonnegative")
        if area > 0:
            areas[tag] = float(area)
    total_area = sum(areas.values())
    if total_area <= 0:
        raise ValueError("total exposed surface area must be positive")
    return total_area, areas


def _model_frequency_bounds(model: object) -> list[tuple[float, float]]:
    """Collect closed and open validity intervals from a boundary model tree."""
    bounds: list[tuple[float, float]] = []
    closed = getattr(model, "frequency_range_hz", None)
    if closed is not None:
        bounds.append((float(closed[0]), float(closed[1])))
    opened = getattr(model, "open_band_hz", None)
    if opened is not None:
        lo, hi = float(opened[0]), float(opened[1])
        bounds.append((lo * (1.0 + 1e-6), hi * (1.0 - 1e-6)))
    backing = getattr(model, "backing", None)
    if backing is not None:
        bounds.extend(_model_frequency_bounds(backing))
    layers = getattr(model, "layers", None)
    if layers is not None:
        for layer in layers:
            bounds.extend(_model_frequency_bounds(layer))
    return bounds


def _surface_band_bounds(profile: MaterialProfile, tag: str) -> tuple[float, float] | None:
    """Return the intersection of declared impedance frequency bounds for one surface."""
    surface = profile.surfaces[tag]
    lo: float | None = None
    hi: float | None = None
    candidates = _model_frequency_bounds(surface.model)
    for src_id in surface.source_ids(include_scattering=False):
        src_bounds = profile.sources[src_id].frequency_range_hz
        if src_bounds is not None:
            candidates.append((float(src_bounds[0]), float(src_bounds[1])))
    for b_lo, b_hi in candidates:
        lo = b_lo if lo is None else max(lo, b_lo)
        hi = b_hi if hi is None else min(hi, b_hi)
    if lo is None or hi is None or lo > hi:
        return None
    return (lo, hi)


def octave_diffuse_parameters(
    volume_m3: float,
    area_by_tag_m2: Mapping[str, float],
    profile: MaterialProfile,
    *,
    sample_rate_hz: int,
    air: Air = Air(),
) -> dict[str, object]:
    """Compute Eyring decay rates, T60, and total diffuse energy per octave band.

    Uses causal normal-incidence absorption from MaterialProfile at octave centers
    (clamping out-of-band frequencies only to each surface's declared band edge when
    band metadata is narrower than Nyquist, recording any clamped evaluations).
    Total diffuse energy follows Kuttruff's exact relation normalized to the 1/(4*pi*r)
    Green's direct-path convention: E_diff = (1 - alpha_bar) / (pi * S * alpha_bar).
    """
    total_area, areas = _validate_inputs(volume_m3, area_by_tag_m2, profile, sample_rate_hz, 0.1, 0)
    centers = octave_centers(sample_rate_hz)
    mean_free_path_m = 4.0 * volume_m3 / total_area
    alpha_bar: list[float] = []
    scat_bar: list[float] = []
    t60_s: list[float] = []
    decay_rate_s_inv: list[float] = []
    energy_m2: list[float] = []
    band_bounds = {tag: _surface_band_bounds(profile, tag) for tag in areas}
    clamped: dict[str, list[list[float]]] = {}

    for hz in centers:
        weighted_alpha = 0.0
        weighted_scat = 0.0
        for tag, area in areas.items():
            surface = profile.surfaces[tag]
            eval_hz = float(hz)
            bounds = band_bounds[tag]
            if bounds is not None:
                clamped_hz = min(max(eval_hz, bounds[0]), bounds[1])
                if clamped_hz != eval_hz:
                    clamped.setdefault(tag, []).append([eval_hz, clamped_hz])
                eval_hz = clamped_hz
            a_val = float(surface.model.absorption([eval_hz], air=air)[0])
            a_val = min(max(a_val, 1e-4), 0.999)
            weighted_alpha += area * a_val
            weighted_scat += area * float(surface.scattering)
        a_mean = min(max(weighted_alpha / total_area, 1e-4), 0.999)
        s_mean = min(max(weighted_scat / total_area, 0.1), 1.0)
        eyring_exp = -log(1.0 - a_mean)
        delta = air.c0 * eyring_exp / mean_free_path_m
        t60 = 6.0 * log(10.0) / delta
        # Exact diffuse energy integral normalized to p_dir = 1 / (4 * pi * r).
        e_diff = (1.0 - a_mean) / (pi * total_area * a_mean)
        alpha_bar.append(a_mean)
        scat_bar.append(s_mean)
        decay_rate_s_inv.append(delta)
        t60_s.append(t60)
        energy_m2.append(e_diff)

    result: dict[str, object] = {
        "center_frequencies_hz": centers,
        "volume_m3": float(volume_m3),
        "total_area_m2": float(total_area),
        "mean_free_path_m": float(mean_free_path_m),
        "mean_absorption": alpha_bar,
        "mean_scattering": scat_bar,
        "decay_rate_s_inv": decay_rate_s_inv,
        "eyring_t60_s": t60_s,
        "diffuse_energy_m2": energy_m2,
    }
    if clamped:
        result["clamped_evaluations_hz"] = clamped
    return result


def _octave_band_filter(
    center_hz: int, sample_rate_hz: int, *, order: int = 3
) -> NDArray[np.float64]:
    nyq = 0.5 * sample_rate_hz
    low = center_hz / np.sqrt(2.0)
    high = center_hz * np.sqrt(2.0)
    if center_hz <= 125:
        return butter(order, min(high / nyq, 0.98), btype="low", output="sos")
    if high >= 0.98 * nyq:
        return butter(order, max(low / nyq, 1e-4), btype="high", output="sos")
    return butter(order, [low / nyq, high / nyq], btype="band", output="sos")


def _pair_seed(seed: int, src: NDArray[np.float64], rec: NDArray[np.float64]) -> int:
    """Order-invariant deterministic seed keyed on physical (source, receiver) coordinates."""
    pa = tuple(round(float(v) * 1_000_000.0) for v in src)
    pb = tuple(round(float(v) * 1_000_000.0) for v in rec)
    lo, hi = (pa, pb) if pa <= pb else (pb, pa)
    payload = f"{seed}:{lo[0]},{lo[1]},{lo[2]}:{hi[0]},{hi[1]},{hi[2]}".encode()
    return int.from_bytes(sha256(payload).digest(), "little")


def synthesize_diffuse_tail(
    *,
    volume_m3: float,
    area_by_tag_m2: Mapping[str, float],
    profile: MaterialProfile,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    sample_rate_hz: int,
    duration_s: float,
    seed: int,
    air: Air = Air(),
    latency_s: float = 0.015,
    max_specular_order: int = 2,
) -> tuple[Samples, dict[str, object]]:
    """Synthesize a deterministic, reciprocal octave-band diffuse tail in [S, R, T] order.

    Each physical (source, receiver) channel is keyed by (seed, source_idx, receiver_idx)
    so forward and reciprocal solver passes produce identical diffuse tails. The tail
    begins smoothly after the physical direct flight time plus latency_s, weighted by the
    mean scattering fraction during early reflections and transitioning to full diffuse
    energy after the specular mixing time (max_specular_order + 1) * mean_free_path / c0.
    """
    _validate_inputs(volume_m3, area_by_tag_m2, profile, sample_rate_hz, duration_s, seed)
    if not np.isfinite(latency_s) or latency_s < 0:
        raise ValueError("latency_s must be finite and nonnegative")
    if type(max_specular_order) is not int or max_specular_order < 0:
        raise ValueError("max_specular_order must be a nonnegative integer")

    sources = np.asarray(source_positions, dtype=np.float64)
    receivers = np.asarray(receiver_positions, dtype=np.float64)
    if sources.ndim != 2 or sources.shape[1] != 3 or receivers.ndim != 2 or receivers.shape[1] != 3:
        raise ValueError("source_positions and receiver_positions must be [N, 3] arrays")
    if not len(sources) or not len(receivers):
        raise ValueError("expected at least one source and one receiver")

    params = octave_diffuse_parameters(
        volume_m3, area_by_tag_m2, profile, sample_rate_hz=sample_rate_hz, air=air
    )
    centers: list[int] = params["center_frequencies_hz"]  # type: ignore[assignment]
    deltas: list[float] = params["decay_rate_s_inv"]  # type: ignore[assignment]
    energies: list[float] = params["diffuse_energy_m2"]  # type: ignore[assignment]
    scats: list[float] = params["mean_scattering"]  # type: ignore[assignment]
    mfp_m: float = params["mean_free_path_m"]  # type: ignore[assignment]

    n_samples = round(duration_s * sample_rate_hz)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    tau_mix = mfp_m / air.c0
    tau_spec = (max_specular_order + 1) * tau_mix
    sos_bank = [_octave_band_filter(hz, sample_rate_hz) for hz in centers]

    # Measure unit-variance filterbank bandwidth shares via long impulse energy (duration-invariant).
    impulse = np.zeros(8192, dtype=np.float64)
    impulse[0] = 1.0
    band_gains = [float(np.sum(sosfilt(sos, impulse) ** 2)) for sos in sos_bank]
    total_gain = sum(band_gains)

    tail = np.zeros((len(sources), len(receivers), n_samples), dtype=np.float64)
    for s_idx, src in enumerate(sources):
        for r_idx, rec in enumerate(receivers):
            dist = float(np.linalg.norm(rec - src))
            t_start = latency_s + dist / air.c0
            dt_rel = t - t_start
            active = dt_rel > 0.0
            if not np.any(active):
                continue
            # Seed uniquely per unordered physical coordinate pair -> exact physical reciprocity.
            rng = np.random.default_rng(np.random.SeedSequence(_pair_seed(seed, src, rec)))
            white = rng.standard_normal(n_samples)
            t_pos = dt_rel[active]
            # Smooth causal ramp from zero at direct arrival so direct impulse is untouched.
            ramp = 1.0 - np.exp(-t_pos / max(tau_mix, 1e-4))
            # Transition from scattered share s_bar during early specular orders to 1.0 in late tail.
            late_blend = 1.0 - np.exp(-((t_pos / max(tau_spec, 1e-4)) ** 2))

            channel = np.zeros(n_samples, dtype=np.float64)
            for sos, delta, e_diff, s_mean, g_band in zip(
                sos_bank, deltas, energies, scats, band_gains, strict=True
            ):
                band_noise = sosfilt(sos, white)
                # Normalize band_noise to unit variance per sample.
                if g_band <= 0:
                    continue
                band_noise /= np.sqrt(g_band)
                # Band share of total broadband energy so summing bands preserves E_diff(f).
                band_weight = g_band / total_gain
                # Continuous energy density: delta * E_diff * exp(-delta * t) integrates to E_diff.
                # Per-sample variance is density / sample_rate_hz.
                scatter_scale = s_mean + (1.0 - s_mean) * late_blend
                env = np.zeros(n_samples, dtype=np.float64)
                decay = np.exp(-0.5 * delta * t_pos)
                amp = np.sqrt(band_weight * delta * e_diff / sample_rate_hz)
                env[active] = amp * ramp * np.sqrt(scatter_scale) * decay
                channel += env * band_noise
            # Preserve exact energy floor against numerical underflow.
            tail[s_idx, r_idx] = channel

    metadata = {
        **params,
        "seed": seed,
        "latency_s": float(latency_s),
        "max_specular_order": max_specular_order,
        "mixing_time_s": float(tau_mix),
        "specular_transition_s": float(tau_spec),
        "normalization": "green_eyring_octave",
        "early_ramp_factor": float(1.0 - exp(-1.0)),
    }
    return tail, metadata
