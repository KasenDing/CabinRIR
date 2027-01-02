"""Deterministic, causal octave-band diffuse tail aligned to Green's 1/(4*pi) convention."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from hashlib import sha256
from math import exp, log, pi, sqrt
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import butter, sosfilt
from scipy.spatial import SphericalVoronoi
from scipy.special import j1

from ..materials import Air, MaterialProfile
from .energy_bands import octave_centers

if TYPE_CHECKING:
    from ..rendering.sofa import SofaDirectivity

Samples = NDArray[np.float64]
DecayModel = Literal["eyring", "two_zone"]

# Physical zone partition for non-uniform automotive cabin absorption:
# smooth/reflective upper glazing & hard trim vs porous lower seats, carpet & occupants.
UPPER_REFLECTIVE_TAGS: frozenset[str] = frozenset(
    {"glass_windshield", "glass_side_rear", "headliner", "door_panel", "dashboard_trim"}
)
LOWER_POROUS_TAGS: frozenset[str] = frozenset({"seat_fabric", "seat_leather", "carpet", "occupant"})


def _check_positive_scalar(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a positive finite scalar")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return val


def first_order_directivity_factor(alpha: float) -> float:
    """Exact spherical directivity factor Q for D(theta) = alpha + (1 - alpha) cos(theta).

    Integrates |D(theta)|^2 over 4*pi steradians relative to on-axis D(0) = 1:
    Q(alpha) = 1 / (alpha^2 + (1 - alpha)^2 / 3).
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating, np.integer)):
        raise ValueError("alpha must be a finite scalar in [0, 1]")
    a = float(alpha)
    if not np.isfinite(a) or not 0.0 <= a <= 1.0:
        raise ValueError("alpha must be a finite scalar in [0, 1]")
    return float(1.0 / (a * a + ((1.0 - a) ** 2) / 3.0))


def piston_directivity_factor(
    frequencies_hz: ArrayLike,
    radius_m: float,
    *,
    c0: float = 343.0,
    baffled: bool = True,
) -> NDArray[np.float64]:
    """Frequency-dependent directivity factor Q(f) of a circular piston radiator.

    For ``baffled=True`` (door/dashboard loudspeaker in a rigid baffle), uses the exact
    Morse & Ingard hemispherical integral Q(ka) = (ka)^2 / (1 - J_1(2ka) / ka) >= 2.
    For ``baffled=False`` (diffracted human mouth / finite-baffle radiator), transitions
    smoothly from omnidirectional Q(0) = 1 at low ka to piston beaming (ka)^2 at high ka.
    """
    if type(baffled) is not bool:
        raise ValueError("baffled must be a boolean")
    a = _check_positive_scalar(radius_m, "radius_m")
    speed = _check_positive_scalar(c0, "c0")
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size == 0 or not np.isfinite(freqs).all() or np.any(freqs <= 0.0):
        raise ValueError("frequencies_hz must be a nonempty 1-D array of positive finite values")

    ka = 2.0 * pi * freqs * a / speed
    small = ka < 1e-4
    p_front = np.empty_like(ka)
    ka_s = ka[small]
    p_front[small] = 1.0 - (ka_s**2) / 3.0 + (ka_s**4) / 18.0
    ka_l = ka[~small]
    p_front[~small] = np.maximum(2.0 * (1.0 - j1(2.0 * ka_l) / ka_l) / (ka_l**2), 1e-12)
    if baffled:
        return np.maximum(2.0 / p_front, 2.0)
    rear_diffraction = 1.0 / (1.0 + ka**2)
    p_total = 0.5 * (1.0 + rear_diffraction) * p_front
    return np.maximum(1.0 / p_total, 1.0)


def _spherical_solid_angle_weights(directions_xyz: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute nonnegative solid-angle quadrature weights summing to 4*pi steradians."""
    pts = np.asarray(directions_xyz, dtype=np.float64)
    norms = np.linalg.norm(pts, axis=1, keepdims=True)
    pts = pts / norms
    n_pts = len(pts)
    if n_pts == 1:
        return np.array([4.0 * pi], dtype=np.float64)
    centered = pts - pts.mean(axis=0, keepdims=True)
    if n_pts >= 4 and np.linalg.matrix_rank(centered, tol=1e-6) == 3:
        try:
            vor = SphericalVoronoi(pts, radius=1.0, center=np.zeros(3, dtype=np.float64))
            areas = np.asarray(vor.calculate_areas(), dtype=np.float64)
            if np.all(np.isfinite(areas)) and np.all(areas > 0.0):
                return areas * (4.0 * pi / float(np.sum(areas)))
        except Exception:
            pass
    # Coplanar / sparse ring fallback: weight by adjacent angular spacing on the best-fit plane.
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    u = pts @ vh[0]
    v = pts @ vh[1]
    angles = np.arctan2(v, u)
    order = np.argsort(angles)
    sorted_ang = angles[order]
    diffs = np.diff(
        np.concatenate([sorted_ang[-1:] - 2.0 * pi, sorted_ang, sorted_ang[:1] + 2.0 * pi])
    )
    arc = 0.5 * (diffs[:-1] + diffs[1:])
    weights = np.empty(n_pts, dtype=np.float64)
    weights[order] = arc * (4.0 * pi / float(np.sum(arc)))
    return weights


def sofa_directivity_factor(
    pattern: SofaDirectivity,
    frequencies_hz: ArrayLike,
    *,
    reference: Literal["on_axis", "max"] = "on_axis",
) -> NDArray[np.float64]:
    """Compute frequency-dependent directivity factor Q(f) from a SofaDirectivity object.

    Integrates |D(Omega, f)|^2 over 4*pi steradians using spherical Voronoi solid-angle
    quadrature. Frequencies outside the SOFA frequency range are clamped to the nearest
    measured edge, and intermediate frequencies are linearly interpolated in power.
    """
    if reference not in ("on_axis", "max"):
        raise ValueError("reference must be 'on_axis' or 'max'")
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size == 0 or not np.isfinite(freqs).all() or np.any(freqs <= 0.0):
        raise ValueError("frequencies_hz must be a nonempty 1-D array of positive finite values")

    sofa_f = np.asarray(pattern.frequencies_hz, dtype=np.float64)
    mag_sq = np.abs(pattern._ratios) ** 2  # [N_dir, N_freq]
    eval_f = np.clip(freqs, sofa_f[0], sofa_f[-1])
    interp_sq = np.vstack([np.interp(eval_f, sofa_f, row) for row in mag_sq])
    weights = _spherical_solid_angle_weights(pattern.directions_xyz)
    mean_sq = (weights @ interp_sq) / (4.0 * pi)
    if np.any(mean_sq <= 0.0) or not np.isfinite(mean_sq).all():
        raise ValueError("SOFA sphere-averaged power must be positive and finite")
    ref_sq = np.ones_like(mean_sq) if reference == "on_axis" else np.max(interp_sq, axis=0)
    return ref_sq / mean_sq


def hrir_sofa_directivity_factor(
    path: str | Path,
    frequencies_hz: ArrayLike,
    *,
    receiver_index: int = 0,
    reference: Literal["on_axis", "max"] = "max",
) -> NDArray[np.float64]:
    """Compute octave/frequency directivity factor Q(f) from a SimpleFreeFieldHRIR SOFA file.

    Supports standard free-field HRIR files (e.g. MIT KEMAR) by transforming ``Data.IR``
    to power spectra and integrating across measured directions with spherical Voronoi weights.
    """
    import h5py

    if reference not in ("on_axis", "max"):
        raise ValueError("reference must be 'on_axis' or 'max'")
    if type(receiver_index) is not int or receiver_index < 0:
        raise ValueError("receiver_index must be a nonnegative integer")
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size == 0 or not np.isfinite(freqs).all() or np.any(freqs <= 0.0):
        raise ValueError("frequencies_hz must be a nonempty 1-D array of positive finite values")

    with h5py.File(path, "r") as handle:
        conv = handle.attrs.get("Conventions", "")
        if isinstance(conv, bytes):
            conv = conv.decode("utf-8")
        if conv != "SOFA":
            raise ValueError("expected a SOFA file")
        dtype = handle.attrs.get("DataType", "")
        if isinstance(dtype, bytes):
            dtype = dtype.decode("utf-8")
        if dtype != "FIR":
            raise ValueError("expected a FIR HRIR SOFA file (DataType='FIR')")
        ir = np.asarray(handle["Data.IR"][...], dtype=np.float64)
        fs = float(np.asarray(handle["Data.SamplingRate"][...], dtype=np.float64).ravel()[0])
        pos = np.asarray(handle["SourcePosition"][...], dtype=np.float64)
        pos_type = handle["SourcePosition"].attrs.get("Type", "spherical")
        if isinstance(pos_type, bytes):
            pos_type = pos_type.decode("utf-8")

    if ir.ndim != 3 or receiver_index >= ir.shape[1] or fs <= 0.0:
        raise ValueError("invalid Data.IR shape, receiver_index, or Data.SamplingRate")
    if pos_type == "spherical":
        az = np.deg2rad(pos[:, 0])
        el = np.deg2rad(pos[:, 1])
        dirs = np.column_stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))
    else:
        dirs = pos / np.linalg.norm(pos, axis=1, keepdims=True)

    # Zero-pad to at least 4096 taps for smooth octave-center evaluation.
    nfft = max(4096, 1 << int(np.ceil(np.log2(max(2, ir.shape[2])))))
    spec_f = np.fft.rfftfreq(nfft, 1.0 / fs)
    mag_sq = np.abs(np.fft.rfft(ir[:, receiver_index, :], n=nfft, axis=-1)) ** 2
    eval_f = np.clip(freqs, spec_f[1], spec_f[-1])
    interp_sq = np.vstack([np.interp(eval_f, spec_f, row) for row in mag_sq])
    weights = _spherical_solid_angle_weights(dirs)
    mean_sq = (weights @ interp_sq) / (4.0 * pi)
    if np.any(mean_sq <= 0.0) or not np.isfinite(mean_sq).all():
        raise ValueError("HRIR sphere-averaged power must be positive and finite")
    if reference == "max":
        ref_sq = np.max(interp_sq, axis=0)
    else:
        front_idx = int(np.argmin(np.linalg.norm(dirs - np.array([1.0, 0.0, 0.0]), axis=1)))
        ref_sq = interp_sq[front_idx]
    return ref_sq / mean_sq


def iso9613_air_absorption_m_inv(
    frequencies_hz: ArrayLike,
    *,
    temperature_c: float = 20.0,
    relative_humidity_pct: float = 50.0,
    pressure_kpa: float = 101.325,
) -> NDArray[np.float64]:
    """ISO 9613-1 atmospheric acoustic energy attenuation coefficient m(f) in m^-1.

    Satisfies I(x) = I(0) * exp(-m(f) * x), so energy decay rate increases by c0 * m(f).
    """
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size == 0 or not np.isfinite(freqs).all() or np.any(freqs < 0.0):
        raise ValueError("frequencies_hz must be a nonempty 1-D array of nonnegative finite values")
    temp_k = float(temperature_c) + 273.15
    if not np.isfinite(temp_k) or not 200.0 <= temp_k <= 350.0:
        raise ValueError("temperature_c must be finite and within [-73.15, 76.85] C")
    rh = float(relative_humidity_pct)
    if not np.isfinite(rh) or not 0.0 <= rh <= 100.0:
        raise ValueError("relative_humidity_pct must be finite and in [0, 100]")
    p_ratio = _check_positive_scalar(pressure_kpa, "pressure_kpa") / 101.325

    t_ratio = temp_k / 293.15
    t01 = 273.16
    p_sat_ratio = 10.0 ** (-6.8346 * ((t01 / temp_k) ** 1.261) + 4.6151)
    h = rh * p_sat_ratio / p_ratio
    fr_o = p_ratio * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    fr_n = (
        p_ratio
        * (t_ratio**-0.5)
        * (9.0 + 280.0 * h * exp(-4.170 * ((t_ratio ** (-1.0 / 3.0)) - 1.0)))
    )
    f2 = freqs * freqs
    alpha_db_per_m = (
        8.686
        * f2
        * (
            1.84e-11 * (1.0 / p_ratio) * (t_ratio**0.5)
            + (t_ratio**-2.5)
            * (
                0.01275 * exp(-2239.1 / temp_k) / (fr_o + f2 / fr_o)
                + 0.1068 * exp(-3352.0 / temp_k) / (fr_n + f2 / fr_n)
            )
        )
    )
    # Energy attenuation m(f) = (ln(10) / 10) * alpha_dB_per_m.
    return np.maximum(alpha_db_per_m * (log(10.0) / 10.0), 0.0)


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


def _resolve_directivity_q(
    q: float | ArrayLike | None,
    n_channels: int,
    n_bands: int,
    name: str,
) -> NDArray[np.float64]:
    """Broadcast optional directivity factor Q(channel, band) to [n_channels, n_bands]."""
    if q is None:
        return np.ones((n_channels, n_bands), dtype=np.float64)
    if isinstance(q, bool):
        raise ValueError(f"{name} must contain positive finite numbers, not booleans")
    raw = np.asarray(q)
    if raw.dtype == np.bool_ or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain positive finite numbers")
    arr = raw.astype(np.float64, copy=False)
    if not np.isfinite(arr).all() or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain strictly positive finite values")
    if arr.ndim == 0:
        return np.full((n_channels, n_bands), float(arr), dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (n_channels,):
        return np.broadcast_to(arr[:, None], (n_channels, n_bands)).copy()
    if arr.ndim == 2 and arr.shape in ((n_channels, n_bands), (1, n_bands)):
        return np.broadcast_to(arr, (n_channels, n_bands)).copy()
    raise ValueError(
        f"{name} must be a scalar, shape ({n_channels},), (1, {n_bands}), or "
        f"({n_channels}, {n_bands}); got {arr.shape}"
    )


def octave_diffuse_parameters(
    volume_m3: float,
    area_by_tag_m2: Mapping[str, float],
    profile: MaterialProfile,
    *,
    sample_rate_hz: int,
    air: Air = Air(),
    decay_model: DecayModel = "eyring",
    air_absorption: bool = False,
    upper_zone_tags: Collection[str] | None = None,
) -> dict[str, object]:
    """Compute octave-band decay rates, T60, and total diffuse energy.

    Uses causal normal-incidence absorption from MaterialProfile at octave centers
    (clamping out-of-band frequencies only to each surface's declared band edge when
    band metadata is narrower than Nyquist, recording any clamped evaluations).
    Total diffuse energy follows Kuttruff's exact relation normalized to the 1/(4*pi*r)
    Green's direct-path convention: E_diff = (1 - alpha_bar) / (pi * S * alpha_bar).

    When ``decay_model="two_zone"``, partitions surfaces into a smooth/reflective upper
    zone (glazing, headliner, hard trim) and a porous lower zone (seats, carpet, occupants)
    coupled by a symmetric positive-definite energy-exchange operator governed by mean
    surface scattering and low-frequency diffraction transition f_diff = c0 / mfp.
    """
    if decay_model not in ("eyring", "two_zone"):
        raise ValueError("decay_model must be 'eyring' or 'two_zone'")
    if type(air_absorption) is not bool:
        raise ValueError("air_absorption must be a boolean")
    total_area, areas = _validate_inputs(volume_m3, area_by_tag_m2, profile, sample_rate_hz, 0.1, 0)
    centers = octave_centers(sample_rate_hz)
    mean_free_path_m = 4.0 * volume_m3 / total_area
    air_m_inv = (
        iso9613_air_absorption_m_inv(centers)
        if air_absorption
        else np.zeros(len(centers), dtype=np.float64)
    )
    upper_tags = UPPER_REFLECTIVE_TAGS if upper_zone_tags is None else frozenset(upper_zone_tags)

    alpha_bar: list[float] = []
    scat_bar: list[float] = []
    t60_s: list[float] = []
    decay_rate_s_inv: list[float] = []
    energy_m2: list[float] = []
    band_bounds = {tag: _surface_band_bounds(profile, tag) for tag in areas}
    clamped: dict[str, list[list[float]]] = {}

    # Two-zone coupled-cavity outputs (populated only when decay_model == "two_zone").
    s1_area = sum(a for tag, a in areas.items() if tag in upper_tags)
    s2_area = total_area - s1_area
    has_two_zones = decay_model == "two_zone" and s1_area > 0.0 and s2_area > 0.0
    v1_m3 = volume_m3 * (s1_area / total_area)
    v2_m3 = volume_m3 * (s2_area / total_area)
    f_diff_hz = air.c0 / mean_free_path_m
    slow_deltas: list[float] = []
    fast_deltas: list[float] = []
    slow_weights: list[float] = []
    fast_weights: list[float] = []
    two_zone_t60: list[float] = []
    coupling_factors: list[float] = []
    upper_alphas: list[float] = []
    lower_alphas: list[float] = []

    for idx, hz in enumerate(centers):
        weighted_alpha = 0.0
        weighted_scat = 0.0
        w_alpha_1 = 0.0
        w_alpha_2 = 0.0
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
            if tag in upper_tags:
                w_alpha_1 += area * a_val
            else:
                w_alpha_2 += area * a_val

        a_mean = min(max(weighted_alpha / total_area, 1e-4), 0.999)
        s_mean = min(max(weighted_scat / total_area, 0.1), 1.0)
        eyring_exp = -log(1.0 - a_mean)
        delta_air = float(air.c0 * air_m_inv[idx])
        delta = air.c0 * eyring_exp / mean_free_path_m + delta_air
        t60 = 6.0 * log(10.0) / delta
        # Exact diffuse energy integral normalized to p_dir = 1 / (4 * pi * r).
        e_diff = (1.0 - a_mean) / (pi * total_area * a_mean)
        alpha_bar.append(a_mean)
        scat_bar.append(s_mean)
        decay_rate_s_inv.append(delta)
        t60_s.append(t60)
        energy_m2.append(e_diff)

        if decay_model == "two_zone":
            if has_two_zones:
                a1 = min(max(w_alpha_1 / s1_area, 1e-4), 0.999)
                a2 = min(max(w_alpha_2 / s2_area, 1e-4), 0.999)
                d1 = air.c0 * (-log(1.0 - a1)) / mean_free_path_m + delta_air
                d2 = air.c0 * (-log(1.0 - a2)) / mean_free_path_m + delta_air
                # Smooth diffraction-to-scattering coupling: 1 at f << c0/mfp, s_mean at f >> c0/mfp.
                kappa = s_mean + (1.0 - s_mean) / (1.0 + (float(hz) / f_diff_hz) ** 2)
                s_harm = 2.0 * s1_area * s2_area / total_area
                conductance = 0.25 * air.c0 * kappa * s_harm
                g12 = conductance / v1_m3
                g21 = conductance / v2_m3
                # Symmetric positive-definite coupled rate operator H = V^{-1/2} M V^{-1/2}.
                off = -sqrt(g12 * g21)
                h_mat = np.array([[d1 + g12, off], [off, d2 + g21]], dtype=np.float64)
                evals, evecs = np.linalg.eigh(h_mat)
                lam_slow = float(max(evals[0], 1e-6))
                lam_fast = float(max(evals[1], lam_slow))
                f_vec = np.array([sqrt(v1_m3 / volume_m3), sqrt(v2_m3 / volume_m3)])
                c_vec = (evecs.T @ f_vec) ** 2
                e_modes = c_vec / np.array([lam_slow, lam_fast])
                e_sum = float(np.sum(e_modes))
                w_s = float(e_modes[0] / e_sum)
                w_f = float(1.0 - w_s)
                upper_alphas.append(a1)
                lower_alphas.append(a2)
                coupling_factors.append(float(kappa))
                slow_deltas.append(lam_slow)
                fast_deltas.append(lam_fast)
                slow_weights.append(w_s)
                fast_weights.append(w_f)
                two_zone_t60.append(6.0 * log(10.0) / lam_slow)
            else:
                upper_alphas.append(a_mean if s1_area > 0.0 else 0.0)
                lower_alphas.append(a_mean if s2_area > 0.0 else 0.0)
                coupling_factors.append(1.0)
                slow_deltas.append(delta)
                fast_deltas.append(delta)
                slow_weights.append(1.0)
                fast_weights.append(0.0)
                two_zone_t60.append(t60)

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
    if air_absorption:
        result["air_absorption_m_inv"] = [float(x) for x in air_m_inv]
    if decay_model == "two_zone":
        result.update(
            {
                "decay_model": "two_zone",
                "diffraction_transition_hz": float(f_diff_hz),
                "upper_zone_area_m2": float(s1_area),
                "lower_zone_area_m2": float(s2_area),
                "upper_zone_absorption": upper_alphas,
                "lower_zone_absorption": lower_alphas,
                "coupling_factor": coupling_factors,
                "slow_decay_rate_s_inv": slow_deltas,
                "fast_decay_rate_s_inv": fast_deltas,
                "slow_energy_weight": slow_weights,
                "fast_energy_weight": fast_weights,
                "two_zone_t60_s": two_zone_t60,
            }
        )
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
    decay_model: DecayModel = "eyring",
    air_absorption: bool = False,
    upper_zone_tags: Collection[str] | None = None,
    source_directivity_q: float | ArrayLike | None = None,
    receiver_directivity_q: float | ArrayLike | None = None,
) -> tuple[Samples, dict[str, object]]:
    """Synthesize a deterministic, reciprocal octave-band diffuse tail in [S, R, T] order.

    Each physical (source, receiver) channel is keyed by unordered quantized physical
    coordinates so forward and reciprocal solver passes produce identical diffuse tails.
    When ``source_directivity_q`` or ``receiver_directivity_q`` is supplied, band diffuse
    energy scales by ``1 / (Q_s(s, f) * Q_r(r, f))``, preserving exact reciprocity under
    source-receiver exchange. When ``decay_model="two_zone"``, each octave band follows
    the passive bi-exponential upper/lower coupled-cavity decay.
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
        volume_m3,
        area_by_tag_m2,
        profile,
        sample_rate_hz=sample_rate_hz,
        air=air,
        decay_model=decay_model,
        air_absorption=air_absorption,
        upper_zone_tags=upper_zone_tags,
    )
    centers: list[int] = params["center_frequencies_hz"]  # type: ignore[assignment]
    deltas: list[float] = params["decay_rate_s_inv"]  # type: ignore[assignment]
    energies: list[float] = params["diffuse_energy_m2"]  # type: ignore[assignment]
    scats: list[float] = params["mean_scattering"]  # type: ignore[assignment]
    mfp_m: float = params["mean_free_path_m"]  # type: ignore[assignment]

    n_bands = len(centers)
    q_src = _resolve_directivity_q(
        source_directivity_q, len(sources), n_bands, "source_directivity_q"
    )
    q_rec = _resolve_directivity_q(
        receiver_directivity_q, len(receivers), n_bands, "receiver_directivity_q"
    )

    if decay_model == "two_zone":
        slow_deltas: list[float] = params["slow_decay_rate_s_inv"]  # type: ignore[assignment]
        fast_deltas: list[float] = params["fast_decay_rate_s_inv"]  # type: ignore[assignment]
        slow_weights: list[float] = params["slow_energy_weight"]  # type: ignore[assignment]
        fast_weights: list[float] = params["fast_energy_weight"]  # type: ignore[assignment]
    else:
        slow_deltas = deltas
        fast_deltas = deltas
        slow_weights = [1.0] * n_bands
        fast_weights = [0.0] * n_bands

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
            for b_idx, (sos, d_slow, d_fast, w_slow, w_fast, e_diff, s_mean, g_band) in enumerate(
                zip(
                    sos_bank,
                    slow_deltas,
                    fast_deltas,
                    slow_weights,
                    fast_weights,
                    energies,
                    scats,
                    band_gains,
                    strict=True,
                )
            ):
                band_noise = sosfilt(sos, white)
                # Normalize band_noise to unit variance per sample.
                if g_band <= 0:
                    continue
                band_noise /= np.sqrt(g_band)
                # Band share of total broadband energy so summing bands preserves E_diff(f).
                band_weight = g_band / total_gain
                # Directivity-coupled diffuse energy: E_eff = E_diff / (Q_s * Q_r).
                q_prod = float(q_src[s_idx, b_idx] * q_rec[r_idx, b_idx])
                e_eff = e_diff / q_prod
                scatter_scale = s_mean + (1.0 - s_mean) * late_blend
                env = np.zeros(n_samples, dtype=np.float64)
                if decay_model == "eyring":
                    decay = np.exp(-0.5 * d_slow * t_pos)
                    amp = np.sqrt(band_weight * d_slow * e_eff / sample_rate_hz)
                    env[active] = amp * ramp * np.sqrt(scatter_scale) * decay
                else:
                    # Passive bi-exponential density integrates to e_eff over [0, inf).
                    density = w_slow * d_slow * np.exp(-d_slow * t_pos) + w_fast * d_fast * np.exp(
                        -d_fast * t_pos
                    )
                    env[active] = (
                        np.sqrt(band_weight * e_eff * density / sample_rate_hz)
                        * ramp
                        * np.sqrt(scatter_scale)
                    )
                channel += env * band_noise
            tail[s_idx, r_idx] = channel

    metadata: dict[str, object] = {
        **params,
        "seed": seed,
        "latency_s": float(latency_s),
        "max_specular_order": max_specular_order,
        "mixing_time_s": float(tau_mix),
        "specular_transition_s": float(tau_spec),
        "normalization": (
            "green_two_zone_octave" if decay_model == "two_zone" else "green_eyring_octave"
        ),
        "early_ramp_factor": float(1.0 - exp(-1.0)),
    }
    if source_directivity_q is not None:
        metadata["source_directivity_q"] = q_src.tolist()
    if receiver_directivity_q is not None:
        metadata["receiver_directivity_q"] = q_rec.tolist()
    return tail, metadata
