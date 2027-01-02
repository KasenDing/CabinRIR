"""Offline CPU unit tests for 3D TDOA array registration, polarity physics, and bounded SI checks."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("scipy")
import numpy as np

from cabinrir.calibration.registration import (
    diagnose_channel_polarity,
    estimate_direct_tdoa_offset,
    evaluate_bounded_si_sensitivity,
    evaluate_heldout_seat_si_sensitivity,
    extract_direct_onsets_s,
)
from cabinrir.materials.candidates import automotive_material_bounds

pytestmark = pytest.mark.solvers_cpu

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _synthetic_array_geometry() -> tuple[np.ndarray, np.ndarray]:
    sources = np.array(
        [
            [0.85, -0.40, 0.92],
            [0.85, +0.40, 0.92],
            [1.75, -0.42, 0.95],
            [1.75, 0.00, 0.95],
            [1.75, +0.42, 0.95],
            [2.60, -0.40, 0.96],
            [2.60, 0.00, 0.96],
            [2.60, +0.40, 0.96],
        ],
        dtype=np.float64,
    )
    mics = np.array(
        [
            [0.64, -0.42, 1.24],
            [0.64, -0.38, 1.24],
            [0.64, +0.38, 1.24],
            [0.64, +0.42, 1.24],
            [1.50, -0.45, 1.26],
            [1.50, -0.41, 1.26],
            [1.50, +0.41, 1.26],
            [1.50, +0.45, 1.26],
            [2.35, -0.44, 1.25],
            [2.35, -0.40, 1.25],
            [2.35, +0.40, 1.25],
            [2.35, +0.44, 1.25],
            [1.48, 0.00, 1.27],
            [2.30, 0.00, 1.26],
        ],
        dtype=np.float64,
    )
    return sources, mics


def _bandlimited_pulse_rirs(
    sources: np.ndarray,
    mics: np.ndarray,
    sample_rate_hz: int = 24000,
    n_samples: int = 1024,
    c0: float = 343.2,
    mic_signs: np.ndarray | None = None,
    mic_delays_s: np.ndarray | None = None,
    source_clocks_s: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize fractional-delay bandlimited direct-arrival RIRs with known signs and delays."""
    n_src, n_mic = len(sources), len(mics)
    signs = np.ones(n_mic) if mic_signs is None else np.asarray(mic_signs, dtype=np.float64)
    delays = np.zeros(n_mic) if mic_delays_s is None else np.asarray(mic_delays_s, dtype=np.float64)
    clocks = (
        np.full(n_src, 0.008)
        if source_clocks_s is None
        else np.asarray(source_clocks_s, dtype=np.float64)
    )
    t_idx = np.arange(n_samples, dtype=np.float64)
    rirs = np.zeros((n_src, n_mic, n_samples), dtype=np.float64)
    for s in range(n_src):
        for m in range(n_mic):
            dist = float(np.linalg.norm(mics[m] - sources[s]))
            t_arr = clocks[s] + dist / c0 + delays[m]
            u = t_idx - t_arr * sample_rate_hz
            # Smooth windowed sinc pulse (bandlimited, causal away from edge).
            win = np.where(np.abs(u) < 48.0, 0.5 * (1.0 + np.cos(np.pi * u / 48.0)), 0.0)
            rirs[s, m] = signs[m] * np.sinc(0.8 * u) * win / max(dist, 0.05)
    return rirs


def test_estimate_direct_tdoa_offset_recovers_3d_translation_and_lomo_cv() -> None:
    sources, mics = _synthetic_array_geometry()
    true_offset = np.array([0.042, -0.027, 0.031], dtype=np.float64)
    c0 = 343.2
    clocks = np.array([0.005, 0.007, 0.006, 0.009, 0.004, 0.008, 0.0055, 0.0065])
    true_mics = mics + true_offset[None, :]
    dists = np.linalg.norm(true_mics[None, :, :] - sources[:, None, :], axis=-1)
    arrivals = clocks[:, None] + dists / c0

    res = estimate_direct_tdoa_offset(sources, mics, arrivals, c0=c0)
    np.testing.assert_allclose(res.offset_m, true_offset, atol=1e-6)
    assert res.in_sample_rmse_ms < 1e-4
    assert res.lomo_rmse_ms < 1e-4
    assert res.lomo_rmse_ms < 0.01 * res.baseline_lomo_rmse_ms
    assert len(res.lomo_per_mic_median_abs_ms) == len(mics)
    assert len(res.lomo_offsets_m) == len(mics)

    # Also check joint c0 estimation recovers perturbed sound speed accurately.
    true_c0 = 348.5
    arrivals_warm = clocks[:, None] + dists / true_c0
    res_c0 = estimate_direct_tdoa_offset(sources, mics, arrivals_warm, c0=343.2, estimate_c0=True)
    np.testing.assert_allclose(res_c0.offset_m, true_offset, atol=1e-4)
    assert res_c0.c0_m_s == pytest.approx(true_c0, abs=0.05)


def test_extract_direct_onsets_and_tdoa_roundtrip_on_waveforms() -> None:
    sources, mics = _synthetic_array_geometry()
    true_offset = np.array([-0.025, 0.018, -0.020], dtype=np.float64)
    rirs = _bandlimited_pulse_rirs(sources, mics + true_offset[None, :], sample_rate_hz=24000)
    # 0.5 threshold targets the main lobe slope (1 sample at 24 kHz is 14.3 mm).
    onsets = extract_direct_onsets_s(rirs, 24000, threshold_ratio=0.5, subsample=True)
    res = estimate_direct_tdoa_offset(sources, mics, onsets, c0=343.2)
    np.testing.assert_allclose(res.offset_m, true_offset, atol=0.005)
    assert res.lomo_median_abs_ms < res.baseline_lomo_median_abs_ms


def test_diagnose_channel_polarity_detects_m13_inversion_and_group_delay() -> None:
    sources, mics = _synthetic_array_geometry()

    # 1. Clean array -> all +1, ~0 delay.
    clean = _bandlimited_pulse_rirs(sources, mics, sample_rate_hz=24000)
    rep_clean = diagnose_channel_polarity(clean, sources, mics, 24000, c0=343.2)
    assert rep_clean.estimated_sign == (1,) * 14
    assert rep_clean.flagged_inverted_indices == ()
    assert rep_clean.flagged_delayed_indices == ()
    assert min(rep_clean.coherence_fitted) > 0.99

    # 2. Injected M13 (index 12) polarity inversion + 95 us lag (matching real McVAMPIRE physics).
    signs = np.ones(14)
    signs[12] = -1.0
    delays = np.zeros(14)
    delays[12] = 95e-6
    perturbed = _bandlimited_pulse_rirs(
        sources, mics, sample_rate_hz=24000, mic_signs=signs, mic_delays_s=delays
    )
    copy_before = perturbed.copy()
    rep = diagnose_channel_polarity(perturbed, sources, mics, 24000, c0=343.2)
    # Read-only guarantee: input RIRs untouched.
    np.testing.assert_array_equal(perturbed, copy_before)

    assert rep.flagged_inverted_indices == (12,)
    assert 12 in rep.flagged_delayed_indices
    assert rep.estimated_sign[12] == -1
    assert rep.estimated_delay_s[12] == pytest.approx(95e-6, abs=3e-6)
    # Alignment restores coherence from degraded raw value to near 1.0.
    assert rep.coherence_raw[12] < -0.4
    assert rep.coherence_fitted[12] > 0.99
    # Low-frequency wave bands (140-250, 250-500 Hz) clearly show negative cosine on M13.
    assert rep.band_median_cosines["140-250"][12] < -0.9
    assert rep.band_median_cosines["250-500"][12] < -0.9
    # High-frequency 4000-8000 Hz flips cosine back positive because 95 us * 5.26 kHz = 0.5 cycle!
    assert rep.band_median_cosines["4000-8000"][12] > 0.0
    assert rep.broadband_onset_negative_counts[12] == len(sources)


def test_bounded_si_sensitivity_stays_strictly_within_automotive_limits() -> None:
    areas = {
        "carpet": 4.4,
        "headliner": 3.5,
        "glass_windshield": 1.4,
        "glass_side_rear": 4.5,
        "door_panel": 4.8,
        "dashboard_trim": 3.0,
        "seat_fabric": 7.6,
        "occupant": 3.3,
    }
    targets = {1000: 0.090, 2000: 0.089, 4000: 0.085, 8000: 0.082}
    report = evaluate_bounded_si_sensitivity(
        5.19, areas, targets, sample_rate_hz=48000, decay_model="two_zone", air_absorption=True
    )
    assert report.all_candidates_within_si_limits is True
    assert report.best_joint_rmse_ms <= report.baseline_rmse_ms + 1e-9
    assert len(report.zone_sensitivities) == len(areas)
    assert set(report.remaining_residual_ms_by_hz) == {"1000", "2000", "4000", "8000"}
    # Porous zones have non-zero T60 sensitivity span across sourced literature candidates.
    by_zone = {z.zone: z for z in report.zone_sensitivities}
    assert by_zone["headliner"].t60_span_ms_by_hz["2000"] > 0.5
    assert by_zone["seat_fabric"].t60_span_ms_by_hz["2000"] > 0.5


def test_heldout_seat_si_sensitivity_selects_true_candidate() -> None:
    rng = np.random.default_rng(7)
    bounds = automotive_material_bounds()
    true_spec = rng.standard_normal((8, 14, 16)) + 1j * rng.standard_normal((8, 14, 16))
    noisy_bad = true_spec + 0.6 * (
        rng.standard_normal(true_spec.shape) + 1j * rng.standard_normal(true_spec.shape)
    )
    close_good = true_spec + 0.1 * (
        rng.standard_normal(true_spec.shape) + 1j * rng.standard_normal(true_spec.shape)
    )
    res = evaluate_heldout_seat_si_sensitivity(
        [noisy_bad, close_good],
        true_spec,
        training_seats=[0, 2, 4, 6],
        candidate_labels=["default", "alt_si"],
        candidate_profiles=[bounds.profiles[0], bounds.profiles[1]],
    )
    assert res.selected_index == 1
    assert res.selected_label == "alt_si"
    assert res.test_seats == (1, 3, 5, 7)
    assert res.test_improvement > 0.0
    assert res.all_candidates_within_si_limits is True


def test_registration_rejects_invalid_inputs() -> None:
    sources, mics = _synthetic_array_geometry()
    arrivals = np.ones((len(sources), len(mics))) * 0.01
    with pytest.raises(ValueError):
        estimate_direct_tdoa_offset(sources[:1], mics, arrivals[:1])
    with pytest.raises(ValueError):
        estimate_direct_tdoa_offset(sources, mics[:3], arrivals[:, :3])
    with pytest.raises(ValueError):
        estimate_direct_tdoa_offset(sources, mics, arrivals, c0=-1.0)
    with pytest.raises(ValueError):
        diagnose_channel_polarity(np.zeros((2, 4, 64)), sources[:2], mics[:4], 24000)


def test_check_cabin_array_placement_on_mpv_mesh() -> None:
    pytest.importorskip("cadquery")
    from cabinrir.calibration.registration import check_cabin_array_placement
    from cabinrir.geometry import load_cabin_spec

    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    sources = np.array([[0.90, -0.35, 0.90], [1.80, 0.0, 0.95]], dtype=np.float64)
    mics = np.array([[0.70, -0.30, 1.22], [1.50, 0.0, 1.24]], dtype=np.float64)
    out = check_cabin_array_placement(
        spec,
        sources,
        mics,
        translations_m=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.50)],
        seats=True,
        occupants=False,
        check_direct_visibility=True,
    )
    assert out[0].all_inside is True
    assert out[0].min_clearance_m > 0.01
    assert out[0].visible_direct_pairs == 4
    assert out[1].all_inside is False
