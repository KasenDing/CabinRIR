"""Offline tests for deterministic, reciprocal Green-normalized octave-band diffuse tails."""

from pathlib import Path

import pytest

pytest.importorskip("scipy")
import numpy as np

from cabinrir.materials import Air, load_material_profile
from cabinrir.solvers.diffuse_tail import (
    first_order_directivity_factor,
    hrir_sofa_directivity_factor,
    iso9613_air_absorption_m_inv,
    octave_diffuse_parameters,
    piston_directivity_factor,
    sofa_directivity_factor,
    synthesize_diffuse_tail,
)

pytestmark = pytest.mark.solvers_cpu

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ILLUSTRATIVE = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")
AUTOMOTIVE = load_material_profile(CONFIGS / "materials/default_automotive_materials.json")

SAMPLE_AREAS = {
    "carpet": 2.4,
    "headliner": 2.2,
    "glass_windshield": 1.6,
    "glass_side_rear": 1.2,
    "door_panel": 2.5,
    "dashboard_trim": 1.4,
    "seat_fabric": 3.0,
}


@pytest.mark.parametrize("rate, expected_bands", [(16000, 7), (48000, 8)])
@pytest.mark.parametrize("profile", [ILLUSTRATIVE, AUTOMOTIVE])
def test_octave_diffuse_parameters_physical_bounds(
    rate: int, expected_bands: int, profile: object
) -> None:
    params = octave_diffuse_parameters(2.8, SAMPLE_AREAS, profile, sample_rate_hz=rate)
    centers = params["center_frequencies_hz"]
    assert len(centers) == expected_bands
    assert centers[0] == 125 and centers[-1] == (8000 if rate == 16000 else 16000)
    assert params["total_area_m2"] == pytest.approx(sum(SAMPLE_AREAS.values()))
    assert params["mean_free_path_m"] == pytest.approx(4.0 * 2.8 / sum(SAMPLE_AREAS.values()))

    for alpha, t60, delta, e_diff in zip(
        params["mean_absorption"],
        params["eyring_t60_s"],
        params["decay_rate_s_inv"],
        params["diffuse_energy_m2"],
        strict=True,
    ):
        assert 0.0 < alpha < 1.0
        assert 0.01 < t60 < 2.0
        assert delta > 0.0 and e_diff > 0.0
        expected_e = (1.0 - alpha) / (np.pi * sum(SAMPLE_AREAS.values()) * alpha)
        assert e_diff == pytest.approx(expected_e, rel=1e-12)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_diffuse_tail_determinism_reciprocity_and_causality(rate: int) -> None:
    sources = np.array([[0.45, -0.55, 0.42], [1.65, 0.52, 0.48]])
    receivers = np.array([[1.05, -0.32, 1.02], [1.05, 0.32, 1.02], [1.85, 0.0, 0.98]])
    air = Air(c0=343.2)
    latency_s = 0.015

    tail_a, meta_a = synthesize_diffuse_tail(
        volume_m3=2.8,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=AUTOMOTIVE,
        source_positions=sources,
        receiver_positions=receivers,
        sample_rate_hz=rate,
        duration_s=0.080,
        seed=42,
        air=air,
        latency_s=latency_s,
        max_specular_order=2,
    )
    tail_b, meta_b = synthesize_diffuse_tail(
        volume_m3=2.8,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=AUTOMOTIVE,
        source_positions=sources,
        receiver_positions=receivers,
        sample_rate_hz=rate,
        duration_s=0.080,
        seed=42,
        air=air,
        latency_s=latency_s,
        max_specular_order=2,
    )
    assert tail_a.shape == (2, 3, round(0.080 * rate))
    assert np.isfinite(tail_a).all()
    np.testing.assert_array_equal(tail_a, tail_b)
    assert meta_a == meta_b

    # Different seed produces distinct waveforms with identical statistical metadata (except seed).
    tail_diff, meta_diff = synthesize_diffuse_tail(
        volume_m3=2.8,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=AUTOMOTIVE,
        source_positions=sources,
        receiver_positions=receivers,
        sample_rate_hz=rate,
        duration_s=0.080,
        seed=43,
        air=air,
        latency_s=latency_s,
        max_specular_order=2,
    )
    assert not np.allclose(tail_a, tail_diff)
    assert meta_diff["seed"] == 43

    # Exact physical reciprocity when sources and receivers are swapped.
    tail_rev, _ = synthesize_diffuse_tail(
        volume_m3=2.8,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=AUTOMOTIVE,
        source_positions=receivers,
        receiver_positions=sources,
        sample_rate_hz=rate,
        duration_s=0.080,
        seed=42,
        air=air,
        latency_s=latency_s,
        max_specular_order=2,
    )
    np.testing.assert_array_equal(tail_a, tail_rev.swapaxes(0, 1))

    # Strict causality: zero on or before direct flight time + latency_s.
    t = np.arange(tail_a.shape[-1], dtype=np.float64) / rate
    for s_idx, src in enumerate(sources):
        for r_idx, rec in enumerate(receivers):
            t_start = latency_s + float(np.linalg.norm(rec - src)) / air.c0
            before = t <= t_start
            assert np.all(tail_a[s_idx, r_idx, before] == 0.0)
            assert np.any(tail_a[s_idx, r_idx, ~before] != 0.0)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_diffuse_tail_energy_matches_green_eyring_target(rate: int) -> None:
    """Ensemble energy over a long fully-scattered tail tracks Kuttruff's E_diff."""
    data = AUTOMOTIVE.to_dict()
    for surface in data["surfaces"].values():
        surface["scattering"] = 1.0
    from cabinrir.materials import MaterialProfile

    diffuse_profile = MaterialProfile.from_dict(data)
    params = octave_diffuse_parameters(2.8, SAMPLE_AREAS, diffuse_profile, sample_rate_hz=rate)
    # Expected broadband energy lies within the min/max octave E_diff bounds.
    e_min = min(params["diffuse_energy_m2"])
    e_max = max(params["diffuse_energy_m2"])

    energies = []
    for seed in range(12):
        tail, _ = synthesize_diffuse_tail(
            volume_m3=2.8,
            area_by_tag_m2=SAMPLE_AREAS,
            profile=diffuse_profile,
            source_positions=[[0.5, 0.0, 0.5]],
            receiver_positions=[[1.2, 0.0, 1.0]],
            sample_rate_hz=rate,
            duration_s=0.5,
            seed=seed,
            latency_s=0.0,
            max_specular_order=0,
        )
        energies.append(float(np.sum(tail**2)))
    mean_energy = float(np.mean(energies))
    # Causal ramp removes only the first ~tau_mix (~2 ms) fraction of energy.
    assert 0.5 * e_min <= mean_energy <= 1.2 * e_max


def test_diffuse_tail_rejects_invalid_inputs() -> None:
    base = dict(
        volume_m3=2.8,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=ILLUSTRATIVE,
        source_positions=[[0.5, 0.0, 0.5]],
        receiver_positions=[[1.2, 0.0, 1.0]],
        sample_rate_hz=16000,
        duration_s=0.08,
        seed=0,
    )
    for bad in (
        {"sample_rate_hz": 24000},
        {"seed": -1},
        {"seed": True},
        {"volume_m3": 0.0},
        {"duration_s": -0.1},
        {"area_by_tag_m2": {"nonexistent": 1.0}},
        {"area_by_tag_m2": {"carpet": 0.0}},
        {"area_by_tag_m2": {"carpet": -1.0}},
        {"latency_s": -0.01},
        {"max_specular_order": -1},
        {"max_specular_order": True},
        {"source_positions": [[0.5, 0.0]]},
        {"receiver_positions": []},
        {"decay_model": "invalid"},
        {"air_absorption": 1},
        {"source_directivity_q": 0.0},
        {"receiver_directivity_q": -2.0},
        {"source_directivity_q": True},
    ):
        with pytest.raises(ValueError):
            synthesize_diffuse_tail(**{**base, **bad})


def test_directivity_factors_analytic_and_sofa(tmp_path: Path) -> None:
    # First-order analytical Q(alpha) exact values.
    assert first_order_directivity_factor(1.0) == pytest.approx(1.0, rel=1e-12)
    assert first_order_directivity_factor(0.5) == pytest.approx(3.0, rel=1e-12)
    assert first_order_directivity_factor(0.25) == pytest.approx(4.0, rel=1e-12)
    assert first_order_directivity_factor(0.0) == pytest.approx(3.0, rel=1e-12)
    for bad in (-0.1, 1.1, True, float("nan")):
        with pytest.raises(ValueError):
            first_order_directivity_factor(bad)  # type: ignore[arg-type]

    # Circular piston directivity: baffled >= 2, unbaffled >= 1, strictly monotonic at high ka.
    freqs = np.array([1.0, 250.0, 1000.0, 2000.0, 4000.0, 8000.0])
    q_baf = piston_directivity_factor(freqs, radius_m=0.04, c0=343.2, baffled=True)
    q_unb = piston_directivity_factor(freqs, radius_m=0.025, c0=343.2, baffled=False)
    assert q_baf[0] == pytest.approx(2.0, rel=1e-4)
    assert q_unb[0] == pytest.approx(1.0, rel=1e-4)
    assert np.all(np.diff(q_baf) > 0.0)
    assert np.all(np.diff(q_unb) > 0.0)
    assert q_baf[-1] > 10.0 and q_unb[-1] > 10.0

    # SOFA directivity factor on a regular Fibonacci spherical grid matches analytic cardioid Q=3.
    from cabinrir.rendering.sofa import SofaDirectivity

    n_pts = 200
    idx = np.arange(n_pts, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / n_pts
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * idx
    dirs = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))
    dirs[0] = np.array([1.0, 0.0, 0.0])
    sofa_freqs = np.array([500.0, 1000.0, 4000.0])
    # Cardioid pattern along +X: D = 0.5 + 0.5 * x -> analytic Q = 3.0.
    ratios = (0.5 + 0.5 * dirs[:, 0])[:, None] * np.ones((1, len(sofa_freqs)), dtype=np.complex128)
    pat = SofaDirectivity("source", sofa_freqs, dirs, ratios)
    q_sofa = sofa_directivity_factor(pat, [500.0, 1000.0, 2000.0, 4000.0])
    np.testing.assert_allclose(q_sofa, 3.0, rtol=0.03)

    # Synthetic SimpleFreeFieldHRIR SOFA file directivity factor.
    h5py = pytest.importorskip("h5py")
    hrir_path = tmp_path / "synth_hrir.sofa"
    fs = 48000.0
    ir = np.zeros((n_pts, 2, 128), dtype=np.float64)
    # Channel 0: cardioid along +X; channel 1: omni.
    ir[:, 0, 16] = 0.5 + 0.5 * dirs[:, 0]
    ir[:, 1, 16] = 1.0
    az_deg = np.rad2deg(np.arctan2(dirs[:, 1], dirs[:, 0]))
    el_deg = np.rad2deg(np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0)))
    sph = np.column_stack((az_deg, el_deg, np.ones(n_pts)))
    with h5py.File(hrir_path, "w") as handle:
        handle.attrs["Conventions"] = "SOFA"
        handle.attrs["DataType"] = "FIR"
        handle.create_dataset("Data.IR", data=ir)
        handle.create_dataset("Data.SamplingRate", data=np.array([fs]))
        ds = handle.create_dataset("SourcePosition", data=sph)
        ds.attrs["Type"] = "spherical"
    q_hrir_0 = hrir_sofa_directivity_factor(hrir_path, [1000.0, 4000.0], receiver_index=0)
    q_hrir_1 = hrir_sofa_directivity_factor(hrir_path, [1000.0, 4000.0], receiver_index=1)
    np.testing.assert_allclose(q_hrir_0, 3.0, rtol=0.03)
    np.testing.assert_allclose(q_hrir_1, 1.0, rtol=1e-6)


def test_iso9613_air_absorption_physical_values() -> None:
    m = iso9613_air_absorption_m_inv([500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0])
    assert np.all(m > 0.0)
    assert np.all(np.diff(m) > 0.0)
    # Standard 20 C, 50% RH textbook values: ~0.0011 m^-1 @ 1 kHz, ~0.024 m^-1 @ 8 kHz.
    assert 0.0005 < m[1] < 0.0025
    assert 0.015 < m[4] < 0.035


@pytest.mark.parametrize("rate", [16000, 48000])
def test_two_zone_diffuse_tail_physics_uniform_limit_and_directivity_reciprocity(rate: int) -> None:
    # 1. Non-uniform automotive cabin yields slower 2-8 kHz two-zone T60 than uniform Eyring.
    eyr = octave_diffuse_parameters(5.19, SAMPLE_AREAS, AUTOMOTIVE, sample_rate_hz=rate)
    tz = octave_diffuse_parameters(
        5.19, SAMPLE_AREAS, AUTOMOTIVE, sample_rate_hz=rate, decay_model="two_zone"
    )
    tz_air = octave_diffuse_parameters(
        5.19,
        SAMPLE_AREAS,
        AUTOMOTIVE,
        sample_rate_hz=rate,
        decay_model="two_zone",
        air_absorption=True,
    )
    centers = tz["center_frequencies_hz"]
    for hz in (2000, 4000, 8000):
        idx = centers.index(hz)
        assert tz["two_zone_t60_s"][idx] > eyr["eyring_t60_s"][idx] * 1.3
        assert tz_air["two_zone_t60_s"][idx] < tz["two_zone_t60_s"][idx]
        assert tz["slow_energy_weight"][idx] + tz["fast_energy_weight"][idx] == pytest.approx(1.0)
        assert 0.0 < tz["slow_decay_rate_s_inv"][idx] <= tz["fast_decay_rate_s_inv"][idx]

    # 2. Uniform-absorption limit: single-zone surface set collapses identically to Eyring.
    uni_eyr = octave_diffuse_parameters(
        2.8, {"carpet": 14.0}, AUTOMOTIVE, sample_rate_hz=rate, decay_model="eyring"
    )
    uni_tz = octave_diffuse_parameters(
        2.8, {"carpet": 14.0}, AUTOMOTIVE, sample_rate_hz=rate, decay_model="two_zone"
    )
    np.testing.assert_allclose(uni_tz["two_zone_t60_s"], uni_eyr["eyring_t60_s"], rtol=1e-12)

    # 3. Exact physical reciprocity with asymmetric source/receiver Q(s, f), Q(r, f).
    sources = np.array([[0.45, -0.55, 0.42], [1.65, 0.52, 0.48]])
    receivers = np.array([[1.05, -0.32, 1.02], [1.05, 0.32, 1.02], [1.85, 0.0, 0.98]])
    n_bands = len(centers)
    q_s = np.vstack(
        [
            piston_directivity_factor(centers, 0.05, baffled=True),
            piston_directivity_factor(centers, 0.03, baffled=False),
        ]
    )
    q_r = np.full((3, n_bands), 3.0)
    q_r[2] = 1.5

    fwd, meta_fwd = synthesize_diffuse_tail(
        volume_m3=5.19,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=AUTOMOTIVE,
        source_positions=sources,
        receiver_positions=receivers,
        sample_rate_hz=rate,
        duration_s=0.12,
        seed=99,
        decay_model="two_zone",
        air_absorption=True,
        source_directivity_q=q_s,
        receiver_directivity_q=q_r,
    )
    rev, _ = synthesize_diffuse_tail(
        volume_m3=5.19,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=AUTOMOTIVE,
        source_positions=receivers,
        receiver_positions=sources,
        sample_rate_hz=rate,
        duration_s=0.12,
        seed=99,
        decay_model="two_zone",
        air_absorption=True,
        source_directivity_q=q_r,
        receiver_directivity_q=q_s,
    )
    np.testing.assert_array_equal(fwd, rev.swapaxes(0, 1))
    assert meta_fwd["normalization"] == "green_two_zone_octave"

    # 4. Directivity Q scaling reduces diffuse energy by exact factor 1 / (Q_s * Q_r).
    omni, _ = synthesize_diffuse_tail(
        volume_m3=5.19,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=AUTOMOTIVE,
        source_positions=sources[:1],
        receiver_positions=receivers[:1],
        sample_rate_hz=rate,
        duration_s=0.12,
        seed=99,
        decay_model="two_zone",
        air_absorption=True,
    )
    dir_q, _ = synthesize_diffuse_tail(
        volume_m3=5.19,
        area_by_tag_m2=SAMPLE_AREAS,
        profile=AUTOMOTIVE,
        source_positions=sources[:1],
        receiver_positions=receivers[:1],
        sample_rate_hz=rate,
        duration_s=0.12,
        seed=99,
        decay_model="two_zone",
        air_absorption=True,
        source_directivity_q=4.0,
        receiver_directivity_q=2.0,
    )
    # Amplitude scales by 1/sqrt(4*2), energy by 1/8 (-9.03 dB).
    np.testing.assert_allclose(dir_q, omni / np.sqrt(8.0), rtol=1e-12, atol=1e-15)
