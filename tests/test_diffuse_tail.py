"""Offline tests for deterministic, reciprocal Green-normalized octave-band diffuse tails."""

from pathlib import Path

import pytest

pytest.importorskip("scipy")
import numpy as np

from cabinrir.materials import Air, load_material_profile
from cabinrir.solvers.diffuse_tail import octave_diffuse_parameters, synthesize_diffuse_tail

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
    ):
        with pytest.raises(ValueError):
            synthesize_diffuse_tail(**{**base, **bad})
