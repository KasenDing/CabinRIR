"""Offline tests for 1.5–4.0 kHz crossover alignment, continuity, and hybrid integration."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.materials import load_material_profile
from cabinrir.rendering import EarlyBandResponse, hybrid_rir_tensor
from cabinrir.rendering import hybrid_tensor as hybrid
from cabinrir.solvers.crossover import (
    align_and_combine_bands,
    crossover_continuity,
)

pytestmark = pytest.mark.solvers_cpu

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CABIN = CONFIGS / "vehicles/hatchback.json"
PROFILE = load_material_profile(CONFIGS / "materials/default_automotive_materials.json")


def _shifted_pair(rate: int, delay: float, length: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    arrivals = np.array([[512, 560], [720, 810]])[..., None]
    offsets = np.arange(length) - arrivals
    gains = np.array([[1.0, -0.7], [0.5, 0.8]])[..., None]
    ray = gains * (offsets == 0)
    t = offsets - delay
    wave = gains * np.sinc(t) * np.where(np.abs(t) < 384, np.cos(np.pi * t / 768) ** 4, 0.0)
    return wave, ray


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("fc", [1500, 2500, 4000])
@pytest.mark.parametrize("delay", [-3.375, 0.0, 2.25])
def test_align_and_combine_bands_recovers_sub_sample_delay(
    rate: int, fc: int, delay: float
) -> None:
    wave, ray = _shifted_pair(rate, delay)
    combined, latency, measured = align_and_combine_bands(
        wave,
        ray,
        sample_rate_hz=rate,
        crossover_hz=fc,
        reference_wave=wave[0, 0],
        reference_ray=ray[0, 0],
        max_delay_samples=5.0,
    )
    assert measured == pytest.approx(delay, abs=1e-7)
    expected = np.zeros_like(combined)
    expected[..., latency : latency + ray.shape[-1]] = ray
    np.testing.assert_allclose(combined, expected, rtol=0, atol=2e-5)
    assert np.max(np.abs(np.fft.rfft(combined - expected))) < 3e-5


def test_align_and_combine_bands_rejects_excessive_delay() -> None:
    wave, ray = _shifted_pair(16000, 4.5)
    with pytest.raises(ValueError, match="max_delay_samples"):
        align_and_combine_bands(
            wave,
            ray,
            sample_rate_hz=16000,
            crossover_hz=2500,
            reference_wave=wave[0, 0],
            reference_ray=ray[0, 0],
            max_delay_samples=2.0,
        )
    for bad in (-1.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="max_delay_samples"):
            align_and_combine_bands(
                wave,
                ray,
                sample_rate_hz=16000,
                crossover_hz=2500,
                reference_wave=wave[0, 0],
                reference_ray=ray[0, 0],
                max_delay_samples=bad,
            )


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("fc", [1500, 2500, 4000])
def test_crossover_continuity_detects_alignment_inversion_and_level_match(
    rate: int, fc: int
) -> None:
    wave, ray = _shifted_pair(rate, 2.25)

    # Identical in-phase branches -> ideal continuity.
    ideal = crossover_continuity(ray, ray, sample_rate_hz=rate, crossover_hz=fc)
    assert ideal["crossover_hz"] == float(fc)
    assert ideal["overlap_hz"] == [round(0.8 * fc), round(1.2 * fc)]
    assert ideal["worst_phase_ratio"] > 0.999
    assert -0.05 < ideal["worst_energy_continuity_db"] <= 1e-9
    assert ideal["max_abs_branch_level_diff_db"] < 1e-9
    for row in ideal["channels"]:
        for ch in row:
            assert abs(ch["adjacent_band_step_db"]) < 0.05

    # Inverted phase -> severe phase cancellation at crossover.
    inverted = crossover_continuity(ray, -ray, sample_rate_hz=rate, crossover_hz=fc)
    assert inverted["worst_phase_ratio"] < 1e-3
    assert inverted["worst_energy_continuity_db"] < -0.9

    # Unaligned sub-sample delay -> degraded phase ratio; aligned -> restored.
    unaligned = crossover_continuity(
        wave, ray, sample_rate_hz=rate, crossover_hz=fc, wave_delay_samples=0.0
    )
    aligned = crossover_continuity(
        wave, ray, sample_rate_hz=rate, crossover_hz=fc, wave_delay_samples=2.25
    )
    assert aligned["worst_phase_ratio"] > 0.999
    assert aligned["worst_energy_continuity_db"] > -0.05
    assert aligned["worst_phase_ratio"] > unaligned["worst_phase_ratio"]
    assert aligned["worst_energy_continuity_db"] > unaligned["worst_energy_continuity_db"]


def test_default_wave_design_band_scales_across_crossover_range() -> None:
    assert hybrid._default_wave_design_band(1500) == (200, 2000)
    assert hybrid._default_wave_design_band(2000) == (200, 2600)
    assert hybrid._default_wave_design_band(2500) == (200, 3200)
    assert hybrid._default_wave_design_band(3000) == (200, 3800)
    assert hybrid._default_wave_design_band(4000) == (200, 5000)
    with pytest.raises(ValueError, match="crossover_hz"):
        hybrid._crossover_bounds(1499)
    with pytest.raises(ValueError, match="crossover_hz"):
        hybrid._crossover_bounds(4001)


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("fc", [1500, 2500, 4000])
def test_hybrid_tensor_extended_crossover_diffuse_tail_and_hdf5(
    rate: int, fc: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from cabinrir.geometry import interior
    from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

    spec = load_cabin_spec(CABIN)
    devices = resolve_transducers(spec)
    sources = devices.speaker_layout[:2]
    receivers = devices.mic_array_layout

    fake_report = SimpleNamespace(
        volume_m3=2.6,
        area_by_tag_m2={
            "carpet": 2.4,
            "headliner": 2.2,
            "glass_windshield": 1.6,
            "glass_side_rear": 1.2,
            "door_panel": 2.2,
            "dashboard_trim": 1.3,
            "seat_fabric": 2.8,
        },
    )
    monkeypatch.setattr(
        interior, "build_cabin", lambda *a, **kw: SimpleNamespace(report=fake_report)
    )
    (tmp_path / "python").mkdir(exist_ok=True)
    (tmp_path / "python/engine.py").write_text("# mock pffdtd\n", encoding="utf-8")

    expected_band = hybrid._default_wave_design_band(fc)
    expected_pass = (expected_band[0] + 200, expected_band[1] - 200)
    duration_s = 0.16 if fc == 2500 else 0.08
    n_samples = round(duration_s * rate)
    delay_idx = round(0.015 * rate)
    pressure = np.zeros((2, 2, n_samples), dtype=np.float64)
    pressure[..., delay_idx + 24] = np.array([[0.12, -0.08], [0.09, 0.11]])
    counts = np.ones((2, 2, 3), dtype=np.int64)

    captured_wave: dict[str, Any] = {}

    def fake_wave(shell: object, **kwargs: Any) -> SimpleNamespace:
        captured_wave.update(kwargs)
        return SimpleNamespace(
            direction=kwargs["direction"],
            latency_s=0.015,
            design_band_hz=expected_band,
            passband_hz=expected_pass,
            native_time_step_s=1.0 / (20 * expected_band[1]),
            energy_fraction=np.zeros(2),
            monitor_energy_fraction=None,
            engine="PFFDTD GPU (double)",
            boundary_fits={},
            at_rate=lambda r: pressure,
        )

    def fake_early(shell: object, **kwargs: Any) -> EarlyBandResponse:
        reverse = kwargs["sources"] == receivers
        by_order = np.zeros((2, 2, 3, n_samples), dtype=np.float64)
        by_order[:, :, 0] = pressure.swapaxes(0, 1) if reverse else pressure
        return EarlyBandResponse(by_order, counts, rate, kwargs["design_band_hz"])

    monkeypatch.setattr(hybrid, "simulate_wave_band", fake_wave)
    monkeypatch.setattr(hybrid, "directional_impulses", fake_early)

    forward = hybrid_rir_tensor(
        spec,
        profile=PROFILE,
        sources=sources,
        receivers=receivers,
        sample_rate_hz=rate,
        seed=17,
        python_executable="unused",
        pffdtd_root=tmp_path,
        direction="forward",
        crossover_hz=fc,
        wave_delay_samples=0.5,
        diffuse_tail=True,
        duration_s=duration_s,
    )
    reciprocal = hybrid_rir_tensor(
        spec,
        profile=PROFILE,
        sources=sources,
        receivers=receivers,
        sample_rate_hz=rate,
        seed=17,
        python_executable="unused",
        pffdtd_root=tmp_path,
        direction="reciprocal",
        crossover_hz=fc,
        wave_delay_samples=0.5,
        diffuse_tail=True,
        duration_s=duration_s,
    )
    if fc > 1500:
        assert captured_wave["fmax_hz"] == expected_band[1]
    else:
        assert "fmax_hz" not in captured_wave
    if duration_s != 0.08:
        assert captured_wave["duration_s"] == duration_s
        assert forward.metadata["duration_s"] == duration_s
    else:
        assert "duration_s" not in captured_wave
        assert "duration_s" not in forward.metadata

    # Forward and reciprocal runs produce bit-identical RIRs even with diffuse_tail=True.
    np.testing.assert_array_equal(forward.rirs, reciprocal.rirs)

    out_path = tmp_path / f"hybrid_{rate}_{fc}.h5"
    save_hdf5(out_path, forward)
    loaded = load_hdf5(out_path)
    assert loaded.metadata == forward.metadata
    assert loaded.metadata["crossover_hz"] == fc
    assert loaded.metadata["overlap_hz"] == [round(0.8 * fc), round(1.2 * fc)]
    assert "diffuse_tail" in loaded.metadata
    assert "crossover_continuity" in loaded.metadata
    assert loaded.metadata["diffuse_tail"]["seed"] == 17
    assert loaded.metadata["crossover_continuity"]["wave_delay_samples"] == 0.5


def test_cli_simulate_hybrid_forwards_crossover_and_diffuse_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from cabinrir.__main__ import main
    from cabinrir.solvers.rir_tensor import RIRTensor

    trial = tmp_path / "trial"
    py = trial / "env/bin/python"
    sim = trial / "pffdtd/python/fdtd/sim_fdtd.py"
    for f in (py, sim):
        f.parent.mkdir(parents=True)
        f.touch()
    py.chmod(0o755)

    spec = load_cabin_spec(CABIN)
    meta = dict(
        cabin_spec=spec.to_dict(),
        material_spec=PROFILE.to_dict(),
        seed=7,
        source_positions=[[0, 0, 0]] * 4,
        receiver_positions=[[1, 0, 0]] * 2,
        solver_version="synthetic",
        c0=343.2,
        direction="reciprocal",
        crossover_hz=2500.0,
        latency_samples=368,
        wave={"ppw": 8, "passband_hz": [400, 3000]},
        early={"passband_hz": [400, 6000]},
        max_order=2,
        path_counts=np.zeros((4, 2, 3), dtype=int).tolist(),
        overlap=[[None, None]] * 4,
    )
    solve = Mock(return_value=RIRTensor(np.zeros((4, 2, 1280), dtype=np.float32), 16000, meta))
    monkeypatch.setattr("cabinrir.rendering.hybrid_rir_tensor", solve)

    out_path = tmp_path / "cli_out.h5"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cabinrir",
            "simulate-hybrid",
            str(CABIN),
            "--materials",
            str(CONFIGS / "materials/default_automotive_materials.json"),
            "--trial",
            str(trial),
            "--seed",
            "7",
            "--ppw",
            "8",
            "--crossover-hz",
            "2500",
            "--wave-delay-samples",
            "1.25",
            "--diffuse-tail",
            "--duration-s",
            "0.2",
            "--output",
            str(out_path),
        ],
    )
    main()
    kwargs = solve.call_args.kwargs
    assert kwargs["crossover_hz"] == 2500.0
    assert kwargs["wave_delay_samples"] == 1.25
    assert kwargs["diffuse_tail"] is True
    assert kwargs["duration_s"] == 0.2
    assert out_path.exists()


def test_hybrid_tensor_two_zone_directivity_q_reciprocity_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from cabinrir.geometry import interior
    from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

    spec = load_cabin_spec(CABIN)
    devices = resolve_transducers(spec)
    sources = devices.speaker_layout[:2]
    receivers = devices.mic_array_layout

    fake_report = SimpleNamespace(
        volume_m3=5.19,
        area_by_tag_m2={
            "carpet": 4.4,
            "headliner": 3.5,
            "glass_windshield": 1.4,
            "glass_side_rear": 4.5,
            "door_panel": 4.8,
            "dashboard_trim": 3.0,
            "seat_fabric": 7.6,
            "occupant": 3.3,
        },
    )
    monkeypatch.setattr(
        interior, "build_cabin", lambda *a, **kw: SimpleNamespace(report=fake_report)
    )
    (tmp_path / "python").mkdir(exist_ok=True)
    (tmp_path / "python/engine.py").write_text("# mock pffdtd\n", encoding="utf-8")

    rate = 16000
    n_samples = round(0.12 * rate)
    delay_idx = round(0.015 * rate)
    pressure = np.zeros((2, 2, n_samples), dtype=np.float64)
    pressure[..., delay_idx + 24] = np.array([[0.12, -0.08], [0.09, 0.11]])
    counts = np.ones((2, 2, 3), dtype=np.int64)

    def fake_wave(shell: object, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            direction=kwargs["direction"],
            latency_s=0.015,
            design_band_hz=(200, 2000),
            passband_hz=(400, 1800),
            native_time_step_s=1.0 / 40000.0,
            energy_fraction=np.zeros(2),
            monitor_energy_fraction=None,
            engine="PFFDTD GPU (double)",
            boundary_fits={},
            at_rate=lambda r: pressure,
        )

    def fake_early(shell: object, **kwargs: Any) -> EarlyBandResponse:
        reverse = kwargs["sources"] == receivers
        by_order = np.zeros((2, 2, 3, n_samples), dtype=np.float64)
        by_order[:, :, 0] = pressure.swapaxes(0, 1) if reverse else pressure
        return EarlyBandResponse(by_order, counts, rate, kwargs["design_band_hz"])

    monkeypatch.setattr(hybrid, "simulate_wave_band", fake_wave)
    monkeypatch.setattr(hybrid, "directional_impulses", fake_early)

    fwd = hybrid_rir_tensor(
        spec,
        profile=PROFILE,
        sources=sources,
        receivers=receivers,
        sample_rate_hz=rate,
        seed=23,
        python_executable="unused",
        pffdtd_root=tmp_path,
        direction="forward",
        diffuse_tail=True,
        diffuse_decay_model="two_zone",
        diffuse_air_absorption=True,
        source_directivity_q=[3.0, 2.5],
        receiver_directivity_q=[2.0, 1.5],
        duration_s=0.12,
    )
    rec = hybrid_rir_tensor(
        spec,
        profile=PROFILE,
        sources=sources,
        receivers=receivers,
        sample_rate_hz=rate,
        seed=23,
        python_executable="unused",
        pffdtd_root=tmp_path,
        direction="reciprocal",
        diffuse_tail=True,
        diffuse_decay_model="two_zone",
        diffuse_air_absorption=True,
        source_directivity_q=[3.0, 2.5],
        receiver_directivity_q=[2.0, 1.5],
        duration_s=0.12,
    )
    np.testing.assert_array_equal(fwd.rirs, rec.rirs)
    dtail = fwd.metadata["diffuse_tail"]
    assert dtail["decay_model"] == "two_zone"
    assert "air_absorption_m_inv" in dtail
    assert "source_directivity_q" in dtail
    assert "receiver_directivity_q" in dtail

    out_h5 = tmp_path / "two_zone.h5"
    save_hdf5(out_h5, fwd)
    loaded = load_hdf5(out_h5)
    assert loaded.metadata == fwd.metadata
    np.testing.assert_array_equal(loaded.rirs, fwd.rirs)
