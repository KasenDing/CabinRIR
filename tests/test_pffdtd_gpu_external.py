"""Opt-in GPU verification checks against a compiled PFFDTD CUDA executable.

Set CABINRIR_PFFDTD_TRIAL (or CABINRIR_PFFDTD_PYTHON + CABINRIR_PFFDTD_ROOT)
and CABINRIR_PFFDTD_GPU_BIN (plus optional CABINRIR_CUDA_DEVICE, default '0')
to run these tests on an NVIDIA GPU. Skipped cleanly on CPU-only systems.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

if "CABINRIR_PFFDTD_GPU_BIN" not in os.environ:
    pytest.skip(
        "set CABINRIR_PFFDTD_GPU_BIN to a compiled PFFDTD CUDA executable",
        allow_module_level=True,
    )

import numpy as np

from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import load_material_profile
from cabinrir.rendering import hybrid_rir_tensors
from cabinrir.solvers.pffdtd_adapter import simulate_burst, simulate_wave_band
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5
from cabinrir.solvers.wave_gradient import simulate_wave_gradient, simulate_wave_gradient_pair

pytestmark = [pytest.mark.solvers_gpu, pytest.mark.external]

ROOT = Path(__file__).resolve().parents[1]
GPU_BIN = Path(os.environ["CABINRIR_PFFDTD_GPU_BIN"])
CUDA_DEVICE = os.environ.get("CABINRIR_CUDA_DEVICE", "0")
if "CABINRIR_PFFDTD_TRIAL" in os.environ:
    _TRIAL = Path(os.environ["CABINRIR_PFFDTD_TRIAL"])
    PYTHON_BIN = _TRIAL / "env/bin/python"
    PFFDTD_ROOT = _TRIAL / "pffdtd"
else:
    PYTHON_BIN = Path(os.environ["CABINRIR_PFFDTD_PYTHON"])
    PFFDTD_ROOT = Path(os.environ["CABINRIR_PFFDTD_ROOT"])

PROFILE = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
GPU_SETTINGS = dict(
    python_executable=PYTHON_BIN,
    pffdtd_root=PFFDTD_ROOT,
    profile=PROFILE,
    compiled_executable=GPU_BIN,
    cuda_device=CUDA_DEVICE,
)
CPU_SETTINGS = dict(
    python_executable=PYTHON_BIN,
    pffdtd_root=PFFDTD_ROOT,
    profile=PROFILE,
)


def _rel_error_db(a: np.ndarray, b: np.ndarray) -> float:
    rel = np.linalg.norm(a - b, axis=-1) / np.linalg.norm(a, axis=-1)
    worst = float(np.max(rel))
    return float(20.0 * np.log10(worst)) if worst > 0 else -np.inf


@pytest.mark.parametrize("fcc", [False, True])
def test_gpu_double_matches_cpu_and_reciprocity(fcc: bool) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    points = dict(
        source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80]],
        receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
    )
    cpu_fwd = simulate_burst(
        shell, spec=spec, fcc=fcc, direction="forward", **points, **CPU_SETTINGS
    )
    gpu_fwd = simulate_burst(
        shell, spec=spec, fcc=fcc, direction="forward", **points, **GPU_SETTINGS
    )
    gpu_rev = simulate_burst(
        shell, spec=spec, fcc=fcc, direction="reciprocal", **points, **GPU_SETTINGS
    )
    assert gpu_fwd.engine == "PFFDTD CUDA (double)"
    assert gpu_fwd.energy_fraction is None
    assert gpu_fwd.monitor_energy_fraction is not None
    assert np.all((0 <= gpu_fwd.monitor_energy_fraction) & (gpu_fwd.monitor_energy_fraction < 1))
    cpu_vs_gpu = float(
        np.max(
            np.linalg.norm(gpu_fwd.samples - cpu_fwd.samples, axis=-1)
            / np.linalg.norm(cpu_fwd.samples, axis=-1)
        )
    )
    recip_db = _rel_error_db(gpu_fwd.samples, gpu_rev.samples)
    print(f"fcc={fcc}: cpu_vs_gpu={cpu_vs_gpu:.3e}, gpu_reciprocity={recip_db:.2f} dB")
    assert cpu_vs_gpu < 1e-11
    assert recip_db < -40.0


def test_gpu_wave_band_11_branch_16k_48k_reciprocity() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    points = dict(
        source_positions=[[0.81, -0.05, 0.77]],
        receiver_positions=[[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]],
    )
    fwd = simulate_wave_band(
        shell, spec=spec, direction="forward", max_branches=11, **points, **GPU_SETTINGS
    )
    rev = simulate_wave_band(
        shell, spec=spec, direction="reciprocal", max_branches=11, **points, **GPU_SETTINGS
    )
    assert fwd.direction == "forward" and rev.direction == "reciprocal"
    for rate in (16000, 48000):
        a, b = fwd.at_rate(rate), rev.at_rate(rate)
        assert a.shape == b.shape == (1, 2, round(0.080 * rate))
        db = _rel_error_db(a, b)
        print(f"11-branch wave_band {rate} Hz reciprocity: {db:.2f} dB")
        assert db < -40.0


def test_gpu_gradient_and_hybrid_reciprocity(tmp_path: Path) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=343.2)
    points = dict(
        source_positions=[[0.81, -0.05, 0.77], [0.855, 0.05, 0.80]],
        receiver_positions=[[1.24, 0.045, 0.86]],
    )
    fwd = simulate_wave_gradient(shell, spec=spec, direction="forward", **points, **GPU_SETTINGS)
    rev = simulate_wave_gradient(shell, spec=spec, direction="reciprocal", **points, **GPU_SETTINGS)
    for rate in (16000, 48000):
        p_db = _rel_error_db(fwd.pressure.at_rate(rate), rev.pressure.at_rate(rate))
        g_db = _rel_error_db(
            fwd.gradient_at_rate(rate).reshape(2, -1), rev.gradient_at_rate(rate).reshape(2, -1)
        )
        print(f"GPU gradient {rate} Hz reciprocity: pressure={p_db:.2f} dB, grad={g_db:.2f} dB")
        assert p_db < -40.0 and g_db < -40.0

    # Paired gradient + full hybrid HDF5 export at 16 & 48 kHz.
    pair_f = simulate_wave_gradient_pair(
        shell,
        spec=spec,
        direction="forward",
        source_positions=[[0.81, -0.05, 0.77]],
        receiver_positions=[[1.24, 0.045, 0.86]],
        **GPU_SETTINGS,
    )
    pair_r = simulate_wave_gradient_pair(
        shell,
        spec=spec,
        direction="reciprocal",
        source_positions=[[0.81, -0.05, 0.77]],
        receiver_positions=[[1.24, 0.045, 0.86]],
        **GPU_SETTINGS,
    )
    mixed_db = _rel_error_db(
        pair_f.native_mixed_gradient.reshape(1, -1), pair_r.native_mixed_gradient.reshape(1, -1)
    )
    print(f"GPU paired mixed-gradient reciprocity: {mixed_db:.2f} dB")
    assert mixed_db < -40.0

    tensors = hybrid_rir_tensors(
        spec,
        sources=[
            DeviceSpec(position_m=tuple(p), orientation_deg=(0, 0, 0))
            for p in points["source_positions"]
        ],
        receivers=[
            DeviceSpec(
                position_m=tuple(points["receiver_positions"][0]), orientation_deg=(0, 0, 180)
            )
        ],
        occupants=True,
        seed=19,
        ppw=8,
        max_branches=11,
        **GPU_SETTINGS,
    )
    for rate, tensor in tensors.items():
        out = tmp_path / f"gpu_hybrid_{rate}.h5"
        save_hdf5(out, tensor)
        loaded = load_hdf5(out)
        assert loaded.metadata["wave"]["engine"] == "PFFDTD CUDA (double)"
        assert loaded.rirs.shape == (2, 1, round(0.096 * rate))
