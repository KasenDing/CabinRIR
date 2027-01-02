"""Offline CPU-only unit tests for PFFDTD CUDA build helpers and compiled solver handoff."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu
from cabinrir.solvers import _wave_signal as wave
from cabinrir.solvers.pffdtd_adapter import (
    _read_response,
    required_clearance_m,
    simulate_burst,
    simulate_wave_band,
)
from cabinrir.solvers.pffdtd_cuda import (
    CudaDeviceInfo,
    binary_name,
    build_pffdtd_binary,
    cuda_device_spec,
    detect_engine_label,
    find_pffdtd_binary,
    parse_cuda_devices,
    parse_nvidia_smi_csv,
    patch_gpu_engine_for_cuda13,
    query_cuda_devices,
    resolve_pffdtd_binary,
    select_idle_cuda_devices,
    target_for_precision,
)

pytestmark = [pytest.mark.solvers_cpu, pytest.mark.solvers_gpu]

ROOT = Path(__file__).resolve().parents[1]
SOURCES = np.array([[0.65, 0.1, 0.7], [1.1, -0.15, 0.5]])
RECEIVERS = np.array([[1.75, -0.2, 0.7], [1.8, 0.1, 0.5]])


def _make_executable(path: Path) -> Path:
    path.write_bytes(b"#!/bin/sh\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_cuda_device_spec_validation() -> None:
    assert cuda_device_spec(0) == "0"
    assert cuda_device_spec(2) == "2"
    assert cuda_device_spec("2") == "2"
    assert cuda_device_spec("02,3") == "2,3"
    for bad in (-1, True, False, "", " ", "2, ", "gpu0", "2,-1", "2;rm"):
        with pytest.raises(ValueError):
            cuda_device_spec(bad)  # type: ignore[arg-type]


def test_multi_gpu_device_and_precision_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert parse_cuda_devices(2) == ("2",)
    assert parse_cuda_devices("0,2,3") == ("0", "2", "3")
    assert parse_cuda_devices([0, "02", 5]) == ("0", "2", "5")
    for bad in ([], True, "2,2", [1, "1"], "bad"):
        with pytest.raises(ValueError):
            parse_cuda_devices(bad)  # type: ignore[arg-type]

    assert target_for_precision("double", gpu=True) == "gpu_double"
    assert target_for_precision("single", gpu=True) == "gpu_single"
    assert target_for_precision("double", gpu=False) == "cpu_double"
    assert target_for_precision("single", gpu=False) == "cpu_single"
    with pytest.raises(ValueError, match="precision"):
        target_for_precision("half")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gpu"):
        target_for_precision("double", gpu=1)  # type: ignore[arg-type]

    (tmp_path / "c_cuda").mkdir(parents=True, exist_ok=True)
    dbl = _make_executable(tmp_path / "c_cuda/fdtd_main_gpu_double.x")
    sgl = _make_executable(tmp_path / "c_cuda/fdtd_main_gpu_single.x")
    assert resolve_pffdtd_binary(tmp_path, precision="double") == dbl.resolve()
    assert resolve_pffdtd_binary(tmp_path, precision="single") == sgl.resolve()
    assert resolve_pffdtd_binary(tmp_path, precision="single", explicit_path=sgl) == sgl.resolve()
    with pytest.raises(FileNotFoundError):
        resolve_pffdtd_binary(tmp_path, explicit_path=tmp_path / "missing.x")

    csv_text = (
        "0, NVIDIA GeForce RTX 4090, 0, 1, 49140\n"
        "1, NVIDIA GeForce RTX 4090, 85, 22000, 49140\n"
        "2, NVIDIA GeForce RTX 4090, 0, 12000, 49140\n"
        "3, NVIDIA GeForce RTX 4090, 5, 45000, 49140\n"
    )
    parsed = parse_nvidia_smi_csv(csv_text)
    assert len(parsed) == 4
    assert parsed[0] == CudaDeviceInfo(
        index=0,
        name="NVIDIA GeForce RTX 4090",
        utilization_pct=0,
        memory_used_mib=1,
        memory_total_mib=49140,
    )
    assert parsed[0].memory_free_mib == 49139

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=csv_text, stderr=""),
    )
    idle = query_cuda_devices(max_util_pct=10, min_free_mib=10000)
    assert [d.index for d in idle] == [0, 2]
    assert select_idle_cuda_devices(candidates=("0", "1", "2", "3"), limit=2) == ("0", "2")
    assert select_idle_cuda_devices(candidates=("2", "3"), min_free_mib=10000) == ("2",)

    # Missing nvidia-smi degrades gracefully to empty tuple (CPU-only CI hosts).
    def missing_smi(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing_smi)
    assert query_cuda_devices() == ()
    assert select_idle_cuda_devices() == ()


def test_patch_gpu_engine_for_cuda13_is_idempotent() -> None:
    original = (
        '   printf("  Compute: %d.%d\\n",prop.major,prop.minor);\n'
        '   printf("  Peak Memory Bandwidth: %.3f GB/s\\n", '
        "2.0*prop.memoryClockRate*(prop.memoryBusWidth/8)/1.0e6);\n"
    )
    patched = patch_gpu_engine_for_cuda13(original)
    assert "cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, i);" in patched
    assert "prop.memoryClockRate" not in patched
    assert patch_gpu_engine_for_cuda13(patched) == patched


def test_binary_discovery_and_labels(tmp_path: Path) -> None:
    assert binary_name("gpu_double") == "fdtd_main_gpu_double.x"
    assert binary_name("gpu_single") == "fdtd_main_gpu_single.x"
    assert detect_engine_label("fdtd_main_gpu_double.x", "double") == "PFFDTD CUDA (double)"
    assert detect_engine_label("fdtd_main_gpu_single.x", "single") == "PFFDTD CUDA (single)"
    assert detect_engine_label("fdtd_main_cpu_double.x", "double") == "PFFDTD C-CPU (double)"
    assert detect_engine_label("custom.x", "double") == "PFFDTD compiled (double)"
    with pytest.raises(ValueError, match="target"):
        binary_name("invalid")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        find_pffdtd_binary(tmp_path, target="gpu_double")
    exe = tmp_path / "c_cuda/fdtd_main_gpu_double.x"
    exe.parent.mkdir(parents=True)
    _make_executable(exe)
    assert find_pffdtd_binary(tmp_path, target="gpu_double") == exe.resolve()


def test_build_pffdtd_binary_stages_and_patches_without_mutating_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "pffdtd/c_cuda"
    src.mkdir(parents=True)
    header = (
        '   printf("  Peak Memory Bandwidth: %.3f GB/s\\n", '
        "2.0*prop.memoryClockRate*(prop.memoryBusWidth/8)/1.0e6);\n"
    )
    (src / "gpu_engine.h").write_text(header, encoding="utf-8")
    (src / "fdtd_main.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
    out_dir = tmp_path / "bin"
    observed: list[list[str]] = []

    def fake_run(cmd: list[str], *, cwd: Path, check: bool) -> None:
        assert check and cwd != src
        assert "cudaDeviceGetAttribute" in (cwd / "gpu_engine.h").read_text(encoding="utf-8")
        observed.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1])
        _make_executable(out)

    monkeypatch.setattr(subprocess, "run", fake_run)
    built = build_pffdtd_binary(
        tmp_path / "pffdtd",
        target="gpu_double",
        output_dir=out_dir,
        arch="sm_89",
        hdf5_inc="/opt/hdf5/inc",
        hdf5_lib="/opt/hdf5/lib",
        extra_lib_dirs=("/opt/hdf5/lib2",),
    )
    assert built == (out_dir / "fdtd_main_gpu_double.x").resolve()
    assert built.is_file()
    # Upstream checkout remains completely untouched.
    assert (src / "gpu_engine.h").read_text(encoding="utf-8") == header
    cmd = observed[0]
    assert "-arch=sm_89" in cmd and "-DPRECISION=2" in cmd and "-DUSING_CUDA=true" in cmd
    expected_rpath = f"-rpath,{Path('/opt/hdf5/lib')}:{Path('/opt/hdf5/lib2')}"
    assert expected_rpath in cmd

    with pytest.raises(ValueError, match="arch"):
        build_pffdtd_binary(tmp_path / "pffdtd", arch="bad_arch")


def test_check_monitor_decay_accepts_decay_and_rejects_growth() -> None:
    t = np.arange(400, dtype=np.float64)
    decaying = np.vstack([np.exp(-t / 80.0), 0.5 * np.exp(-t / 80.0)])
    ratio = cpu.check_monitor_decay(decaying, first=100)
    assert 0.0 < ratio < 0.05

    flat = np.ones((8, 400), dtype=np.float64)
    with pytest.raises(ValueError, match="no net post-drive"):
        cpu.check_monitor_decay(flat, first=100)

    growing = np.exp(t / 200.0)[None, :]
    with pytest.raises(ValueError, match="no net post-drive"):
        cpu.check_monitor_decay(growing, first=100)

    nonfinite = decaying.copy()
    nonfinite[0, 10] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        cpu.check_monitor_decay(nonfinite, first=100)


@pytest.mark.parametrize("precision", ["double", "single"])
def test_run_compiled_excitation_single_and_double(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precision: str
) -> None:
    h5py = pytest.importorskip("h5py")
    from scipy.signal import lfilter

    monkeypatch.chdir(tmp_path)
    for name in ("sim_consts.h5", "vox_out.h5", "sim_mats.h5", "comms_out.h5"):
        with h5py.File(tmp_path / name, "w") as file:
            if name == "sim_consts.h5":
                file["fcc_flag"] = 0

    ts = 1.0 / 40000.0
    nt = 128
    t = np.arange(nt) * ts
    # Smooth band-limited corner traces.
    true_corners = (
        np.sin(2 * np.pi * 1000 * t)[None, :] * np.arange(1, 9, dtype=np.float64)[:, None]
    )
    out_alpha = np.array([[0.25, 0.75, 0, 0, 0, 0, 0, 0]])
    com = SimpleNamespace(
        Ts=ts,
        out_ixyz=np.arange(8),
        out_alpha=out_alpha,
        in_sigs=np.zeros((8, nt)),
        save=Mock(),
    )

    monkeypatch.setitem(
        sys.modules,
        "fdtd.rotate_sim_data",
        SimpleNamespace(
            rotate_sim_data=lambda folder: None,
            fold_fcc_sim_data=lambda folder: None,
            sort_sim_data=lambda folder: None,
        ),
    )

    def fake_exec(cmd, *, cwd, env, stdout, stderr, check):
        assert env["CUDA_VISIBLE_DEVICES"] == "2"
        assert stdout is subprocess.DEVNULL and stderr is subprocess.PIPE and check is False
        # For single precision, simulate differentiated response from SimComms.diff_source().
        written = (
            lfilter([2.0 / ts, -2.0 / ts], [1.0, 1.0], true_corners, axis=-1)
            if precision == "single"
            else true_corners
        )
        with h5py.File(cwd / "sim_outs.h5", "w") as out_file:
            out_file["u_out"] = written
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(cpu.subprocess, "run", fake_exec)
    exe = _make_executable(tmp_path / f"fdtd_main_gpu_{precision}.x")
    signals, raw = cpu.run_compiled_excitation(
        exe, com, fcc=False, precision=precision, cuda_device="2"
    )
    com.save.assert_called_once()
    np.testing.assert_allclose(raw, true_corners, atol=1e-11, rtol=1e-11)
    expected_sig = np.einsum("ri,rit->rt", out_alpha, true_corners.reshape(1, 8, nt))
    np.testing.assert_allclose(signals, expected_sig, atol=1e-11, rtol=1e-11)


def test_fmax_clearance_and_wave_band_support() -> None:
    assert required_clearance_m(8, fcc=False, fmax_hz=4000) == pytest.approx(
        0.5 * required_clearance_m(8, fcc=False, fmax_hz=2000)
    )
    assert wave.passband_hz((200, 4500), fmax_hz=4500) == (400, 4300)
    with pytest.raises(ValueError, match="fmax_hz"):
        wave.validate_fmax_hz(1500)
    with pytest.raises(ValueError, match="200–2000 Hz"):
        wave.passband_hz((200, 2001))


def test_read_response_compiled_vs_cpu(tmp_path: Path) -> None:
    path = tmp_path / "response.npz"
    dt = 0.999 / (16000 * np.sqrt(3))
    samples = np.ones((2, 2, int(np.ceil(0.026 / dt))))
    np.savez(
        path,
        sources=SOURCES,
        receivers=RECEIVERS,
        reciprocal=False,
        samples=samples,
        monitor_energy_fraction=np.array([0.05, 0.08]),
        time_step_s=dt,
    )
    resp = _read_response(
        path,
        SOURCES,
        RECEIVERS,
        8,
        False,
        False,
        compiled=True,
        engine="PFFDTD CUDA (double)",
    )
    assert resp.engine == "PFFDTD CUDA (double)"
    assert resp.energy_fraction is None
    np.testing.assert_array_equal(resp.monitor_energy_fraction, [0.05, 0.08])


def test_adapter_compiled_gpu_handoff_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from cabinrir.geometry import load_cabin_spec
    from cabinrir.geometry.shell import build_shell
    from cabinrir.materials import load_material_profile

    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec, c0=343.2)
    profile = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
    upstream = tmp_path / "pffdtd/python/fdtd"
    upstream.mkdir(parents=True)
    (upstream / "sim_fdtd.py").touch()
    exe = tmp_path / "pffdtd/c_cuda/fdtd_main_gpu_double.x"
    exe.parent.mkdir(parents=True, exist_ok=True)
    _make_executable(exe)

    # Validation before launch.
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("worker started"))
    with pytest.raises(ValueError, match="cuda_device requires compiled_executable"):
        simulate_burst(
            shell,
            spec=spec,
            profile=profile,
            source_positions=SOURCES,
            receiver_positions=RECEIVERS,
            python_executable=sys.executable,
            pffdtd_root=tmp_path / "pffdtd",
            cuda_device=2,
        )
    with pytest.raises(ValueError, match="max_branches"):
        simulate_wave_band(
            shell,
            spec=spec,
            profile=profile,
            source_positions=SOURCES,
            receiver_positions=RECEIVERS,
            python_executable=sys.executable,
            pffdtd_root=tmp_path / "pffdtd",
            max_branches=13,
        )

    dt = 0.999 / (2000 * 8 * np.sqrt(3))
    n = int(np.ceil(0.0815 / dt))
    pulse = wave.drive(dt)
    native = np.zeros((2, 2, n))
    native[..., : pulse.size] = pulse

    def worker(cmd: list[str], *, cwd: Path, **kwargs: object) -> None:
        assert "--compiled" in cmd and str(exe.resolve()) in cmd
        assert cmd[cmd.index("--precision") + 1] == "double"
        assert cmd[cmd.index("--cuda-device") + 1] == "2"
        # Ensure 11-branch fitting option ran cleanly and produced valid manifest.
        manifest = json.loads((cwd / "fits/manifest.json").read_text(encoding="utf-8"))
        assert manifest["sha256"]
        np.savez(
            cwd / "response.npz",
            design_band_hz=(200, 2000),
            samples=native,
            time_step_s=dt,
            sources=SOURCES,
            receivers=RECEIVERS,
            reciprocal=False,
            monitor_energy_fraction=np.array([0.02, 0.03]),
        )

    monkeypatch.setattr(subprocess, "run", worker)
    result = simulate_wave_band(
        shell,
        spec=spec,
        profile=profile,
        source_positions=SOURCES,
        receiver_positions=RECEIVERS,
        python_executable=sys.executable,
        pffdtd_root=tmp_path / "pffdtd",
        compiled_executable=exe,
        cuda_device=2,
        max_branches=11,
    )
    assert result.engine == "PFFDTD CUDA (double)"
    assert result.energy_fraction is None
    np.testing.assert_array_equal(result.monitor_energy_fraction, [0.02, 0.03])
    assert result.at_rate(16000).shape == (2, 2, 1280)
    assert result.at_rate(48000).shape == (2, 2, 3840)


def test_gradient_and_hybrid_compiled_metadata_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from cabinrir.__main__ import main
    from cabinrir.geometry import load_cabin_spec, resolve_transducers
    from cabinrir.geometry.shell import build_shell
    from cabinrir.materials import load_material_profile
    from cabinrir.rendering import hybrid_rir_tensor
    from cabinrir.rendering import hybrid_tensor as hybrid
    from cabinrir.solvers.pffdtd_adapter import WaveBandResponse
    from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5
    from cabinrir.solvers.wave_gradient import simulate_wave_gradient

    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    devices = resolve_transducers(spec)
    profile = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
    shell = build_shell(spec, c0=343.2)

    trial = tmp_path / "trial"
    python_bin = trial / "env/bin/python"
    sim_py = trial / "pffdtd/python/fdtd/sim_fdtd.py"
    exe = trial / "pffdtd/c_cuda/fdtd_main_gpu_double.x"
    for p in (python_bin, sim_py, exe):
        p.parent.mkdir(parents=True, exist_ok=True)
    _make_executable(python_bin)
    sim_py.write_text("# stub\n", encoding="utf-8")
    _make_executable(exe)

    # 1. Verify simulate_wave_gradient forwards compiled CUDA options.
    dt = 0.999 / (2000 * 10 * np.sqrt(3))
    n = int(np.ceil(0.0815 / dt))
    dummy_band = WaveBandResponse(
        np.ones((1, 7, n)),
        dt,
        "forward",
        None,
        engine="PFFDTD CUDA (double)",
        monitor_energy_fraction=np.array([0.04]),
    )
    mock_band = Mock(return_value=dummy_band)
    monkeypatch.setattr("cabinrir.solvers.wave_gradient.simulate_wave_band", mock_band)
    grad = simulate_wave_gradient(
        shell,
        spec=spec,
        profile=profile,
        source_positions=[[0.81, -0.05, 0.77]],
        receiver_positions=[[1.24, 0.045, 0.86]],
        python_executable=python_bin,
        pffdtd_root=trial / "pffdtd",
        ppw=10,
        compiled_executable=exe,
        cuda_device=2,
        max_branches=11,
    )
    assert grad.pressure.engine == "PFFDTD CUDA (double)"
    assert grad.pressure.energy_fraction is None
    assert mock_band.call_args.kwargs["compiled_executable"] == exe
    assert mock_band.call_args.kwargs["cuda_device"] == 2
    assert mock_band.call_args.kwargs["max_branches"] == 11

    # 2. Verify hybrid_rir_tensor records honest compiled CUDA metadata and omits energy_fraction.
    native = np.zeros((4, 2, n))
    pulse = wave.drive(dt)
    native[..., : pulse.size] = pulse
    hybrid_wave = WaveBandResponse(
        native,
        dt,
        "reciprocal",
        None,
        engine="PFFDTD CUDA (double)",
        monitor_energy_fraction=np.array([0.01, 0.02]),
    )
    monkeypatch.setattr(hybrid, "simulate_wave_band", Mock(return_value=hybrid_wave))
    tensor = hybrid_rir_tensor(
        spec,
        profile=profile,
        sources=devices.speaker_layout,
        receivers=devices.mic_array_layout,
        sample_rate_hz=16000,
        seed=19,
        seats=True,
        occupants=True,
        python_executable=python_bin,
        pffdtd_root=trial / "pffdtd",
        compiled_executable=exe,
        cuda_device=2,
        max_branches=11,
    )
    h5_path = tmp_path / "gpu_hybrid.h5"
    save_hdf5(h5_path, tensor)
    loaded = load_hdf5(h5_path)
    wave_meta = loaded.metadata["wave"]
    assert wave_meta["engine"] == "PFFDTD CUDA (double)"
    assert wave_meta["precision"] == "double"
    assert len(wave_meta["compiled_executable_sha256"]) == 64
    assert wave_meta["monitor_energy_fraction"] == [0.01, 0.02]
    assert "energy_fraction" not in wave_meta

    # 3. Verify CLI forwards --compiled, --precision, --cuda-device, --max-branches.
    cli_solve = Mock(return_value=tensor)
    monkeypatch.setattr("cabinrir.rendering.hybrid_rir_tensor", cli_solve)
    cli_out = tmp_path / "cli_gpu.h5"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cabinrir",
            "simulate-hybrid",
            str(ROOT / "configs/vehicles/hatchback.json"),
            "--materials",
            str(ROOT / "configs/materials/illustrative_cabin.json"),
            "--trial",
            str(trial),
            "--compiled",
            str(exe),
            "--precision",
            "double",
            "--cuda-device",
            "2",
            "--max-branches",
            "11",
            "--seed",
            "19",
            "--output",
            str(cli_out),
        ],
    )
    main()
    assert cli_out.is_file()
    kwargs = cli_solve.call_args.kwargs
    assert kwargs["compiled_executable"] == exe
    assert kwargs["precision"] == "double"
    assert kwargs["cuda_device"] == "2"
    assert kwargs["max_branches"] == 11
