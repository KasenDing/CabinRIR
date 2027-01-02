"""Render a configured array through the CLI and inspect the saved physical channels."""

import json
import platform
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.geometry import (
    front_phone_pose,
    headrest_speakers,
    load_cabin_spec,
    pillar_microphones,
    resolve_transducers,
)
from cabinrir.materials import compose_material_profile, load_material_profile
from cabinrir.rendering import (
    DirectPath,
    MaterialPatch,
    device_positions,
    early_rir_tensor,
    verify_early_rir_tensor,
)
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5, save_hdf5

pytestmark = pytest.mark.solvers_cpu

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CABIN = CONFIGS / "vehicles/hatchback.json"
PROFILE = CONFIGS / "materials/illustrative_cabin.json"


def _simulate(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    *args: str,
    profile: Path = PROFILE,
    cabin: Path = CABIN,
    trial: Path | None = None,
) -> None:
    mode = "simulate-early" if trial is None else "simulate-hybrid"
    command = ["cabinrir", mode, str(cabin), "--materials", str(profile)]
    if trial is not None:
        command.extend(["--trial", str(trial)])
    monkeypatch.setattr(sys, "argv", [*command, "--seed", "19", "--output", str(path), *args])
    main()


@pytest.fixture
def trial(tmp_path: Path) -> Path:
    root = tmp_path / "trusted"
    python = root / "env/bin/python"
    solver = root / "pffdtd/python/fdtd/sim_fdtd.py"
    for file in (python, solver):
        file.parent.mkdir(parents=True)
        file.touch()
    python.chmod(0o755)
    return root


@pytest.mark.parametrize("direction, ppw", [("auto", 10), ("forward", 12), ("reciprocal", 8)])
def test_hybrid_array_report_and_handoff(
    direction: str,
    ppw: int,
    trial: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = load_cabin_spec(CABIN)
    devices = resolve_transducers(spec)
    profile = load_material_profile(PROFILE)
    occupied = direction != "auto"
    rate = 48000 if occupied else 16000
    actual = "reciprocal" if direction == "auto" else direction
    receivers = devices.mic_array_layout
    if direction == "reciprocal":
        receivers += (replace(devices.arbitrary_devices[0], position_m=(0.46, -0.22, 0.85)),)
    shape = (4, len(receivers))
    order = 3 if occupied else 2
    counts = np.zeros((*shape, order + 1), dtype=int)
    overlap = np.full(shape, None, dtype=object)
    if occupied:
        counts[1, 1, 0] = counts[3, 0, order] = 1
        overlap[1, 1] = {"minimum_ratio": 0.8, "frequency_hz": 1450}
        overlap[3, 0] = {"minimum_ratio": 0.0, "frequency_hz": 1524}
    meta = dict(
        cabin_spec=spec.to_dict(),
        material_spec=profile.to_dict(),
        seed=19,
        source_positions=[list(d.position_m) for d in devices.speaker_layout],
        receiver_positions=[list(d.position_m) for d in receivers],
        solver_version="synthetic",
        c0=343.2,
        direction=actual,
        crossover_hz=1500,
        latency_samples=23 * rate // 1000,
        wave={"ppw": ppw, "passband_hz": [400, 1800]},
        early={"passband_hz": [400, 3800] if occupied else [400, 6000]},
        max_order=order,
        path_counts=counts.tolist(),
        overlap=overlap.tolist(),
    )
    if occupied:
        meta["wave"]["boundary_fits"] = {
            "headliner": {"max_error": 0.00002, "all_angles": True},
            "seat_fabric": {"max_error": 0.012345, "all_angles": True},
        }
    samples = np.zeros((*shape, 96 * rate // 1000), dtype=np.float32)
    samples[..., meta["latency_samples"]] = np.arange(1, overlap.size + 1).reshape(shape)
    solve = Mock(return_value=RIRTensor(samples, rate, meta))
    monkeypatch.setattr("cabinrir.rendering.hybrid_rir_tensor", solve)
    monkeypatch.setenv("CABINRIR_PFFDTD_TRIAL", str(tmp_path / "unused"))
    flags = (
        ["--occupants", "--sample-rate", str(rate), "--ppw", str(ppw), "--direction", direction]
        if occupied
        else []
    )
    expected = meta.copy()
    if occupied:
        flags.extend(["--design-band", "200", "4000", "--max-order", str(order), "--all-angles"])
    patterns = {}
    if direction == "forward":
        flags.extend(["--source-alpha", "0"])
        patterns = {"source_alpha": [0.0] * 4}
    elif direction == "reciprocal":
        flags.extend(["--source-alpha", "0.25", "--receiver-alpha", "0.5"])
        patterns = {"source_alpha": [0.25] * 4, "receiver_alpha": [0.5] * 3}
        flags.extend(["--device-mic", "0", "-0.06", "0", "0"])
        expected["device_mics"] = [
            {"receiver_index": 2, "device_index": 0, "offset_m": [-0.06, 0, 0]}
        ]
    path = tmp_path / "hybrid.h5"
    _simulate(monkeypatch, path, *flags, trial=trial)
    solve.assert_called_once_with(
        spec,
        profile=profile,
        sources=devices.speaker_layout,
        receivers=receivers,
        sample_rate_hz=rate,
        seed=19,
        seats=True,
        occupants=occupied,
        max_order=order,
        design_band_hz=(200, 4000) if occupied else (200, 7000),
        python_executable=trial / "env/bin/python",
        pffdtd_root=trial / "pffdtd",
        direction=direction,
        ppw=ppw,
        all_angles=occupied,
        **patterns,
    )
    stored = load_hdf5(path)
    assert stored.metadata == expected
    np.testing.assert_array_equal(stored.rirs, samples)
    out = capsys.readouterr().out
    assert f"Experimental hybrid | {samples.shape} at {rate} Hz | {actual}" in out
    assert f"Cartesian {ppw} PPW | filter delay {meta['latency_samples']} samples" in out
    if occupied:
        assert "Wave 400–1800 Hz | Early 400–3800 Hz" in out
        assert "All angles under local reaction" in out
        assert "Peak sampled reflection error 0.012345 on seat_fabric" in out
        n = overlap.size
        assert f"Direct paths 1/{n} | No specular path {n - 2}/{n}" in out
        assert "Minimum overlap ratio 0.000000 at 1524 Hz on S4/M1" in out
    else:
        assert "Wave boundaries" not in out
        assert "No specular path 8/8" in out and "Minimum overlap ratio unavailable" in out


def _reciprocal_wave(
    monkeypatch: pytest.MonkeyPatch, microphones: int, band: tuple[int, int] = (200, 2000)
) -> Mock:
    from cabinrir.solvers.pffdtd_adapter import WaveBandResponse

    dt = 0.999 / (20000 * np.sqrt(3))
    native = np.zeros((4, microphones, int(np.ceil(0.0815 / dt))))
    native[..., 580] = 1
    solve = Mock(
        return_value=WaveBandResponse(
            native, dt, "reciprocal", np.zeros(microphones), design_band_hz=band
        )
    )
    monkeypatch.setattr("cabinrir.rendering.hybrid_tensor.simulate_wave_band", solve)
    return solve


@pytest.mark.parametrize("primary", [16000, 48000])
def test_hybrid_other_rate_output(
    trial: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    primary: int,
) -> None:
    band = (500, 2000) if primary == 48000 else (200, 2000)
    solve = _reciprocal_wave(monkeypatch, microphones=3, band=band)
    path, other = tmp_path / "primary.h5", tmp_path / "other.h5"
    args = ["--max-order", "0", "--device-mic", "0", "-0.06", "0", "0"]
    if primary == 48000:
        args += ["--sample-rate", "48000", "--wave-band", "500", "2000"]
    _simulate(monkeypatch, path, *args, "--other-rate-output", str(other), trial=trial)
    solve.assert_called_once()
    output = capsys.readouterr().out
    assert output.count("Experimental hybrid") == 2
    if primary == 48000:
        assert output.count("Wave 700–1800 Hz | Early 400–6000 Hz") == 2
    assert solve.call_args.kwargs["design_band_hz"] == band
    assert "Visible early reflections" not in output
    assert output.index(str(path)) < output.index(str(other))
    for file, rate in ((path, primary), (other, 48000 if primary == 16000 else 16000)):
        saved = load_hdf5(file)
        assert saved.sample_rate_hz == rate
        assert saved.rirs.shape == (4, 3, round(0.096 * rate))
        assert saved.metadata["device_mics"][0]["receiver_index"] == 2
        surfaces = saved.metadata["surface_path_counts"]
        assert surfaces.keys() == saved.metadata["material_spec"]["surfaces"].keys()
        for counts in surfaces.values():
            np.testing.assert_array_equal(counts, np.zeros((4, 3, 1)))
        assert f"at {rate} Hz" in output and str(file) in output


def test_hybrid_surface_report(
    trial: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    solve = _reciprocal_wave(monkeypatch, microphones=2)
    path, other = tmp_path / "primary.h5", tmp_path / "other.h5"
    _simulate(
        monkeypatch,
        path,
        "--occupants",
        "--show-surfaces",
        "--other-rate-output",
        str(other),
        trial=trial,
    )
    solve.assert_called_once()
    lines = capsys.readouterr().out.splitlines()
    assert lines.count("Visible early reflections on carpet | 5/8 pairs") == 2
    assert lines.count("Visible early reflections on headliner | 8/8 pairs") == 2
    assert lines.count("Visible early reflections on seat_leather | 0/8 pairs") == 2
    for file in (path, other):
        saved = load_hdf5(file)
        carpet = np.asarray(saved.metadata["surface_path_counts"]["carpet"])
        assert not carpet[..., :2].any()
        np.testing.assert_array_equal(carpet[..., 2], [[0, 1], [1, 1], [0, 1], [1, 0]])


def test_hybrid_other_rate_guard(
    trial: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    solve = Mock(side_effect=RuntimeError("worker failed"))
    monkeypatch.setattr("cabinrir.rendering.hybrid_rir_tensors", solve)
    path, other = tmp_path / "primary.h5", tmp_path / "other.h5"
    taken = tmp_path / "taken.h5"
    taken.write_bytes(b"keep")
    for target, reason in (
        (trial / ".." / path.name, "distinct"),
        (taken, "new output"),
        (tmp_path / "missing" / other.name, "output directory"),
        (other, "worker failed"),
    ):
        with pytest.raises(SystemExit, match="2"):
            _simulate(monkeypatch, path, "--other-rate-output", str(target), trial=trial)
        assert reason in capsys.readouterr().err
        assert not path.exists() and not other.exists() and taken.read_bytes() == b"keep"
    solve.assert_called_once()


def test_hybrid_failure_keeps_output_untouched(
    trial: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    solve = Mock(side_effect=RuntimeError("PFFDTD worker failed"))
    monkeypatch.setattr("cabinrir.rendering.hybrid_rir_tensor", solve)
    output = tmp_path / "failed.h5"
    existing = tmp_path / "existing.h5"
    existing.write_bytes(b"keep")

    def reject(path: Path, root: Path, reason: str) -> None:
        with pytest.raises(SystemExit) as error:
            _simulate(monkeypatch, path, trial=root)
        message = capsys.readouterr().err
        assert error.value.code == 2 and reason in message and "Traceback" not in message

    reject(existing, trial, existing.name)
    reject(tmp_path / "absent/array.h5", trial, "output directory")
    reject(output, tmp_path / "missing", "--trial")
    reject(output, trial, "PFFDTD worker failed")
    checkout = trial / "pffdtd"
    checkout.rename(trial / "other")
    reject(output, trial, "checkout")
    solve.assert_called_once()
    assert not output.exists() and existing.read_bytes() == b"keep"


@pytest.mark.parametrize("occupied", [False, True])
def test_headrest_to_pillars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, occupied: bool
) -> None:
    spec = load_cabin_spec(CABIN)
    assert spec.transducers
    speakers = headrest_speakers(spec, seat_index=0)
    mics = pillar_microphones(spec)
    devices = replace(spec.transducers, speaker_layout=speakers, mic_array_layout=mics)
    model = replace(spec, transducers=devices)
    cabin = tmp_path / "array.json"
    cabin.write_text(json.dumps(model.to_dict()), encoding="utf-8")
    path = tmp_path / "response.h5"
    flags = ["--occupants"] if occupied else []
    _simulate(monkeypatch, path, *flags, cabin=cabin)
    tensor = load_hdf5(path)
    assert tensor.rirs.shape == (2, 2, 1280)
    assert tensor.rirs.any(axis=-1).all()
    meta = tensor.metadata
    assert meta["cabin_spec"] == model.to_dict()
    for role, poses in (("source", speakers), ("receiver", mics)):
        assert meta[f"{role}_positions"] == [list(p.position_m) for p in poses]
        assert meta[f"{role}_orientations_deg"] == [list(p.orientation_deg) for p in poses]
    direct = np.eye(2) if occupied else np.ones((2, 2))
    counts = np.array(meta["path_counts"])
    np.testing.assert_array_equal(counts[..., 0], direct)
    assert counts[..., 1].sum() == (10 if occupied else 18)


def test_direct_occupied_array(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "direct.h5"
    _simulate(monkeypatch, path, "--occupants", "--max-order", "0")
    out = capsys.readouterr().out
    assert "Early only" in out and "400–6000 Hz" in out and "240 samples" in out
    assert "Direct paths 4/8" in out and "No path 4/8" in out

    tensor = load_hdf5(path)
    assert tensor.sample_rate_hz == 16000 and tensor.rirs.shape == (4, 2, 1280)
    info = tensor.metadata
    assert "device_mics" not in info
    assert info["cabin_spec"] == load_cabin_spec(CABIN).to_dict()
    assert info["material_spec"] == load_material_profile(PROFILE).to_dict()
    assert info["seed"] == 19 and info["direction"] == "forward" and info["max_order"] == 0
    assert info["build"] == {"seats": True, "occupants": True}
    assert info["latency_samples"] == 240 and info["passband_hz"] == [400, 6000]
    direct = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    np.testing.assert_array_equal(info["path_counts"], direct[..., None])
    assert all(not np.any(a) for a in info["surface_path_counts"].values())
    np.testing.assert_array_equal(tensor.rirs.any(axis=-1), direct)


def test_early_air_controls_delay_and_survives_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "air.h5"
    for args, message in (
        ("--air-transport 1.82e-5 0.71 1.4", "requires --air"),
        ("--air 1.225 343 --air-transport 1.82e-5 1.402 0.71", "gamma must exceed 1"),
        ("--air 1.225 343 --air-transport nan 0.71 1.4", "viscosity"),
        ("--air 1.225 343 --air-transport 1.82e-5 0 1.4", "prandtl"),
    ):
        with pytest.raises(SystemExit) as exc:
            _simulate(monkeypatch, path, *args.split())
        assert exc.value.code == 2 and message in capsys.readouterr().err
        assert not path.exists()

    _simulate(
        monkeypatch, path, *"--max-order 0 --air 1.22 330 --air-transport 1.95e-5 0.72 1.39".split()
    )
    tensor = load_hdf5(path)
    info = tensor.metadata
    assert info["air"] == dict(rho0=1.22, c0=330, viscosity=1.95e-5, prandtl=0.72, gamma=1.39)
    assert info["c0"] == 330
    distances = np.linalg.norm(
        np.asarray(info["source_positions"])[:, None] - info["receiver_positions"], axis=-1
    )
    visible = tensor.rirs.any(axis=-1)
    assert visible.any()
    arrival = info["latency_samples"] + distances[visible] * tensor.sample_rate_hz / 330
    np.testing.assert_allclose(np.abs(tensor.rirs[visible]).argmax(axis=-1), arrival, atol=0.5)


def test_first_order_patterns_include_device_mics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    default, directed = tmp_path / "omni.h5", tmp_path / "directed.h5"
    args = "--max-order 0 --device-mic 0 0 0 0".split()
    _simulate(monkeypatch, default, *args)
    _simulate(monkeypatch, directed, *args, "--source-alpha", "0", "--receiver-alpha", "0.5")
    omni, result = load_hdf5(default), load_hdf5(directed)
    assert "source_alpha" not in omni.metadata and "receiver_alpha" not in omni.metadata
    assert result.metadata["source_alpha"] == [0.0] * 4
    assert result.metadata["receiver_alpha"] == [0.5] * 3
    assert result.metadata["path_counts"] == omni.metadata["path_counts"]
    assert omni.rirs[:, -1].any()
    devices = resolve_transducers(load_cabin_spec(CABIN))
    for i, src in enumerate(devices.speaker_layout):
        for j, mic in enumerate(devices.mic_array_layout + devices.arbitrary_devices):
            path = DirectPath(src, mic)
            gain = path.departure_xyz[0] * (1 + path.arrival_xyz[0]) / 2
            np.testing.assert_allclose(result.rirs[i, j], gain * omni.rirs[i, j], atol=1e-8)


def test_invalid_first_order_patterns_leave_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "invalid.h5"
    for option, value in (("--source-alpha", "nan"), ("--receiver-alpha", "1.1")):
        with pytest.raises(SystemExit) as error:
            _simulate(monkeypatch, output, option, value)
        message = capsys.readouterr().err
        assert error.value.code == 2 and not output.exists()
        assert "alpha" in message and "unrecognized arguments" not in message
        assert "Traceback" not in message


def test_verify_early_from_saved_inputs_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "saved.h5"
    _simulate(
        monkeypatch,
        path,
        *(
            "--occupants --device-mic 0 0.01 0 0 --sample-rate 48000 --source-alpha 0.7 "
            "--receiver-alpha 0.4 --air 1.22 330 --extended-reaction carpet --path-duration-s 0.12"
        ).split(),
    )
    original = path.read_bytes()
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["cabinrir", "verify-early", path.name])
    main()
    assert "Early replay matched | (4, 3, 5760) at 48000 Hz" in capsys.readouterr().out
    assert path.read_bytes() == original

    changed = tmp_path / "changed.h5"
    tensor = load_hdf5(path)
    versions = tensor.metadata["software_versions"]
    assert versions == {
        "python": platform.python_version(),
        **{
            name: sys.modules[name].__version__
            for name in ("numpy", "scipy", "cadquery", "trimesh", "h5py")
        },
    }
    versions["numpy"] = "previous"
    verify_early_rir_tensor(tensor)
    tensor.rirs[2, 1, 90] += 0.125
    save_hdf5(changed, tensor)
    monkeypatch.setattr(sys, "argv", ["cabinrir", "verify-early", changed.name])
    with pytest.raises(SystemExit) as exc:
        main()
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out
    assert f"1/{tensor.rirs.size} samples" in result.err
    assert "peak absolute error" in result.err
    assert "source 2, receiver 1, sample 90" in result.err
    assert f"numpy 'previous' -> '{np.__version__}'" in result.err
    assert "scipy" not in result.err


def test_verify_early_checks_renderer_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "direct.h5"
    _simulate(monkeypatch, path, "--max-order", "0")
    tensor = load_hdf5(path)
    meta = tensor.metadata
    for change, message in (
        ({"solver_version": "other"}, "forward cabinrir.early.v1"),
        ({"direction": "reciprocal"}, "forward cabinrir.early.v1"),
        ({"air": []}, "expected an object for air"),
        ({"source_orientations_deg": [[0, 0, 0]]}, "source_orientations_deg must contain 4"),
        ({"receiver_sofa_sha256": []}, "receiver_sofa_sha256 must contain 2"),
        (
            {"path_counts": [], "software_versions": {"numpy": "old", "scipy": None}},
            r"differs in path_counts\n.*numpy 'old'",
        ),
        ({"latency_samples": 0}, "differs in latency_samples"),
    ):
        with pytest.raises(ValueError, match=message):
            verify_early_rir_tensor(replace(tensor, metadata={**meta, **change}))
    with pytest.raises(ValueError, match="missing early metadata field 'build'"):
        verify_early_rir_tensor(
            replace(tensor, metadata={k: v for k, v in meta.items() if k != "build"})
        )
    omitted = {"source_normalization", "surface_path_counts", "software_versions"}
    legacy = {k: v for k, v in meta.items() if k not in omitted}
    verify_early_rir_tensor(replace(tensor, metadata={**legacy, "descriptors": {"run": 2}}))


def test_third_order_occupied_array(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "triple.h5"
    _simulate(monkeypatch, path, "--occupants", "--max-order", "3", "--show-surfaces")
    tensor = load_hdf5(path)
    assert tensor.rirs.shape == (4, 2, 1280)
    assert tensor.metadata["max_order"] == 3
    assert tensor.metadata["source_normalization"] == "green"
    counts = np.asarray(tensor.metadata["path_counts"])
    np.testing.assert_array_equal(counts.sum(axis=(0, 1)), [4, 29, 69, 126])
    carpet = np.asarray(tensor.metadata["surface_path_counts"]["carpet"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines[2:]) == len(tensor.metadata["material_spec"]["surfaces"])
    assert "Visible reflections on seat_leather | 0/8 pairs" in lines
    assert f"Visible reflections on carpet | {carpet.any(axis=-1).sum()}/8 pairs" in lines
    assert not carpet[..., :2].any()
    np.testing.assert_array_equal(carpet[..., 2], [[0, 1], [1, 1], [0, 1], [1, 0]])
    np.testing.assert_array_equal(counts[..., 3], [[16, 15], [22, 21], [15, 8], [12, 17]])


def test_trim_comparison_on_the_occupied_hatchback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spectra = []
    for profile in (PROFILE, PROFILE.with_name("trim_comparison.json")):
        path = tmp_path / f"{profile.stem}.h5"
        args = "--occupants --max-order 2 --design-band 1500 4000"
        _simulate(monkeypatch, path, *args.split(), profile=profile)
        tensor = load_hdf5(path)
        meta = tensor.metadata
        assert meta["material_spec"] == load_material_profile(profile).to_dict()
        assert meta["passband_hz"] == [1700, 3800]
        np.testing.assert_array_equal(np.sum(meta["path_counts"], axis=(0, 1)), [4, 29, 69])
        f = np.fft.rfftfreq(tensor.rirs.shape[-1], 1 / tensor.sample_rate_hz)
        h = np.fft.rfft(tensor.rirs.astype(float))
        spectra.append(h[..., (1700 <= f) & (f <= 3800)])
    x, y = spectra
    assert np.linalg.norm(y - x) / np.linalg.norm(x) == pytest.approx(0.53804, abs=1e-5)


def test_append_device_mics_in_argument_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = load_cabin_spec(CABIN).to_dict()
    data["transducers"]["arbitrary_devices"].append(
        {"position_m": [0.52, 0.22, 0.85], "orientation_deg": [0, 0, 90]}
    )
    cabin = tmp_path / "devices.json"
    cabin.write_text(json.dumps(data), encoding="utf-8")
    path = tmp_path / "phones.h5"
    args = "--device-mic 1 -0.06 0.01 0.02 --device-mic 0 0 0 0 --device-mic 1 0.06 0 0"
    _simulate(monkeypatch, path, "--occupants", "--max-order", "0", *args.split(), cabin=cabin)
    tensor = load_hdf5(path)
    assert tensor.rirs.shape == (4, 5, 1280)
    meta = tensor.metadata
    assert meta["cabin_spec"] == data
    assert meta["device_mics"] == [
        {"receiver_index": 2, "device_index": 1, "offset_m": [-0.06, 0.01, 0.02]},
        {"receiver_index": 3, "device_index": 0, "offset_m": [0, 0, 0]},
        {"receiver_index": 4, "device_index": 1, "offset_m": [0.06, 0, 0]},
    ]
    assert meta["receiver_orientations_deg"][2:] == [[0, 0, 90], [0, 0, 0], [0, 0, 90]]
    np.testing.assert_allclose(
        meta["receiver_positions"][2:],
        [[0.51, 0.16, 0.87], [0.52, -0.22, 0.85], [0.52, 0.28, 0.85]],
    )


@pytest.mark.parametrize(
    "mic, reason, hybrid",
    [
        ("-1 0 0 0", "outside arbitrary_devices", False),
        ("1 0 0 0", "outside arbitrary_devices", False),
        ("0.5 0 0 0", "integer index", False),
        ("0 0 nan 0", "finite", False),
        # Inside the driver's head. Auto excites the three microphones in the hybrid run.
        ("0 .265 -.135 .05", "receiver 2 must lie strictly inside", False),
        ("0 .265 -.135 .05", "receiver 2 must lie strictly inside", True),
    ],
)
def test_invalid_device_mic(
    mic: str,
    reason: str,
    hybrid: bool,
    trial: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "invalid.h5"
    with pytest.raises(SystemExit) as error:
        _simulate(
            monkeypatch,
            path,
            "--occupants",
            "--device-mic",
            *mic.split(),
            trial=trial if hybrid else None,
        )
    message = capsys.readouterr().err
    assert error.value.code == 2 and not path.exists() and "Traceback" not in message
    assert reason in message


def test_repeatable_default_reflections_at_48khz(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "first.h5"
    repeat = tmp_path / "repeat.h5"
    _simulate(monkeypatch, path, "--sample-rate", "48000")
    out = capsys.readouterr().out
    assert "720 samples" in out and "Direct paths 6/8" in out and "No path 0/8" in out
    first = load_hdf5(path)
    assert first.sample_rate_hz == 48000 and first.rirs.shape == (4, 2, 3840)
    assert first.metadata["build"] == {"seats": True, "occupants": False}
    assert first.metadata["latency_samples"] == 720 and first.metadata["max_order"] == 1
    counts = np.asarray(first.metadata["path_counts"])
    np.testing.assert_array_equal(counts.sum(axis=(0, 1)), [6, 38])
    assert first.rirs.any(axis=-1).all()

    _simulate(monkeypatch, repeat, "--sample-rate", "48000", "--max-order", "1")
    second = load_hdf5(repeat)
    assert second.metadata == first.metadata
    np.testing.assert_array_equal(second.rirs, first.rirs)


def test_existing_output_is_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "existing.h5"
    path.write_bytes(b"keep")
    with pytest.raises(SystemExit) as error:
        _simulate(monkeypatch, path, "--max-order", "0")
    assert error.value.code != 0 and path.read_bytes() == b"keep"
    message = capsys.readouterr().err
    assert path.name in message and "Traceback" not in message


def test_invalid_materials_report_the_profile_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = tmp_path / "incomplete.json"
    profile.write_text("{}", encoding="utf-8")
    output = tmp_path / "array.h5"
    with pytest.raises(SystemExit) as error:
        _simulate(monkeypatch, output, profile=profile)
    message = capsys.readouterr().err
    assert error.value.code == 2 and not output.exists()
    assert profile.name in message and "surfaces" in message and "Traceback" not in message


def test_reflection_overflow_leaves_no_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(PROFILE.read_text(encoding="utf-8"))
    # Finite on input, but squaring this length overflows in the JCA model.
    surfaces = data["surfaces"]
    surfaces["headliner"]["model"] = dict(surfaces["carpet"]["model"], thermal_length=1e160)
    profile = tmp_path / "extreme.json"
    profile.write_text(json.dumps(data), encoding="utf-8")
    output = tmp_path / "array.h5"
    with pytest.raises(SystemExit) as error:
        _simulate(monkeypatch, output, profile=profile)
    message = capsys.readouterr().err
    assert error.value.code == 2 and not output.exists()
    assert (
        profile.name in message and "calculation failed" in message and "Traceback" not in message
    )


@pytest.fixture
def limited_profile(tmp_path: Path) -> Path:
    data = json.loads(PROFILE.read_text(encoding="utf-8"))
    for source in data["sources"].values():
        source["frequency_range_hz"] = [500, 4000]
    profile = tmp_path / "limited.json"
    profile.write_text(json.dumps(data), encoding="utf-8")
    return profile


def test_hybrid_requires_each_branch_to_cover_its_own_band(
    trial: Path,
    limited_profile: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "limited.h5"
    worker = Mock()
    monkeypatch.setattr("subprocess.run", worker)
    with pytest.raises(SystemExit) as error:
        _simulate(
            monkeypatch, path, "--design-band", "500", "4000", profile=limited_profile, trial=trial
        )
    message = capsys.readouterr().err
    assert error.value.code == 2 and "200 Hz outside" in message and not path.exists()
    worker.assert_not_called()

    solve = _reciprocal_wave(monkeypatch, microphones=2, band=(500, 2000))
    _simulate(
        monkeypatch,
        path,
        "--design-band",
        "500",
        "4000",
        "--wave-band",
        "500",
        "2000",
        profile=limited_profile,
        trial=trial,
    )
    solve.assert_called_once()
    assert "Wave 700–1800 Hz | Early 700–3800 Hz" in capsys.readouterr().out
    meta = load_hdf5(path).metadata
    assert meta["wave"]["design_band_hz"] == [500, 2000]
    assert meta["early"]["design_band_hz"] == [500, 4000]


def test_hybrid_angular_rejection_before_worker_or_output(
    trial: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cabinrir.materials import Air
    from cabinrir.solvers.pffdtd_boundary import fit_boundary

    # This synthetic facing passes at normal incidence on the default Cartesian clock.
    data = json.loads(PROFILE.read_text(encoding="utf-8"))
    data["surfaces"]["door_panel"]["model"] = {
        "type": "limp_membrane",
        "surface_mass": 2.0,
        "backing": {"type": "miki", "flow_resistivity": 8000, "thickness": 0.01},
    }
    profile = tmp_path / "facing.json"
    profile.write_text(json.dumps(data), encoding="utf-8")
    fit = fit_boundary(
        load_material_profile(profile).surfaces["door_panel"].model,
        air=Air(c0=343.2),
        time_step_s=0.999 / (20000 * np.sqrt(3)),
        frequency_range_hz=(200, 2000),
        max_reflection_error=0.02,
    )
    assert fit.max_error < 0.02 < fit.angular_error(np.arange(200, 2001))[0].max()
    output = tmp_path / "hybrid.h5"
    worker = Mock()
    monkeypatch.setattr("subprocess.run", worker)
    with pytest.raises(SystemExit) as error:
        _simulate(
            monkeypatch, output, "--max-order", "0", "--all-angles", profile=profile, trial=trial
        )
    message = capsys.readouterr().err
    assert error.value.code == 2 and "door_panel: complex reflection error" in message
    worker.assert_not_called()
    assert not output.exists()


def test_explicit_design_band_and_missing_transition(
    limited_profile: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = json.loads(limited_profile.read_text(encoding="utf-8"))
    path = tmp_path / "limited.h5"
    for band in (("500", "850"), ("499", "4000")):
        with pytest.raises(SystemExit) as error:
            _simulate(monkeypatch, path, "--design-band", *band, profile=limited_profile)
        message = capsys.readouterr().err
        assert error.value.code == 2 and "Traceback" not in message and not path.exists()
        assert ("no passband" if band[0] == "500" else "499 Hz outside") in message

    _simulate(monkeypatch, path, "--design-band", "500", "4000", profile=limited_profile)
    assert "700–3800 Hz" in capsys.readouterr().out
    stored = load_hdf5(path)
    assert stored.metadata["design_band_hz"] == [500, 4000]
    assert stored.metadata["passband_hz"] == [700, 3800]
    assert stored.metadata["latency_samples"] == 240
    assert stored.metadata["material_spec"] == data


@pytest.mark.parametrize(
    "placement, direct, missing",
    [("dashboard", [3, 2], [1, 1]), ("handheld", [2, 2], [1, 2]), ("lap", [1, 0], [4, 3])],
)
def test_pickup_phone_array(
    placement: str,
    direct: list[int],
    missing: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/pickup.json")
    assert spec.transducers
    phone = front_phone_pose(spec, seat_index=0, placement=placement)
    points = device_positions(phone, [[-0.06, 0, 0], [0.06, 0, 0]])
    microphones = tuple(replace(phone, position_m=tuple(p)) for p in points.tolist())
    devices = replace(spec.transducers, mic_array_layout=microphones)
    cabin = tmp_path / "pickup.json"
    cabin.write_text(json.dumps(replace(spec, transducers=devices).to_dict()), encoding="utf-8")

    output = tmp_path / f"{placement}.h5"
    _simulate(monkeypatch, output, "--occupants", cabin=cabin)

    tensor = load_hdf5(output)
    assert tensor.rirs.shape == (6, 2, 1280)
    meta = tensor.metadata
    assert meta["receiver_positions"] == points.tolist()
    assert meta["receiver_orientations_deg"] == [list(phone.orientation_deg)] * 2
    counts = np.asarray(meta["path_counts"])
    np.testing.assert_array_equal(counts[:, :, 0].sum(axis=0), direct)
    silent = ~counts.any(axis=-1)
    np.testing.assert_array_equal(silent.sum(axis=0), missing)
    np.testing.assert_array_equal(~tensor.rirs.any(axis=-1), silent)


def test_reject_invalid_sofa_options_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "array.h5"
    for options, problem in (
        ("--source-sofa 1 a --source-sofa 01 b", "duplicate --source-sofa index 1"),
        ("--receiver-sofa 2 a", "outside receiver array"),
        ("--source-sofa -1 a", "outside source array"),
        ("--source-sofa 1.0 a", "integer index"),
        ("--source-alpha 1 --source-sofa 0 a", "both SOFA and alpha"),
        ("--receiver-sofa 0 a --receiver-alpha 0", "both SOFA and alpha"),
        ("--sofa-max-angle-deg 5", "requires at least one SOFA file"),
        ("--sofa-max-angle-deg 5 --sofa-max-angle-deg 6", "only once"),
        ("--source-ring-axis 0 y", "expects x or z"),
        ("--receiver-ring-axis 0 x", "receiver 0 ring axis requires a SOFA file"),
        ("--source-sofa 0 a --source-ring-axis 0 z", "requires sofa_max_angle_deg"),
        ("--receiver-ring-axis 0 x " * 2, "duplicate --receiver-ring-axis"),
        ("--receiver-phase-center 0 0 0 0 343", "receiver 0 phase center requires"),
        ("--source-phase-center 1 0 0 0 0", "measurement c0"),
        ("--receiver-phase-center 0 0 0 0 343 " * 2, "duplicate --receiver-phase-center"),
    ):
        with pytest.raises(SystemExit) as exc:
            _simulate(monkeypatch, output, *options.split())
        assert exc.value.code == 2 and problem in capsys.readouterr().err
        assert not output.exists()


@pytest.mark.parametrize("second", [False, True])
def test_material_patch_selection_and_replay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    second: bool,
) -> None:
    path = tmp_path / "patched.h5"
    tag = "headliner" if second else "carpet"
    box = f"--material-patch headliner {tag} 0.5 -0.5 1 1.1 0 1.4".split()
    option = ["--patch-materials", str(CONFIGS / "materials/trim_comparison.json")]
    args = [*option, "--design-band", "1500", "4000", *box] if second else box
    for bad, message in (
        (args * 2, "only once"),
        (args[:-1] + ["high"], "numeric XYZ"),
        (args + ["--max-order", "0"], "reflection order"),
        (option, "requires --material-patch"),
        (["--patch-materials", str(CABIN), *box], str(CABIN)),
    ):
        with pytest.raises(SystemExit) as exc:
            _simulate(monkeypatch, path, *bad)
        assert exc.value.code == 2 and message in capsys.readouterr().err
        assert not path.exists()
    _simulate(monkeypatch, path, *args, "--show-surfaces")
    origin = " from second profile" if second else ""
    report = capsys.readouterr().out
    assert f"Patch on headliner using {tag}{origin} | 2/8 pairs" in report
    saved = load_hdf5(path)
    area = saved.metadata["patch_area_m2"]
    total = saved.metadata["patch_surface_area_m2"]
    assert 0 < area < total
    assert f"Exposed headliner area | {area:.9g} m² in patch | {total:.9g} m² total" in report
    assert "reaction" not in saved.metadata["material_patch"]
    patch = MaterialPatch.from_dict(saved.metadata["material_patch"])
    profile = load_material_profile(option[1]) if second else None
    assert patch == MaterialPatch("headliner", tag, (0.5, -0.5, 1), (1.1, 0, 1.4), profile=profile)
    if not second:
        assert patch == MaterialPatch(**saved.metadata["material_patch"])
    spec = load_cabin_spec(CABIN)
    devices = resolve_transducers(spec)
    settings = dict(
        profile=load_material_profile(PROFILE),
        sources=devices.speaker_layout,
        receivers=devices.mic_array_layout,
        seed=19,
        seats=True,
        sample_rate_hz=16000,
    )
    if second:
        settings["design_band_hz"] = (1500, 4000)
    verify_early_rir_tensor(saved)
    if second:
        legacy = dict(saved.metadata)
        del legacy["patch_area_m2"], legacy["patch_surface_area_m2"]
        verify_early_rir_tensor(replace(saved, metadata=legacy))
    baseline = early_rir_tensor(spec, **settings)
    assert (
        "material_patch" not in baseline.metadata and "patch_path_counts" not in baseline.metadata
    )
    assert (
        "patch_area_m2" not in baseline.metadata
        and "patch_surface_area_m2" not in baseline.metadata
    )
    assert saved.metadata["path_counts"] == baseline.metadata["path_counts"]
    counts = np.asarray(saved.metadata["patch_path_counts"])
    assert not counts[..., 0].any()
    np.testing.assert_array_equal(counts[..., 1], [[1, 1], [0, 0], [0, 0], [0, 0]])
    np.testing.assert_array_equal((saved.rirs != baseline.rirs).any(axis=-1), counts.any(axis=-1))
    by_tag = saved.metadata["surface_path_counts"]
    if second:
        assert by_tag == baseline.metadata["surface_path_counts"]
    else:
        np.testing.assert_array_equal(by_tag["carpet"], counts)
        np.testing.assert_array_equal(
            by_tag["headliner"] + counts, baseline.metadata["surface_path_counts"]["headliner"]
        )


def test_patch_zone_matches_explicit_composition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Select by applied material, even when the geometric tag differs.
    zone = tmp_path / "lining.json"
    zone.write_bytes((CONFIGS / "examples/dash_insulator.json").read_bytes())
    base = load_material_profile(PROFILE)
    composed = compose_material_profile(
        base, zone, zones=["dashboard_trim"], frequencies_hz=[500, 6000]
    )
    full = tmp_path / "full.json"
    full.write_text(json.dumps(composed.to_dict()))
    box = "--material-patch headliner dashboard_trim 0.5 -0.5 1 1.1 0 1.4".split()
    args = [*box, "--patch-reaction", "extended", "--design-band", "500", "6000"]
    for source in (zone, full):
        _simulate(monkeypatch, source.with_suffix(".h5"), *args, "--patch-materials", str(source))
        source.unlink()
    direct = load_hdf5(zone.with_suffix(".h5"))
    previous = load_hdf5(full.with_suffix(".h5"))
    np.testing.assert_array_equal(direct.rirs, previous.rirs)
    assert direct.metadata == previous.metadata
    assert direct.metadata["material_spec"] == base.to_dict()
    assert direct.metadata["material_patch"]["profile"] == composed.to_dict()
    assert np.asarray(direct.metadata["patch_path_counts"]).sum() == 2
    verify_early_rir_tensor(direct)


def test_patch_zone_checks_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "patch.h5"
    zone = CONFIGS / "examples/layered_headliner.json"
    bad = tmp_path / "partial.json"
    data = json.loads(PROFILE.read_text())
    data["surfaces"] = {"seat_leather": data["surfaces"]["seat_leather"]}
    bad.write_text(json.dumps(data))
    for base, source, tag, problem in (
        (zone, zone, "headliner", "missing surface tags"),
        (PROFILE, bad, "seat_leather", "seat_fabric"),
        (PROFILE, zone, "unknown", "unknown material patch tag"),
        (PROFILE, zone, "carpet", "missing selected surface tags"),
        (PROFILE, zone, "headliner", "outside [500, 2000]"),
    ):
        box = f"--material-patch headliner {tag} 0.5 -0.5 1 1.1 0 1.4".split()
        with pytest.raises(SystemExit, match="2"):
            _simulate(monkeypatch, output, *box, "--patch-materials", str(source), profile=base)
        assert problem in capsys.readouterr().err
        assert not output.exists()


def test_patch_reaction_selection_and_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "patch.h5"
    box = "--material-patch headliner headliner 0.5 -0.5 1 1.1 0 1.4".split()
    option = ["--patch-reaction", "extended"]
    for args, error in (
        (option, "requires --material-patch"),
        (box + option * 2, "only once"),
        (box + ["--patch-reaction", "invalid"], "invalid choice"),
        (["--material-patch", "headliner", "door_panel", *box[3:], *option], "extended reaction"),
    ):
        with pytest.raises(SystemExit, match="2"):
            _simulate(monkeypatch, path, *args)
        assert error in capsys.readouterr().err and not path.exists()

    _simulate(monkeypatch, path, *box, *option)
    assert "Patch reaction | extended" in capsys.readouterr().out
    saved = load_hdf5(path)
    assert "extended_reaction_tags" not in saved.metadata
    patch = saved.metadata["material_patch"]
    assert patch["reaction"] == "extended"
    verify_early_rir_tensor(saved)
    local = tmp_path / "local.h5"
    _simulate(monkeypatch, local, *box, "--patch-reaction", "local")
    baseline = load_hdf5(local)
    assert baseline.metadata["material_patch"]["reaction"] == "local"
    assert saved.metadata["path_counts"] == baseline.metadata["path_counts"]
    assert saved.metadata["surface_path_counts"] == baseline.metadata["surface_path_counts"]
    touched = np.asarray(saved.metadata["patch_path_counts"]).any(axis=-1)
    assert touched.sum() == 2
    np.testing.assert_array_equal((saved.rirs != baseline.rirs).any(axis=-1), touched)
    changed = {**saved.metadata, "material_patch": {**patch, "reaction": "local"}}
    with pytest.raises(ValueError, match="samples"):
        verify_early_rir_tensor(replace(saved, metadata=changed))


def test_extended_reaction_selection_and_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    option = "--extended-reaction"
    path = tmp_path / "array.h5"
    for args, message in (
        ((option, "carpets"), "unknown surface"),
        ((option, "door_panel"), "porous layer or stack"),
        ((option, "carpet", option, "carpet"), "duplicate surface"),
        ((option, "carpet", "--max-order", "0"), "reflection order"),
    ):
        with pytest.raises(SystemExit) as exc:
            _simulate(monkeypatch, path, *args)
        assert exc.value.code == 2 and message in capsys.readouterr().err
        assert not path.exists()
    _simulate(monkeypatch, path, option, "headliner", option, "carpet")
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2:] == [
        "Visible reflections on carpet | 0/8 pairs",
        "Visible reflections on headliner | 4/8 pairs",
    ]
    first = load_hdf5(path)
    tags = first.metadata["extended_reaction_tags"]
    assert tags == ["carpet", "headliner"]
    replay = tmp_path / "replay.h5"
    _simulate(monkeypatch, replay, *(arg for tag in tags for arg in (option, tag)))
    second = load_hdf5(replay)
    assert capsys.readouterr().out.splitlines()[-2:] == lines[-2:]
    assert first.metadata == second.metadata
    np.testing.assert_array_equal(first.rirs, second.rirs)
    local = tmp_path / "local.h5"
    _simulate(monkeypatch, local)
    assert len(capsys.readouterr().out.splitlines()) == 2
    baseline = load_hdf5(local)
    assert "extended_reaction_tags" not in baseline.metadata
    assert first.metadata["surface_path_counts"] == baseline.metadata["surface_path_counts"]
    assert first.metadata["path_counts"] == baseline.metadata["path_counts"]
    assert not np.array_equal(first.rirs, baseline.rirs)
