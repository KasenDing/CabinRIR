"""Exercise a generated cabin, the CPU solver, RIR metrics and HDF5 together."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("pyroomacoustics", minversion="0.11.1")
pytest.importorskip("h5py")
import numpy as np
from sofa_fixture import ray_file

from cabinrir.__main__ import main
from cabinrir.geometry import DeviceSpec, load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import load_material_profile
from cabinrir.rendering import device_positions, early_impulses, render_microphones
from cabinrir.solvers.pra_adapter import simulate_rir
from cabinrir.solvers.rir_tensor import load_hdf5

pytestmark = pytest.mark.solvers_cpu

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "configs/materials/synthetic_jca.json"


@pytest.mark.parametrize("rate", [16000, 48000])
def test_configured_ray_array(
    rate: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preset = ROOT / "configs/vehicles/hatchback.json"
    path = tmp_path / "array.h5"
    args = f"--occupants --seed 19 --sample-rate {rate} --n-rays 512".split()
    if rate == 48000:
        args += "--device-mic 0 -0.06 0 0 --receiver-radius-m 0.04".split()
    cmd = ["cabinrir", "simulate-rays", str(preset), "--materials", str(CONTROL)]
    monkeypatch.setattr(sys, "argv", [*cmd, "--output", str(path), *args])
    main()
    result = load_hdf5(path)
    meta = result.metadata
    assert f"CPU rays | {result.rirs.shape} at {rate} Hz" in capsys.readouterr().out
    assert meta["source_normalization"] == "green" and meta["seed"] == 19
    assert meta["direction"] == "forward" and meta["directivity"] == "omnidirectional"
    assert "source_alpha" not in meta
    assert meta["ray_tracing"]["n_rays"] == 512
    assert meta["ray_tracing"]["receiver_radius"] == (0.03 if rate == 16000 else 0.04)
    spec = load_cabin_spec(preset)
    devices = resolve_transducers(spec)
    assert meta["cabin_spec"]["configuration"] == spec.to_dict()
    assert meta["cabin_spec"]["occupants"] and meta["cabin_spec"]["seats"]
    assert meta["material_spec"]["profile"] == load_material_profile(CONTROL).to_dict()
    assert set(meta["material_spec"]["surfaces"]) == set(meta["cabin_spec"]["tags"])
    assert meta["source_positions"] == [list(s.position_m) for s in devices.speaker_layout]
    expected = [list(r.position_m) for r in devices.mic_array_layout]
    if rate == 48000:
        expected.append([0.46, -0.22, 0.85])
        assert meta["device_mics"] == [
            {"receiver_index": 2, "device_index": 0, "offset_m": [-0.06, 0, 0]}
        ]
    else:
        assert "device_mics" not in meta
    np.testing.assert_allclose(meta["receiver_positions"], expected)
    assert result.rirs.shape == (4, len(expected), round(0.12 * rate))
    power = result.rirs.astype(float) ** 2
    assert np.all(power.sum(axis=-1) > 0)
    assert power[..., -rate // 40 :].sum() < power[..., : rate // 40].sum()
    rendered = render_microphones(result, [[0], [0], [1], [0]], sample_rate_hz=rate)
    np.testing.assert_allclose(rendered, result.rirs[2], atol=1e-14)

    directed = tmp_path / "cardioids.h5"
    monkeypatch.setattr(
        sys, "argv", [*cmd, "--output", str(directed), *args, "--source-alpha", "0.5"]
    )
    main()
    cardioids = load_hdf5(directed)
    assert "source alpha 0.5 | omnidirectional receivers" in capsys.readouterr().out
    assert cardioids.metadata == {
        **meta,
        "directivity": "first_order_local_+X",
        "source_alpha": [0.5] * 4,
    }
    assert meta["source_orientations_deg"] == [
        list(s.orientation_deg) for s in devices.speaker_layout
    ]
    assert cardioids.rirs.shape == result.rirs.shape
    assert not np.array_equal(cardioids.rirs, result.rirs)


def test_ray_array_rejects_invalid_source_weight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "invalid.h5"
    cmd = ["cabinrir", "simulate-rays", str(ROOT / "configs/vehicles/hatchback.json")]
    cmd += ["--materials", str(CONTROL), "--output", str(output), "--seed", "19"]
    monkeypatch.setattr(sys, "argv", [*cmd, "--source-alpha", "-0.1"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "alpha must be" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "profile, radius, reason",
    [
        ("illustrative_cabin.json", "0.03", "125 Hz"),
        (CONTROL.name, "0.08", "receiver sphere intersects"),
    ],
)
def test_ray_array_rejects_invalid_setup_before_writing(
    profile: str,
    radius: str,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "array.h5"
    cmd = ["cabinrir", "simulate-rays", str(ROOT / "configs/vehicles/coupe.json")]
    cmd += ["--materials", str(CONTROL.with_name(profile)), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", [*cmd, "--seed", "19", "--receiver-radius-m", radius])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and reason in capsys.readouterr().err
    assert not output.exists()


def test_mpv_direct_source_normalization() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json")
    profile = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
    cabin = build_cabin(spec, seats=True, occupants=True, seed=19)
    points = dict(source_positions=[[0.65, -0.343, 0.90]], receiver_positions=[[0.65, 0.343, 0.90]])
    # Exactly 2 ms at 343 m/s. Check sample timing too since 1 kHz repeats every ms.
    distance = 0.686
    expected = np.exp(-2j * np.pi * 1000 * distance / 343) / (4 * np.pi * distance)
    for rate, bands in [(16000, 7), (48000, 8)]:
        early = early_impulses(
            cabin, spec=spec, profile=profile, max_order=0, sample_rate_hz=rate, **points
        )
        absorbing = {
            tag: {"absorption": [1.0] * bands, "scattering": 0.1} for tag in set(cabin.tags)
        }
        mesh = (cabin.mesh.vertices, cabin.mesh.faces, cabin.tags, absorbing)
        options = dict(**points, sample_rate_hz=rate, seed=19, n_rays=64)
        default = simulate_rir(*mesh, **options)
        green = simulate_rir(*mesh, source_normalization="green", **options)
        assert default.metadata["source_normalization"] == "pra"
        assert green.metadata["source_normalization"] == "green"
        assert np.argmax(abs(early.samples[0, 0])) == round(0.017 * rate)
        reference = np.fft.rfft(early.samples[0, 0], n=rate)[1000]
        reference *= np.exp(2j * np.pi * 1000 * early.latency_s)
        assert reference == pytest.approx(expected, rel=1e-4)
        for tensor, scale in [(default, 4 * np.pi), (green, 1.0)]:
            taps = tensor.rirs[0, 0]
            assert np.argmax(abs(taps)) == round(0.002 * rate)
            transfer = np.fft.rfft(taps, n=rate)[1000]
            assert abs(transfer / reference) == pytest.approx(scale, rel=1e-3)
            # The backend's finite filters also introduce a small phase error.
            assert transfer == pytest.approx(scale * expected, rel=0.01)


def test_driver_blocks_only_the_cross_cabin_direct_path() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    responses = []
    for driver in (False, True):
        cabin = build_cabin(spec, seats=True, occupants=driver)
        # Suppress reflections for an independent check of line of sight.
        materials = {tag: {"absorption": [1.0] * 7, "scattering": 0.2} for tag in set(cabin.tags)}
        result = simulate_rir(
            cabin.mesh.vertices,
            cabin.mesh.faces,
            cabin.tags,
            materials,
            source_positions=[[0.785, -0.55, 0.90]],
            receiver_positions=[[0.785, 0.0, 0.90], [1.32, -0.55, 0.90]],
            seed=37,
        )
        responses.append(result.rirs[0])
    vacant, occupied = responses
    assert vacant[0].any() and not occupied[0].any()
    assert occupied[1].any()
    np.testing.assert_allclose(occupied[1], vacant[1], atol=1e-6)


def test_rotated_device_cannot_place_a_microphone_inside_the_driver() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    cabin = build_cabin(spec, occupants=True)
    device = DeviceSpec(position_m=(0.785, -0.25, 0.90), orientation_deg=(0, 0, 90))
    # The second microphone rotates toward -Y into the occupied head.
    receivers = device_positions(device, [[0.06, 0, 0], [-0.105, 0, 0]])
    materials = {tag: {"absorption": [0.3] * 7, "scattering": 0.2} for tag in set(cabin.tags)}
    with pytest.raises(ValueError, match="strictly inside"):
        simulate_rir(
            cabin.mesh.vertices,
            cabin.mesh.faces,
            cabin.tags,
            materials,
            source_positions=[[1.32, 0, 0.90]],
            receiver_positions=receivers,
            seed=37,
        )


@pytest.mark.parametrize("device_mics", [False, True])
def test_hatchback_example(tmp_path: Path, device_mics: bool) -> None:
    output = tmp_path / "driver.h5"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/simulate_hatchback.py"),
            "--driver",
            *(["--device-mics", "--source-normalization", "green"] if device_mics else []),
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        check=True,
    )
    result = load_hdf5(output)
    assert result.metadata["source_normalization"] == ("green" if device_mics else "pra")
    assert result.rirs.shape == (1, 2, 1920)
    assert np.all(np.sum(result.rirs**2, axis=-1) > 0)
    scene = result.metadata["cabin_spec"]
    if device_mics:
        assert scene["receiver_device"] == {
            "arbitrary_device_index": 0,
            "offsets_m": [[-0.06, 0, 0], [0.06, 0, 0]],
        }
        positions = [[0.46, -0.22, 0.85], [0.58, -0.22, 0.85]]
    else:
        assert "receiver_device" not in scene
        positions = [[0.785, 0.0, 0.90], [1.32, -0.55, 0.90]]
    np.testing.assert_allclose(result.metadata["receiver_positions"], positions, atol=1e-14)
    rendered = render_microphones(result, [[1.0]], sample_rate_hz=16000)
    np.testing.assert_allclose(rendered, result.rirs[0], atol=1e-14)
    assert scene["occupants"] and "occupant" in scene["tags"]
    assert scene["configuration"]["body_class"] == "hatchback"
    assert len(result.metadata["descriptors"]["channels"]) == 2
    assert result.metadata["descriptors"]["msc"]["pairs"][0]["channels"] == [0, 1]


def test_ray_source_file_on_one_channel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from hashlib import sha256

    pattern = ray_file(tmp_path, front=True)
    output = tmp_path / "array.h5"
    cmd = ["cabinrir", "simulate-rays", str(ROOT / "configs/vehicles/hatchback.json")]
    cmd += ["--materials", str(CONTROL), "--output", str(output), "--seed", "19"]
    cmd += ["--source-sofa", "1", str(pattern), "--n-rays", "128"]
    monkeypatch.setattr(sys, "argv", cmd)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "source 1: ray 0" in capsys.readouterr().err
    assert not output.exists()

    cmd += ["--sofa-ray-interpolation", "magnitude"]
    monkeypatch.setattr(sys, "argv", cmd)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "requires sofa_max_angle_deg" in capsys.readouterr().err
    assert not output.exists()

    flags = "--sofa-max-angle-deg 65 --source-ring-axis 1 x --source-phase-center 1 0.01 0 0 344"
    flags += " --path-duration-s 0.2"
    monkeypatch.setattr(sys, "argv", cmd + flags.split())
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "duration_s must cover" in capsys.readouterr().err
    assert not output.exists()
    flags += " --duration-s 0.22"
    monkeypatch.setattr(sys, "argv", cmd + flags.split())
    main()
    assert "400–6000 Hz | filter delay 240 samples" in capsys.readouterr().out
    result = load_hdf5(output)
    meta = result.metadata
    assert meta["source_sofa_sha256"] == [
        None,
        sha256(pattern.read_bytes()).hexdigest(),
        None,
        None,
    ]
    assert meta["sofa_interpolation"]["source_ring_axes"] == [None, "x", None, None]
    assert (
        meta["ray_tracing"]["source_energy"] == "squared_interpolated_magnitude_at_octave_centers"
    )
    assert meta["sofa_interpolation"]["source_phase_centers"] == [
        None,
        {"offset_m": [0.01, 0, 0], "c0": 344.0},
        None,
        None,
    ]
    assert meta["time_origin"] == "digital_drive_start"
    assert meta["path_duration_s"] == 0.2 and meta["ray_tracing"]["time_thres"] == 0.22
    assert result.rirs.shape == (4, 2, 3520)
