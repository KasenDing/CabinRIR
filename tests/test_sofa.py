"""Synthetic SOFA TF subsets with netCDF dimension scales and no measured data."""

import runpy
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from cabinrir.__main__ import main
from cabinrir.geometry import DeviceSpec, load_cabin_spec, resolve_transducers

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import h5py
import numpy as np

from cabinrir.materials import Air, load_material_profile
from cabinrir.rendering import (
    DirectPath,
    SofaDirectivity,
    SofaPhaseCenter,
    directional_impulses,
    early_response,
    early_rir_tensor,
    load_sofa_directivity,
    render_microphones,
)
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

FREQ = np.array([500.0, 1000.0, 2000.0])
DIRECTIONS = [[90, 0, 1], [0, 0, 1], [180, 0, 1], [270, 30, 1]]
GAIN = np.array([[0.5j, 0.2, 0.3 - 0.1j], [1, 1, 1], [-0.1j, 0.3j, 0.4], [0, 0.7j, 0.6]])


def test_pattern_rejects_mismatched_ratio_axes() -> None:
    xyz = np.eye(3)
    for wrong in (GAIN[:2], GAIN[:3, :-1], GAIN[:3, :, None]):
        with pytest.raises(ValueError, match="direction and frequency"):
            SofaDirectivity("source", FREQ, xyz, wrong)


def _sofa(folder: Path, role: str) -> Path:
    data = GAIN * [2 + 1j, -3j, -1 + 2j]  # Complex reference in the second direction.
    return _write_sofa(folder, role, FREQ, np.asarray(DIRECTIONS), data)


def _write_sofa(
    folder: Path, role: str, frequencies: np.ndarray, directions: np.ndarray, data: np.ndarray
) -> Path:
    source = role == "source"
    path = folder / f"{role}.sofa"
    data = data[None, :, :] if source else data[:, None, :]
    with h5py.File(path, "w") as f:
        f.attrs.update(
            Conventions=np.bytes_("SOFA"),
            Version="2.1",
            DataType="TF",
            RoomType="free field",
            SOFAConventions="FreeFieldDirectivityTF" if source else "GeneralTF",
            SOFAConventionsVersion="1.1" if source else "2.0",
        )
        for key, size in zip("ICEMRN", (1, 3, 1, *data.shape)):
            values = frequencies if key == "N" else np.zeros(size)
            f.create_dataset(key, data=values).make_scale(key)
        f["N"].attrs.update(LongName="frequency", Units=np.bytes_("hertz"))

        def field(name: str, dims: str, values: object) -> None:
            var = f.create_dataset(name, data=values, dtype="f8")
            for axis, dim in enumerate(dims):
                var.dims[axis].attach_scale(f[dim])
            if values is directions:
                var.attrs.update(Type="spherical", Units=np.bytes_("degree, degree, metre"))
            elif name.endswith(("Position", "View")):
                var.attrs.update(Type="cartesian", Units="metre")

        origin = [[0, 0, 0]]
        field("ListenerPosition", "IC", origin)
        field("EmitterPosition", "EC", origin)
        field("SourcePosition", "IC" if source else "MC", origin if source else directions)
        field("ReceiverPosition", "RC" if source else "IC", directions if source else origin)
        if source:
            for label in ("Source", "Listener"):
                field(label + "View", "IC", [[1, 0, 0]])
                field(label + "Up", "IC", [[0, 0, 1]])
        field("Data.Real", "MRN", data.real)
        field("Data.Imag", "MRN", data.imag)
    return path


@pytest.mark.parametrize("role", ["source", "receiver"])
def test_lookup_normalizes_complex_reference_and_preserves_order(tmp_path: Path, role: str) -> None:
    path = _sofa(tmp_path, role)
    pattern = load_sofa_directivity(path, role=role)
    assert pattern.role == role
    np.testing.assert_array_equal(pattern.frequencies_hz, FREQ)
    np.testing.assert_allclose(pattern.gain([1, 0, 0], FREQ), np.ones(3))
    indices = [2, 0, 2, 1]
    gain = pattern.gain([0, -np.sqrt(3) / 2, 0.5], FREQ[indices])
    np.testing.assert_allclose(gain, GAIN[3, indices], atol=1e-14)
    with pytest.raises(ValueError):
        load_sofa_directivity(path, role="receiver" if role == "source" else "source")


def test_direct_transfer_uses_local_bearings_and_one_propagation(tmp_path: Path) -> None:
    source = load_sofa_directivity(_sofa(tmp_path, "source"), role="source")
    mic = load_sofa_directivity(_sofa(tmp_path, "receiver"), role="receiver")
    path = DirectPath(
        DeviceSpec(position_m=(0.2, 0, 0.8), orientation_deg=(0, 0, -90)),
        DeviceSpec(position_m=(2.2, 0, 0.8), orientation_deg=(0, 0, 0)),
    )
    response = path.transfer(
        FREQ,
        source_gain=source.gain(path.departure_xyz, FREQ),
        receiver_gain=mic.gain(path.arrival_xyz, FREQ),
    )
    expected = GAIN[0] * GAIN[2] * np.exp(-2j * np.pi * FREQ * 2 / 343) / (8 * np.pi)
    np.testing.assert_allclose(response, expected, atol=1e-14)


@pytest.fixture(scope="module")
def cabin() -> dict[str, Any]:
    pytest.importorskip("cadquery")
    from cabinrir.geometry.interior import build_cabin

    configs = Path(__file__).resolve().parents[1] / "configs"
    spec = load_cabin_spec(configs / "vehicles/hatchback.json")
    return dict(
        spec=spec,
        shell=build_cabin(spec, seats=True, occupants=True),
        profile=load_material_profile(configs / "materials/illustrative_cabin.json"),
    )


def _pose(x: float, yaw: float, y: float = -0.55) -> DeviceSpec:
    return DeviceSpec(position_m=(x, y, 0.9), orientation_deg=(0, 0, yaw))


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("band", [None, (500, 4000)])
def test_directional_batch_preserves_order_phase_and_nulls(
    tmp_path: Path, cabin: dict[str, Any], rate: int, band: tuple[int, int] | None
) -> None:
    options = {"design_band_hz": band} if band else {}
    design = band or (200, 7000)
    lo, hi = (700, 3800) if band else (400, 6000)
    f = np.arange(design[0], design[1] + 1, dtype=float)
    angles = np.array([[0, 0, 1], [90, 0, 1], [180, 0, 1]])
    one, zero = np.ones_like(f), np.zeros_like(f)
    src = [one, 0.6 * np.exp(-2j * np.pi * f * 0.00011), zero]
    mic = [one, 0.5 * np.exp(-2j * np.pi * f * 0.00005), zero]
    mouth = _write_sofa(tmp_path, "source", f, angles, np.stack(src))
    capsule = _write_sofa(tmp_path, "receiver", f, angles, np.stack(mic))
    sources = [_pose(0.785, -90), _pose(0.815, 0)]
    receivers = [_pose(1.16, 0), _pose(1.28, 90), _pose(1.32, 0)]
    pattern = load_sofa_directivity(capsule, role="receiver")
    result = directional_impulses(
        **cabin,
        sources=sources,
        receivers=receivers,
        source_patterns=[load_sofa_directivity(mouth, role="source"), None],
        receiver_patterns=(None, pattern, pattern),
        sample_rate_hz=rate,
        max_order=0,
        **options,
    )
    assert result.direction == "forward" and result.samples.shape == (2, 3, round(rate * 0.08))
    np.testing.assert_array_equal(result.path_counts, np.ones((2, 3, 1)))
    assert not result.samples[:, 2].any()  # A visible path can have zero pressure.
    # Along +X, the rotated source and middle mic each see local +Y.
    r = np.subtract.outer([1.16, 1.28, 1.32], [0.785, 0.815]).T[..., None]
    gain = np.stack([src[1], one])[:, None, :] * np.stack([one, mic[1], zero])
    expected = gain * np.exp(-2j * np.pi * f * (r / 343 + 0.015))
    target = expected[..., (lo <= f) & (f <= hi)]
    actual = np.fft.rfft(result.samples, rate)[..., lo : hi + 1] * (4 * np.pi * r)
    np.testing.assert_allclose(actual, target, atol=1e-4, rtol=0)

    # Retain phase, channel order and the common filter delay through HDF5.
    args = dict(
        spec=cabin["spec"],
        profile=cabin["profile"],
        sources=sources,
        receivers=receivers,
        source_sofa=[mouth, None],
        receiver_sofa=[None, capsule, str(capsule)],
        sample_rate_hz=rate,
        max_order=0,
        seed=19,
        occupants=True,
        **options,
    )
    path = tmp_path / "early.h5"
    save_hdf5(path, early_rir_tensor(**args))
    stored = load_hdf5(path)
    np.testing.assert_array_equal(stored.rirs, result.samples.astype(np.float32))
    meta = stored.metadata
    assert meta["direction"] == "forward" and meta["crossover_hz"] is None
    assert meta["build"] == {"seats": True, "occupants": True}
    assert meta["latency_samples"] == round(0.015 * rate)
    assert meta["passband_hz"] == [lo, hi]
    assert meta["design_band_hz"] == list(design)
    assert meta["time_origin"] == "digital_drive_start"
    assert meta["seed"] == 19 and meta["max_order"] == 0
    assert meta["material_spec"] == cabin["profile"].to_dict()
    assert meta["source_positions"] == [list(s.position_m) for s in args["sources"]]
    assert meta["receiver_orientations_deg"] == [[0, 0, yaw] for yaw in (0, 90, 0)]
    assert meta["source_sofa_sha256"] == [sha256(mouth.read_bytes()).hexdigest(), None]
    checksum = sha256(capsule.read_bytes()).hexdigest()
    assert meta["receiver_sofa_sha256"] == [None, checksum, checksum]
    assert "sofa_interpolation" not in meta
    np.testing.assert_array_equal(meta["path_counts"], np.ones((2, 3, 1)))
    actual = np.fft.rfft(stored.rirs.astype(float), rate)[..., lo : hi + 1] * (4 * np.pi * r)
    np.testing.assert_allclose(actual, target, atol=1e-4, rtol=0)

    tracks = np.random.default_rng(37).standard_normal((2, 80))
    mixed = render_microphones(stored, tracks, sample_rate_hz=rate)
    reference = np.stack(
        [
            sum(np.convolve(track, h) for track, h in zip(tracks, paths, strict=True))
            for paths in stored.rirs.transpose(1, 0, 2)
        ]
    )
    np.testing.assert_allclose(mixed, reference, atol=1e-14, rtol=0)
    replay = early_rir_tensor(**args)
    assert meta == replay.metadata
    np.testing.assert_array_equal(stored.rirs, replay.rirs)


def test_cli_assigns_patterns_in_physical_order(
    tmp_path: Path,
    cabin: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    monkeypatch.chdir(tmp_path)
    f = np.arange(500.0, 4001.0)
    angles = np.array(
        [(az, el, 1) for el in (-45, 0, 45) for az in range(0, 360, 45)] + [(0, -90, 1), (0, 90, 1)]
    )
    x = np.cos(np.deg2rad(angles[:, :2])).prod(axis=1)[:, None]
    src = _write_sofa(tmp_path, "source", f, angles, (0.6 + 0.4 * x) * np.ones_like(f))
    mic = _write_sofa(tmp_path, "receiver", f, angles, np.exp(-2j * np.pi * f * x * 0.00005))
    output = tmp_path / "array.h5"
    command = [
        "cabinrir",
        "simulate-early",
        str(configs / "vehicles/hatchback.json"),
        "--materials",
        str(configs / "materials/illustrative_cabin.json"),
        "--output",
        str(output),
        *"--seed 19 --occupants --device-mic 0 0.01 0 0".split(),
    ]
    for options, problem in (
        ("--source-sofa 0 receiver.sofa", "source 0 SOFA receiver.sofa"),
        ("--receiver-sofa 2 receiver.sofa --design-band 500 4000", "receiver 2 SOFA at local XYZ"),
        ("--source-sofa 1 source.sofa --sofa-max-angle-deg 65", "frequency is absent"),
    ):
        monkeypatch.setattr(sys, "argv", command + options.split())
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2 and problem in capsys.readouterr().err
        assert not output.exists()

    options = (
        "--design-band 500 4000 --sofa-max-angle-deg 65 --source-sofa 1 source.sofa "
        "--receiver-phase-center 2 0 -0.02 0 342 --source-phase-center 1 0.01 0 0 344 "
        "--receiver-sofa 2 receiver.sofa --receiver-sofa 0 receiver.sofa"
    )
    monkeypatch.setattr(sys, "argv", command + options.split())
    main()
    saved = load_hdf5(output)
    devices = resolve_transducers(cabin["spec"])
    extra = replace(devices.arbitrary_devices[0], position_m=(0.53, -0.22, 0.85))
    replay = early_rir_tensor(
        cabin["spec"],
        profile=cabin["profile"],
        sources=devices.speaker_layout,
        receivers=(*devices.mic_array_layout, extra),
        occupants=True,
        sample_rate_hz=16000,
        seed=19,
        design_band_hz=(500, 4000),
        sofa_max_angle_deg=65,
        source_sofa=[None, src, None, None],
        receiver_sofa=[mic, None, mic],
        source_phase_centers=[None, SofaPhaseCenter((0.01, 0, 0), 344), None, None],
        receiver_phase_centers=[None, None, SofaPhaseCenter((0, -0.02, 0), 342)],
    )
    assert saved.metadata == {
        **replay.metadata,
        "device_mics": [{"receiver_index": 2, "device_index": 0, "offset_m": [0.01, 0, 0]}],
    }
    assert np.asarray(saved.metadata["path_counts"])[..., 1].any()
    np.testing.assert_array_equal(saved.rirs, replay.rirs)


def test_tensor_requires_one_file_per_device(tmp_path: Path, cabin: dict[str, Any]) -> None:
    args = dict(
        spec=cabin["spec"],
        profile=cabin["profile"],
        sources=[_pose(0.785, 0)],
        receivers=[_pose(1.32, 0)],
        seed=19,
        sample_rate_hz=16000,
        max_order=0,
    )
    for invalid in ("a", [], [None, None], [1]):
        with pytest.raises(ValueError, match="one SOFA path"):
            early_rir_tensor(**args, source_sofa=invalid)
    with pytest.raises(ValueError, match="SOFAConventions"):
        early_rir_tensor(**args, source_sofa=[_sofa(tmp_path, "receiver")])
    with pytest.raises(ValueError, match="at least one SOFA file"):
        early_rir_tensor(**args, source_sofa=[None], sofa_max_angle_deg=20)
    center = SofaPhaseCenter((0, 0.03, 0))
    for invalid in ([], [center, None], [0.03]):
        with pytest.raises(ValueError, match="one SofaPhaseCenter"):
            early_rir_tensor(**args, source_phase_centers=invalid)
    with pytest.raises(ValueError, match="receiver 0 phase center requires a SOFA file"):
        early_rir_tensor(**args, receiver_phase_centers=[center], receiver_alpha=[0.5])
    with pytest.raises(ValueError, match="max_angle_deg"):
        early_rir_tensor(
            **args, source_sofa=[_sofa(tmp_path, "source")], source_phase_centers=[center]
        )
    result = early_rir_tensor(**args, air=Air(c0=343.2, rho0=1.20))
    assert result.metadata["c0"] == result.metadata["air"]["c0"] == 343.2
    assert result.metadata["air"]["rho0"] == 1.20
    distance = 1.32 - 0.785
    direct = np.fft.rfft(result.rirs[0, 0].astype(float), 16000)[1000]
    expected = np.exp(-2j * np.pi * 1000 * (distance / 343.2 + 0.015))
    assert 4 * np.pi * distance * direct == pytest.approx(expected, abs=1e-4)
    assert result.metadata["source_sofa_sha256"] == [None]
    assert result.metadata["receiver_sofa_sha256"] == [None]
    explicit = early_rir_tensor(**args, air=Air(c0=343.2, rho0=1.20), source_alpha=[1.0])
    np.testing.assert_array_equal(explicit.rirs, result.rirs)
    assert explicit.metadata == {**result.metadata, "source_alpha": [1.0]}


def test_mix_ideal_and_file_patterns_without_losing_provenance(
    tmp_path: Path, cabin: dict[str, Any]
) -> None:
    f = np.arange(200.0, 7001.0)
    angles = np.array([[0, 0, 1], [90, 0, 1]])
    data = np.stack([np.ones_like(f), np.full(f.shape, 0.25)])
    source = _write_sofa(tmp_path, "source", f, angles, data.astype(complex))
    settings = dict(
        spec=cabin["spec"],
        profile=cabin["profile"],
        sample_rate_hz=16000,
        sources=[_pose(0.785, -90), _pose(0.815, 180)],
        receivers=[_pose(1.16, 0)],
        max_order=0,
        seed=19,
        occupants=True,
    )
    ref = early_rir_tensor(**settings)
    assert "source_alpha" not in ref.metadata and "receiver_alpha" not in ref.metadata
    result = early_rir_tensor(
        **settings,
        source_sofa=[source, None],
        source_alpha=[None, np.float32(0)],
        receiver_alpha=[0],
    )
    path = tmp_path / "patterns.h5"
    save_hdf5(path, result)
    loaded = load_hdf5(path)
    assert loaded.metadata["source_sofa_sha256"] == [sha256(source.read_bytes()).hexdigest(), None]
    assert loaded.metadata["receiver_sofa_sha256"] == [None]
    assert loaded.metadata["source_alpha"] == [None, 0.0]
    assert loaded.metadata["receiver_alpha"] == [0.0]
    np.testing.assert_array_equal(loaded.rirs[0], -0.25 * ref.rirs[0])
    np.testing.assert_array_equal(loaded.rirs[1], ref.rirs[1])
    for bad in ([0], [None, False], [0, 0.5], "00", 0.5):
        with pytest.raises(ValueError, match="alpha"):
            early_rir_tensor(**settings, source_sofa=[source, None], source_alpha=bad)


def test_receiver_selects_one_of_two_occluded_paths(tmp_path: Path, cabin: dict[str, Any]) -> None:
    source, receiver = _pose(0.785, 90), _pose(0.785, -90, 0.55)
    ref = early_response(
        **cabin, source=source, receiver=receiver, max_order=2, frequencies_hz=FREQ
    )
    # Give the second reflection sequence a null at its own local arrival bearing.
    x, y, z = np.array([p.arrival_xyz for p in ref.paths]).T
    angles = np.column_stack((np.arctan2(y, x), np.arcsin(z)))
    directions = np.column_stack((np.vstack(([0, 0], np.rad2deg(angles))), np.ones(3)))
    f = np.arange(200.0, 7001.0)
    data = np.broadcast_to([[1.0], [0.5], [0.0]], (3, f.size))
    path = _write_sofa(tmp_path, "receiver", f, directions, data)
    result = directional_impulses(
        **cabin,
        sources=[source],
        receivers=[receiver],
        receiver_patterns=[load_sofa_directivity(path, role="receiver")],
        sample_rate_hz=16000,
        max_order=2,
    )
    assert result.path_counts.tolist() == [[[0, 0, 2]]]
    tensor = early_rir_tensor(
        cabin["spec"],
        profile=cabin["profile"],
        sources=[source],
        receivers=[receiver],
        receiver_sofa=[path],
        sample_rate_hz=16000,
        occupants=True,
        max_order=2,
        seed=0,
    )
    assert tensor.metadata["path_counts"] == [[[0, 0, 2]]]
    # The receiver null silences the second path but leaves it visible.
    visible = tensor.metadata["surface_path_counts"]
    assert visible["glass_side_rear"] == [[[0, 0, 2]]]
    assert visible["glass_windshield"] == visible["headliner"] == [[[0, 0, 1]]]
    np.testing.assert_array_equal(tensor.rirs, result.samples.astype(np.float32))
    actual = np.fft.rfft(result.samples[0, 0], 16000)[FREQ.astype(int)]
    expected = 0.5 * ref.paths[0].transfer * np.exp(-2j * np.pi * FREQ * 0.015)
    scale = 1 / (4 * np.pi * ref.paths[0].distance_m)
    np.testing.assert_allclose(actual, expected, atol=1e-4 * scale, rtol=0)

    # The two second-order directions cannot silently supply the new arrivals.
    with pytest.raises(ValueError, match="measured direction"):
        directional_impulses(
            **cabin,
            sources=[source],
            receivers=[receiver],
            receiver_patterns=[load_sofa_directivity(path, role="receiver")],
            sample_rate_hz=16000,
            max_order=3,
        )


def test_local_phase_centers_on_rotated_devices_and_a_shared_file(
    tmp_path: Path, cabin: dict[str, Any]
) -> None:
    # The path runs along cabin +X. In the two local frames it is at −15° and +15°.
    f = np.arange(200.0, 7001.0)
    center = SofaPhaseCenter((0, 0.08, 0), c0=320)
    side = np.exp(2j * np.pi * f * 0.5 * 0.08 / 320)
    axis = np.ones_like(f)
    source = _write_sofa(
        tmp_path, "source", f, np.array([[0, 0, 1], [-30, 0, 1]]), np.stack([axis, side.conj()])
    )
    mic = _write_sofa(
        tmp_path, "receiver", f, np.array([[0, 0, 1], [30, 0, 1]]), np.stack([axis, side])
    )
    pattern = load_sofa_directivity(mic, role="receiver", max_angle_deg=16, phase_center=center)
    angle = np.deg2rad(15)
    gain = np.exp(2j * np.pi * FREQ * np.sin(angle) * 0.08 / 320)
    np.testing.assert_allclose(pattern.gain([np.cos(angle), np.sin(angle), 0], FREQ), gain)
    args = dict(
        spec=cabin["spec"],
        profile=cabin["profile"],
        seed=19,
        sample_rate_hz=16000,
        max_order=0,
        sources=[_pose(0.785, 15)],
        receivers=[_pose(1.16, 165), _pose(1.32, 165)],
        source_sofa=[source],
        receiver_sofa=[mic, mic],
        sofa_max_angle_deg=16,
    )
    tensor = early_rir_tensor(
        **args, source_phase_centers=[center], receiver_phase_centers=[center, None]
    )
    save_hdf5(tmp_path / "array.h5", tensor)
    stored = load_hdf5(tmp_path / "array.h5")
    meta = stored.metadata
    policy = meta["sofa_interpolation"]
    record = {"offset_m": [0.0, 0.08, 0.0], "c0": 320.0}
    assert policy == {
        "method": "phase_aligned_complex_linear_azimuth_elevation",
        "max_angle_deg": 16,
        "source_phase_centers": [record],
        "receiver_phase_centers": [record, None],
    }
    assert meta["receiver_sofa_sha256"] == [sha256(mic.read_bytes()).hexdigest()] * 2
    assert meta["receiver_positions"] == [[1.16, -0.55, 0.9], [1.32, -0.55, 0.9]]
    replay = early_rir_tensor(
        **args,
        source_phase_centers=[SofaPhaseCenter(**policy["source_phase_centers"][0])],
        receiver_phase_centers=[
            SofaPhaseCenter(**c) if c else None for c in policy["receiver_phase_centers"]
        ],
    )
    np.testing.assert_array_equal(replay.rirs, stored.rirs)
    # The aligned pair cancels its opposite phase advances. The second mic uses the raw mean.
    for j, distance in enumerate((1.16 - 0.785, 1.32 - 0.785)):
        expected = np.exp(-2j * np.pi * FREQ * (distance / 343 + 0.015)) / (4 * np.pi * distance)
        if j == 1:
            expected *= gain.conj() * (1 + side[FREQ.astype(int) - 200]) / 2
        actual = np.fft.rfft(stored.rirs[0, j], 16000)[FREQ.astype(int)]
        np.testing.assert_allclose(actual, expected, atol=5e-6)


def test_interpolate_both_ends_of_each_reflection(tmp_path: Path, cabin: dict[str, Any]) -> None:
    source, receiver = _pose(0.785, 90), _pose(0.785, -90, 0.55)
    ref = early_response(
        **cabin, source=source, receiver=receiver, max_order=2, frequencies_hz=FREQ
    )
    # Both reflected paths fall inside these cells. Source gain varies with
    # elevation and has a 100 µs delay. Microphone gain varies with azimuth.
    f = np.arange(200.0, 7001.0)
    one, zero = np.ones_like(f), np.zeros_like(f)
    delayed = np.exp(-2j * np.pi * f * 0.0001)
    src = np.array([[0, 0, 1], [160, 35, 1], [180, 35, 1], [160, 45, 1], [180, 45, 1]])
    mic = np.array([[0, 0, 1], [-15, 15, 1], [0, 15, 1], [-15, 25, 1], [0, 25, 1]])
    mouth = _write_sofa(tmp_path, "source", f, src, np.stack([one, delayed, delayed, zero, zero]))
    capsule = _write_sofa(tmp_path, "receiver", f, mic, np.stack([one, zero, one, zero, one]))
    bearing = ref.paths[0].departure_xyz
    with pytest.raises(ValueError, match="measured direction"):
        load_sofa_directivity(mouth, role="source").gain(bearing, FREQ)
    with pytest.raises(ValueError, match="max_angle_deg"):
        load_sofa_directivity(mouth, role="source", max_angle_deg=5).gain(bearing, FREQ)

    pattern = load_sofa_directivity(mouth, role="source", max_angle_deg=20)
    expected = np.zeros_like(ref.total)
    for path in ref.paths:
        elevation = np.degrees(np.arcsin(path.departure_xyz[2]))
        x, y, _ = path.arrival_xyz
        azimuth = np.degrees(np.arctan2(y, x))
        gain = (45 - elevation) / 10 * np.exp(-2j * np.pi * FREQ * 0.0001)
        np.testing.assert_allclose(pattern.gain(path.departure_xyz, FREQ), gain, atol=1e-12)
        expected += path.transfer * gain * (1 + azimuth / 15)

    tensor = early_rir_tensor(
        cabin["spec"],
        profile=cabin["profile"],
        sources=[source],
        receivers=[receiver],
        source_sofa=[mouth],
        receiver_sofa=[capsule],
        sofa_max_angle_deg=20,
        sample_rate_hz=16000,
        occupants=True,
        max_order=2,
        seed=0,
    )
    output = tmp_path / "reflections.h5"
    save_hdf5(output, tensor)
    stored = load_hdf5(output)
    meta = stored.metadata
    assert meta["path_counts"] == [[[0, 0, 2]]]
    assert meta["sofa_interpolation"] == {
        "method": "complex_linear_azimuth_elevation",
        "max_angle_deg": 20.0,
    }
    assert str(tmp_path) not in str(meta)
    assert meta["source_sofa_sha256"] == [sha256(mouth.read_bytes()).hexdigest()]
    assert meta["receiver_sofa_sha256"] == [sha256(capsule.read_bytes()).hexdigest()]
    actual = np.fft.rfft(stored.rirs[0, 0], 16000)[FREQ.astype(int)]
    np.testing.assert_allclose(actual, expected * np.exp(-2j * np.pi * FREQ * 0.015), atol=5e-6)


def test_batch_requires_matching_devices_roles_and_coverage(
    tmp_path: Path, cabin: dict[str, Any]
) -> None:
    src = load_sofa_directivity(_sofa(tmp_path, "source"), role="source")
    mic = load_sofa_directivity(_sofa(tmp_path, "receiver"), role="receiver")
    settings = dict(
        **cabin,
        sources=[_pose(0.785, 90)],
        receivers=[_pose(1.32, 0)],
        sample_rate_hz=16000,
        max_order=0,
    )
    for bad in (
        {"sources": []},
        {"receivers": [(1.32, -0.55, 0.9)]},
        {"source_patterns": [None, src]},
        {"receiver_patterns": []},
        {"source_patterns": [mic]},
        {"receiver_patterns": [src]},
        {"receiver_patterns": [mic.gain]},
    ):
        with pytest.raises(ValueError):
            directional_impulses(**{**settings, **bad})
    with pytest.raises(ValueError, match="direction"):
        directional_impulses(**settings, source_patterns=[src])
    with pytest.raises(ValueError, match="frequency"):
        directional_impulses(**settings, receiver_patterns=[mic])
    # Each transition edge and the intervening odd Hz need exact samples.
    angles = np.array([[0, 0, 1], [180, 0, 1]])
    for missing in (500, 501, 4000):
        f = np.arange(500.0, 4001.0)
        f = f[f != missing]
        path = _write_sofa(tmp_path, "receiver", f, angles, np.ones((2, f.size)))
        pattern = load_sofa_directivity(path, role="receiver")
        with pytest.raises(ValueError, match="frequency"):
            directional_impulses(
                **settings, receiver_patterns=[pattern], design_band_hz=(500, 4000)
            )
    # A 100 ms relative delay would push this response past the end of the record.
    f = np.arange(200.0, 7001.0)
    data = np.stack([np.ones_like(f), np.exp(-2j * np.pi * f * 0.1)])
    path = _write_sofa(tmp_path, "receiver", f, angles, data)
    with pytest.raises(ValueError, match="passband"):
        directional_impulses(
            **settings, receiver_patterns=[load_sofa_directivity(path, role="receiver")]
        )


def test_requires_sampled_frequencies_and_unit_bearings(tmp_path: Path) -> None:
    pattern = load_sofa_directivity(_sofa(tmp_path, "receiver"), role="receiver")
    for bearing in ([0, 0, 1], [2, 0, 0], [0, 0, 0], [np.nan, 0, 1], [1, 0]):
        with pytest.raises(ValueError):
            pattern.gain(bearing, FREQ)
    for frequencies in ([500, 750], [], [np.inf], [[500]]):
        with pytest.raises(ValueError):
            pattern.gain([1, 0, 0], frequencies)


@pytest.mark.parametrize(
    ("field", "key", "value"),
    [
        ("/", "SOFAConventionsVersion", "1.0"),
        ("/", "RoomType", "reverberant"),
        ("N", "Units", "kilohertz"),
        ("N", 0, 0),
        ("N", 1, 500),
        ("N", 2, np.inf),
        ("SourceView", 0, [0, 1, 0]),
        ("ListenerUp", 0, [0, 0, -1]),
        ("EmitterPosition", 0, [0.1, 0, 0]),
        ("ReceiverPosition", "Units", "radian, radian, metre"),
        ("ReceiverPosition", 0, [90, 0, 0]),
        ("ReceiverPosition", 0, [90, 0, 2]),
        ("ReceiverPosition", 0, [np.nan, 0, 1]),
        ("ReceiverPosition", 1, [45, 0, 1]),  # No on-axis measurement.
        ("ReceiverPosition", 2, DIRECTIONS[1]),
        ("ReceiverPosition", 2, DIRECTIONS[0]),
        ("Data.Imag", (0, 1, 1), 0),  # Zero reference at 1 kHz.
        ("Data.Real", (0, 3, 1), np.nan),
        ("Data.Real", (0, 3, 1), 9.969209968386869e36),
        ("Data.Imag", "_FillValue", -3.0),
        ("Data.Real", "scale_factor", 0.01),
    ],
)
def test_rejects_invalid_file(tmp_path: Path, field: str, key: object, value: object) -> None:
    path = _sofa(tmp_path, "source")
    with h5py.File(path, "r+") as f:
        if isinstance(key, str):
            f[field].attrs[key] = value
        else:
            f[field][key] = value
    with pytest.raises(ValueError):
        load_sofa_directivity(path, role="source")


def test_interpolation_still_requires_a_measured_reference(tmp_path: Path) -> None:
    points = np.array([[-5, 0, 1], [5, 0, 1]])
    path = _write_sofa(tmp_path, "receiver", FREQ, points, GAIN[:2])
    with pytest.raises(ValueError, match="measured direction"):
        load_sofa_directivity(path, role="receiver", max_angle_deg=10)


def test_rejects_wrong_tf_shape(tmp_path: Path) -> None:
    path = _sofa(tmp_path, "receiver")
    with h5py.File(path, "r+") as f:
        del f["Data.Imag"]
        f["Data.Imag"] = np.zeros((1, 4, 3))
    with pytest.raises(ValueError):
        load_sofa_directivity(path, role="receiver")


def test_rejects_wrong_scale_with_matching_length(tmp_path: Path) -> None:
    path = _sofa(tmp_path, "source")
    with h5py.File(path, "r+") as f:
        dim = f["Data.Real"].dims[2]
        dim.detach_scale(f["N"])
        dim.attach_scale(f["C"])
    with pytest.raises(ValueError, match="dimension"):
        load_sofa_directivity(path, role="source")


def test_sofar_interoperability(tmp_path: Path) -> None:
    """Optional round trip with an independent SOFA writer and validator."""
    pytest.importorskip("sofar", minversion="1.3.1")
    script = Path(__file__).resolve().parents[1] / "scripts/make_example_patterns.py"
    write = runpy.run_path(str(script))["write_examples"]
    folder = tmp_path / "patterns"
    write(folder)
    with pytest.raises(FileExistsError):
        write(folder)
    source = load_sofa_directivity(folder / "source.sofa", role="source")
    mic = load_sofa_directivity(folder / "mic.sofa", role="receiver")
    f = np.arange(200, 7001)
    for pattern, gain, delay in ((source, 0.6, 0.00011), (mic, 0.5, 0.00005)):
        side = gain * np.exp(-2j * np.pi * f * delay)
        np.testing.assert_allclose(pattern.gain([0, 1, 0], f), side)
        np.testing.assert_array_equal(pattern.gain([-1, 0, 0], f), 0.0)
