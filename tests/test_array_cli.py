"""Render a configured array through the CLI and inspect the saved physical channels."""

import json
import sys
from dataclasses import replace
from pathlib import Path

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
)
from cabinrir.materials import load_material_profile
from cabinrir.rendering import device_positions
from cabinrir.solvers.rir_tensor import load_hdf5

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CABIN = CONFIGS / "vehicles/hatchback.json"
PROFILE = CONFIGS / "materials/illustrative_cabin.json"


def _simulate(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    *args: str,
    profile: Path = PROFILE,
    cabin: Path = CABIN,
) -> None:
    command = ["cabinrir", "simulate-early", str(cabin), "--materials", str(profile)]
    monkeypatch.setattr(sys, "argv", [*command, "--seed", "19", "--output", str(path), *args])
    main()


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
    assert info["cabin_spec"] == load_cabin_spec(CABIN).to_dict()
    assert info["material_spec"] == load_material_profile(PROFILE).to_dict()
    assert info["seed"] == 19 and info["direction"] == "forward" and info["max_order"] == 0
    assert info["build"] == {"seats": True, "occupants": True}
    assert info["latency_samples"] == 240 and info["passband_hz"] == [400, 6000]
    direct = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    np.testing.assert_array_equal(info["path_counts"], direct[..., None])
    np.testing.assert_array_equal(tensor.rirs.any(axis=-1), direct)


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


def test_explicit_design_band_and_missing_transition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(PROFILE.read_text(encoding="utf-8"))
    for source in data["sources"].values():
        source["frequency_range_hz"] = [500, 4000]
    profile = tmp_path / "limited.json"
    profile.write_text(json.dumps(data), encoding="utf-8")
    path = tmp_path / "limited.h5"
    for band in (("500", "850"), ("499", "4000")):
        with pytest.raises(SystemExit) as error:
            _simulate(monkeypatch, path, "--design-band", *band, profile=profile)
        message = capsys.readouterr().err
        assert error.value.code == 2 and "Traceback" not in message and not path.exists()
        assert ("no passband" if band[0] == "500" else "499 Hz outside") in message

    _simulate(monkeypatch, path, "--design-band", "500", "4000", profile=profile)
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
