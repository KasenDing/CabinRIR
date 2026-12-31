"""End-to-end tests on closed synthetic meshes, without CAD or measured assets."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyroomacoustics", minversion="0.11.1")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
import numpy as np
import pyroomacoustics as pra

from cabinrir.materials import Air, load_material_profile
from cabinrir.solvers.pra_adapter import simulate_rir
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5


def _box(rate: int = 16000, absorption: float = 0.3) -> dict[str, Any]:
    # Split each inward-facing rectangle into two coplanar triangles.
    ring = [(0, -0.75), (2, -0.75), (2, 0.75), (0, 0.75)]
    vertices = [[x, y, z] for z in (0, 1.2) for x, y in ring]
    sides = [(i, i + 4, (i + 1) % 4 + 4, (i + 1) % 4) for i in range(4)]
    panels = [(0, 1, 2, 3), (7, 6, 5, 4), *sides]
    faces = [t for a, b, c, d in panels for t in ((a, b, c), (a, c, d))]
    bands = 7 if rate == 16000 else 8
    return {
        "vertices": vertices,
        "faces": faces,
        "tags": ["carpet"] * 2 + ["door_panel"] * 10,
        "materials": {
            "carpet": {"absorption": [absorption] * bands, "scattering": 0.3},
            "door_panel": {"absorption": [absorption] * bands, "scattering": [0.1] * bands},
        },
        "source_positions": [[0.4, -0.2, 0.65], [0.4, 0.2, 0.65]],
        "receiver_positions": [[1.086, -0.2, 0.65], [1.772, 0.2, 0.65], [1.52, 0.4, 0.3]],
        "seed": 37,
        "sample_rate_hz": rate,
    }


@pytest.mark.parametrize("rate", [16000, 48000])
def test_forward_timing_reciprocity_and_spreading(rate: int) -> None:
    # With all incident energy absorbed, only the direct wave remains.
    args = _box(rate, absorption=1.0)
    sources, receivers = args["source_positions"], args["receiver_positions"]
    direct = simulate_rir(**args)
    assert direct.metadata["direction"] == "forward"
    assert direct.metadata["crossover_hz"] is None
    assert direct.rirs.dtype == np.float32
    assert direct.rirs.shape == (2, 3, round(0.12 * rate))
    distances = np.linalg.norm(np.asarray(sources)[:, None] - np.asarray(receivers), axis=2)
    peaks = np.argmax(np.abs(direct.rirs), axis=2)
    np.testing.assert_allclose(peaks, distances * rate / 343, atol=0.51)
    # These paths span exactly 32 and 64 samples at 16 kHz.
    amplitude = np.max(np.abs(direct.rirs), axis=2)
    assert amplitude[0, 0] / amplitude[1, 1] == pytest.approx(2.0, rel=0.01)
    args.update(source_positions=receivers, receiver_positions=sources)
    reverse = simulate_rir(**args)
    np.testing.assert_allclose(reverse.rirs.transpose(1, 0, 2), direct.rirs, atol=1e-6)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_green_scales_complete_seeded_response_once(rate: int, tmp_path: Path) -> None:
    args = _box(rate)
    native = simulate_rir(**args)
    assert native.metadata["source_normalization"] == "pra"
    assert np.any(native.rirs[..., rate // 20 :])
    np.testing.assert_array_equal(
        simulate_rir(**args, source_normalization="pra").rirs, native.rirs
    )
    green = simulate_rir(**args, source_normalization="green")
    path = tmp_path / "green.h5"
    save_hdf5(path, green)
    saved = load_hdf5(path)
    assert saved.metadata == {**native.metadata, "source_normalization": "green"}
    np.testing.assert_allclose(saved.rirs, native.rirs.astype(np.float64) / (4 * np.pi), rtol=2e-7)
    with pytest.raises(ValueError, match="source_normalization"):
        simulate_rir(**args, source_normalization="auto")


def test_seeded_tail_energy_and_storage(tmp_path: Path) -> None:
    args = _box()
    args["c0"] = 340.0
    tensor = simulate_rir(**args)
    rir = tensor.rirs
    assert np.isfinite(rir).all()
    for s, r in np.ndindex(rir.shape[:2]):
        source = np.asarray(args["source_positions"][s])
        receiver = np.asarray(args["receiver_positions"][r])
        start = int(np.linalg.norm(source - receiver) * tensor.sample_rate_hz / args["c0"])
        assert not rir[s, r, :start].any()
    early = np.sum(rir[:, :, :480] ** 2)
    late = np.sum(rir[:, :, -480:] ** 2)
    assert 0 < late < early
    np.testing.assert_array_equal(simulate_rir(**args).rirs, rir)
    changed = simulate_rir(**{**args, "seed": 38})
    assert not np.array_equal(changed.rirs[:, :, 480:], rir[:, :, 480:])
    assert tensor.metadata["solver_version"] == f"pyroomacoustics {pra.__version__}"
    assert tensor.metadata["cabin_spec"]["tags"] == args["tags"]
    assert tensor.metadata["material_spec"]["surfaces"]["carpet"]["scattering"] == [0.3] * 7
    path = tmp_path / "room.h5"
    save_hdf5(path, tensor)
    restored = load_hdf5(path)
    np.testing.assert_array_equal(restored.rirs, rir)
    assert restored.metadata == tensor.metadata


@pytest.mark.parametrize("rate", [16000, 48000])
def test_fractional_delay_replay_and_restore(tmp_path: Path, rate: int) -> None:
    args = _box(rate)
    # The third receiver gives a non-integer direct delay.
    args.update(
        source_positions=args["source_positions"][:1],
        receiver_positions=args["receiver_positions"][2:],
        n_rays=128,
        duration_s=0.03,
    )
    key = "sinc_lut_granularity"
    previous = pra.constants.get(key)
    try:
        pra.constants.set(key, 64)
        path = tmp_path / "fractional.h5"
        save_hdf5(path, simulate_rir(**args))
        assert pra.constants.get(key) == 64
        saved = load_hdf5(path)
        assert saved.metadata["ray_tracing"][key] == 20
        pra.constants.set(key, 8)
        replay = simulate_rir(**args)
        assert replay.metadata == saved.metadata
        np.testing.assert_array_equal(replay.rirs, saved.rirs)
        with pytest.raises(ValueError, match="inside"):
            simulate_rir(**dict(args, receiver_positions=[[2.3, 0, 0.5]]))
        assert pra.constants.get(key) == 8
    finally:
        pra.constants.set(key, previous)


def test_occluded_and_visible_receivers() -> None:
    # A single reflex corner blocks the path between the two arms of this L.
    ring = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    vertices = [[x, y, z] for z in (0, 1.2) for x, y in ring]
    floor = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])
    sides = []
    for i in range(6):
        j = (i + 1) % 6
        sides.extend([(i, i + 6, j), (i + 6, j + 6, j)])
    faces = np.vstack([floor, floor[:, ::-1] + 6, sides])
    args = _box(absorption=1.0)
    args.update(
        vertices=vertices,
        faces=faces,
        tags=["door_panel"] * len(faces),
        source_positions=[[0.45, 1.75, 0.7]],
        receiver_positions=[[1.75, 0.45, 0.72], [0.45, 0.55, 0.7]],
    )
    blocked, visible = simulate_rir(**args).rirs[0]
    assert not blocked.any() and visible.any()
    args["materials"]["door_panel"]["absorption"] = [0.3] * 7
    assert simulate_rir(**args).rirs[0, 0].any()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("vertices", [[0, np.nan, 0]], "vertices"),
        ("faces", _box()["faces"][:-1], "closed"),
        ("faces", np.asarray(_box()["faces"])[:, ::-1], "inward"),
        ("faces", np.asarray(_box()["faces"], dtype=float), "indices"),
        ("faces", [[-1, 1, 2]] * 4, "indices"),
        ("faces", [[0, 0, 0]] * 4, "nondegenerate"),
        ("faces", [[False, 1, 2], *_box()["faces"][1:]], "indices"),
        ("tags", ["carpet"] * 11, "tag"),
        ("tags", ["unknown"] * 12, "tag"),
        ("materials", {}, "cover"),
        ("source_positions", [[0, 0, 0.5]], "inside"),
        ("receiver_positions", [[2.3, 0, 0.5]], "inside"),
        ("receiver_positions", [[0.4, -0.2, 0.65]], "receiver sphere"),
        ("receiver_positions", [[1.2, 0, 1.15]], "receiver sphere"),
        ("receiver_positions", [1, 0, 0.5], "XYZ"),
        ("source_positions", [[1.2, True, 0.4]], "source_positions"),
        ("sample_rate_hz", 44100, "sample_rate_hz"),
        ("seed", True, "seed"),
        ("n_rays", 0, "n_rays"),
        ("duration_s", 0.002, "duration_s"),
        ("receiver_radius_m", 0, "receiver_radius_m"),
        ("c0", np.inf, "c0"),
    ],
)
def test_reject_invalid_inputs(key: str, value: Any, message: str) -> None:
    args = _box()
    args[key] = value
    previous = pra.constants.get("rir_hpf_enable")
    with pytest.raises(ValueError, match=message):
        simulate_rir(**args)
    assert pra.constants.get("rir_hpf_enable") == previous


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("absorption", [0.5] * 6),
        ("absorption", [1.1] * 7),
        ("absorption", [np.nan] * 7),
        ("scattering", 0.09),
        ("scattering", True),
        ("absorption", [True] + [0.35] * 6),
        ("scattering", [0.2] * 8),
    ],
)
def test_invalid_bands(field: str, value: Any) -> None:
    args = _box()
    args["materials"]["carpet"][field] = value
    with pytest.raises(ValueError, match=field):
        simulate_rir(**args)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_tagged_profile_through_storage(rate: int, tmp_path: Path) -> None:
    # The box uses only JCA carpet and resistive trim. Other profile entries
    # may not cover the full solver band and should not affect this mesh.
    args = _box(rate)
    profile = load_material_profile(
        Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
    )
    sources = dict(profile.sources)
    sources["trim"] = replace(sources["trim"], frequency_range_hz=(125, 16000))
    profile = replace(profile, sources=sources)
    args.update(materials=profile, c0=338.0)
    output = simulate_rir(**args)
    path = tmp_path / "profile.h5"
    save_hdf5(path, output)
    data = load_hdf5(path)
    spec = data.metadata["material_spec"]
    assert spec["profile"] == profile.to_dict()
    assert spec["profile"]["sources"]["trim"]["frequency_range_hz"] == [125, 16000]
    assert spec["air"]["c0"] == data.metadata["c0"] == 338.0
    assert spec["evaluation"] == "normal_incidence_at_centers"
    assert set(spec["surfaces"]) == {"carpet", "door_panel"}
    for tag, bands in spec["surfaces"].items():
        expected = profile.surfaces[tag].model.absorption(
            spec["center_frequencies_hz"], air=Air(c0=338.0)
        )
        np.testing.assert_allclose(bands["absorption"], expected, rtol=1e-12)
    # Conversion is transparent to the ray tracer.
    replay = simulate_rir(**{**args, "materials": spec["surfaces"]})
    np.testing.assert_array_equal(data.rirs, replay.rirs)

    args["tags"][0] = "seat_leather"
    with pytest.raises(ValueError, match="seat_leather.*125 Hz"):
        simulate_rir(**args)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_absorbed_octaves_cannot_redirect_the_reflected_octave(rate: int) -> None:
    args = _box(rate, absorption=1.0)
    args.update(n_rays=256, duration_s=0.04)
    args["tags"][:4] = ["carpet"] * 4  # Two reflecting planes facing each other.
    planes = args["materials"]["carpet"]
    planes["absorption"][3] = 0.1  # Only 1 kHz can survive any bounce.
    planes["scattering"] = 1.0
    reference = simulate_rir(**args)
    assert np.any(reference.rirs[..., rate // 100 :])
    planes["scattering"] = [0.1] * len(planes["absorption"])
    planes["scattering"][3] = 1.0
    np.testing.assert_array_equal(simulate_rir(**args).rirs, reference.rirs)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_scattering_groups_match_independent_traces(
    rate: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    args = _box(rate)
    args.update(n_rays=128, duration_s=0.04)
    table = args["materials"]
    n = len(table["carpet"]["absorption"])
    table["carpet"]["absorption"] = np.linspace(0.1, 0.8, n).tolist()
    # This tag has no triangles and must not split any trace.
    table["occupant"] = {"absorption": [0.4] * n, "scattering": np.linspace(0.2, 1, n).tolist()}
    histograms: list[list[list[np.ndarray]]] = []
    traces = 0
    compute, trace = pra.Room.compute_rir, pra.Room.ray_tracing

    def count(room: pra.Room) -> None:
        nonlocal traces
        traces += 1
        trace(room)

    def capture(room: pra.Room) -> None:
        compute(room)
        # Omnidirectional, one histogram per receiver/source pair. Ignore trailing empty bins.
        histograms.append(
            [[np.trim_zeros(row, "b") for row in h[0]] for mic in room.rt_histograms for h in mic]
        )

    monkeypatch.setattr(pra.Room, "ray_tracing", count)
    monkeypatch.setattr(pra.Room, "compute_rir", capture)
    pairs = [(0.2, 0.1), (0.7, 0.1), (0.2, 0.8)]
    groups = [0, 1, 0, 2, 1, 0, 2, 1][:n]
    for floor, walls in pairs:
        table["carpet"]["scattering"] = floor
        table["door_panel"]["scattering"] = walls
        reference = simulate_rir(**args)
        assert "scattering_groups_hz" not in reference.metadata["ray_tracing"]
    for tag in ("carpet", "door_panel"):
        table[tag]["scattering"] = [table[tag]["scattering"]] * n
    np.testing.assert_array_equal(simulate_rir(**args).rirs, reference.rirs)
    assert traces == len(histograms) == 4

    for j, tag in enumerate(("carpet", "door_panel")):
        table[tag]["scattering"] = [pairs[g][j] for g in groups]
    result = simulate_rir(**args)
    assert traces == 7 and len(histograms) == 5  # Three traces, one pressure synthesis.
    assert len(histograms[-1]) == 2 * 3
    for channel, rows in enumerate(histograms[-1]):
        for band, group in enumerate(groups):
            np.testing.assert_array_equal(rows[band], histograms[group][channel][band])

    path = tmp_path / "grouped.h5"
    save_hdf5(path, result)
    saved = load_hdf5(path)
    assert saved.metadata["ray_tracing"]["scattering_groups_hz"] == [
        [125, 500, 4000],
        [250, 2000] + ([16000] if rate == 48000 else []),
        [1000, 8000],
    ]
    restored = saved.metadata["material_spec"]["surfaces"]
    assert restored == table
    replay = simulate_rir(**{**args, "materials": restored})
    assert saved.metadata == replay.metadata
    np.testing.assert_array_equal(saved.rirs, replay.rirs)
