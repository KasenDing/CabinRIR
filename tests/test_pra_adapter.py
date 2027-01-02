"""End-to-end tests on closed synthetic meshes, without CAD or measured assets."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyroomacoustics", minversion="0.11.1")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
import numpy as np
import pyroomacoustics as pra
from mesh_fixture import touching_cavities
from sofa_fixture import ray_file, write_sofa

from cabinrir.materials import Air, load_material_profile
from cabinrir.solvers.pra_adapter import simulate_rir
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

pytestmark = pytest.mark.solvers_cpu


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
def test_rotated_source_pressure_and_omni_control(rate: int) -> None:
    args = _box(rate, absorption=1.0)
    # Co-locate the four sources and put receivers 1 ms away along ±X, ±Y and ±Z.
    origin = np.array([1, 0, 0.6])
    axes = np.vstack((np.eye(3), -np.eye(3)))
    args.update(source_positions=[origin] * 4, receiver_positions=origin + 0.343 * axes)
    poses = [(30, 0, 90), (90, 90, 70), (0, 0, 180), (0, 0, 0)]
    omni = simulate_rir(**args)
    result = simulate_rir(**args, source_orientations_deg=poses, source_alpha=[0.5, 0, None, 1])
    # Roll leaves the +Y cardioid unchanged. Positive pitch points the dipole down.
    gains = np.array([0.5 + 0.5 * axes[:, 1], -axes[:, 2], np.ones(6), np.ones(6)])
    sample = rate // 1000
    ratios = result.rirs[:, :, sample] / omni.rirs[:, :, sample]
    np.testing.assert_allclose(ratios, gains, atol=1e-6)
    np.testing.assert_array_equal(result.rirs[2:], omni.rirs[2:])
    assert result.metadata["source_alpha"] == [0.5, 0, 1, 1]


@pytest.mark.parametrize("rate", [16000, 48000])
def test_cardioid_rear_null_still_receives_reflected_energy(rate: int) -> None:
    args = _box(rate, absorption=1.0)
    args.update(
        source_positions=[[1, -0.1, 0.6]],
        receiver_positions=[[0.314, -0.1, 0.6]],
        source_orientations_deg=[(0, 0, 0)],
        source_alpha=[0.5],
    )
    assert not simulate_rir(**args).rirs.any()
    # Only the plane in front of the source at X = 2 m returns energy.
    args["tags"] = ["door_panel"] * 12
    args["tags"][6:8] = ["carpet", "carpet"]
    wall = args["materials"]["carpet"]
    wall["absorption"] = [0.3] * len(wall["absorption"])
    result = simulate_rir(**args)
    assert np.any(result.rirs[..., rate // 250 :])
    np.testing.assert_array_equal(result.rirs, simulate_rir(**args).rirs)
    args.pop("source_alpha")
    args.pop("source_orientations_deg")
    omni = simulate_rir(**args)
    explicit = simulate_rir(**args, source_alpha=[1], source_orientations_deg=[(0, 30, 90)])
    np.testing.assert_array_equal(omni.rirs, explicit.rirs)
    assert "source_alpha" not in explicit.metadata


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


@pytest.mark.parametrize("sofa", [False, True])
def test_occluded_and_visible_receivers(tmp_path: Path, sofa: bool) -> None:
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
    if sofa:
        args.update(
            source_sofa=[ray_file(tmp_path, unity=True)],
            source_orientations_deg=[(0, 0, 0)],
            sofa_max_angle_deg=65,
            n_rays=256,
        )
    blocked, visible = simulate_rir(**args).rirs[0]
    assert not blocked.any() and visible.any()
    args["materials"]["door_panel"]["absorption"] = [0.3] * 7
    assert simulate_rir(**args).rirs[0, 0].any()


def test_reject_vertex_only_contact() -> None:
    mesh = touching_cavities()
    args = _box(absorption=1.0)
    args.update(
        vertices=mesh.vertices,
        faces=mesh.faces,
        tags=["carpet"] * len(mesh.faces),
        source_positions=[[0.85, 0.08, 0.51]],
        receiver_positions=[[-0.85, 0.08, 0.51]],
    )
    with pytest.raises(ValueError, match="shared edges"):
        simulate_rir(**args)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("vertices", [[0, np.nan, 0]], "vertices"),
        ("vertices", [*_box()["vertices"], [0, 0, 0.5]], "unused vertices"),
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
        ("source_alpha", [0.5, None], "source_orientations_deg"),
        ("source_alpha", [0], "per source"),
        ("source_alpha", [True, None], "alpha"),
        ("source_alpha", [0.5, 1.1], "alpha"),
        ("source_alpha", [np.nan, None], "alpha"),
        ("source_orientations_deg", [[0, 0, 0]], "per source"),
        ("source_orientations_deg", [[0, 0, 0], [0, 91, 0]], "orientation_deg"),
        ("source_orientations_deg", [[0, 0, 0], [0, 0, True]], "orientation"),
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
@pytest.mark.parametrize("directional", [False, True])
def test_scattering_groups_match_independent_traces(
    rate: int, directional: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    args = _box(rate)
    args.update(n_rays=128, duration_s=0.04)
    if directional:
        args.update(source_orientations_deg=[(0, 0, 0), (0, 0, 90)], source_alpha=[None, 0.25])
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
        if directional:
            # The second source faces +Y. Check launch energy on every pass.
            assert room.sources[0].directivity is None
            rays, energy = room.sources[1].directivity.sample_rays(args["n_rays"])
            np.testing.assert_allclose(energy[:, 0], (0.25 + 0.75 * rays[:, 1]) ** 2)
        trace(room)

    def capture(room: pra.Room) -> None:
        compute(room)
        # One histogram per receiver/source pair. Ignore trailing empty bins.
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
    if directional:
        assert saved.metadata["directivity"] == "first_order_local_+X"
        assert saved.metadata["source_alpha"] == [1.0, 0.25]
        for key in ("source_alpha", "source_orientations_deg"):
            args[key] = saved.metadata[key]
    replay = simulate_rir(**{**args, "materials": restored})
    assert saved.metadata == replay.metadata
    np.testing.assert_array_equal(saved.rirs, replay.rirs)


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("method", ["pressure", "magnitude"])
def test_sofa_energy_at_every_launch_and_direct_pressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rate: int, method: str
) -> None:
    args = _box(rate, absorption=1)
    path = ray_file(tmp_path)
    angle = 3 * np.pi / 8
    between = [1 + 0.343 * np.cos(angle), 0.343 * np.sin(angle), 0.6]
    args.update(
        source_positions=[[1, 0, 0.6]] * 3,
        receiver_positions=[[1, 0.343, 0.6], [1, -0.343, 0.6], [1.343, 0, 0.6], between],
        source_orientations_deg=[(-90, 0, 0), (0, 0, 0), (0, 0, 90)],
        source_sofa=[path, None, None],
        source_alpha=[None, None, 0.0],
        sofa_max_angle_deg=65,
        sofa_ray_interpolation=method,
        source_normalization="green",
        n_rays=256,
    )
    bands = np.array([125 * 2**k for k in range(7 if rate == 16000 else 8)])
    args["materials"]["carpet"]["scattering"] = np.where(bands < 500, 0.2, 0.5)
    trace = pra.Room.ray_tracing
    passes = 0

    def check(room: pra.Room) -> None:
        nonlocal passes
        passes += 1
        pattern = room.sources[0].directivity
        rays, energy = pattern.sample_rays(256)
        np.testing.assert_array_equal(rays, pra.doa.fibonacci_spherical_sampling(256).T)
        # Roll -90 maps local +Z to cabin +Y. The fixture samples five elevations.
        z = np.arcsin(rays[:, 1, None]) / (np.pi / 2)
        phase = np.exp(-2j * np.pi * bands * 0.00025)
        expected = 1 - abs(z) - 0.5 * np.maximum(z, 0) * phase
        if method == "magnitude":
            knots = np.linspace(-1, 1, 5)[:, None]
            values = abs(1 - abs(knots) - 0.5 * np.maximum(knots, 0) * phase)
            expected = np.column_stack([np.interp(z[:, 0], knots[:, 0], v) for v in values.T])
        np.testing.assert_allclose(energy, abs(expected) ** 2, atol=1e-14)
        np.testing.assert_array_equal(room.sources[1].directivity.sample_rays(256)[1], 1)
        dipole = room.sources[2].directivity.sample_rays(256)[1]
        np.testing.assert_allclose(
            dipole, np.broadcast_to(rays[:, 1, None] ** 2, energy.shape), atol=1e-14
        )
        trace(room)

    monkeypatch.setattr(pra.Room, "ray_tracing", check)
    result = simulate_rir(**args)
    assert passes == 2
    assert result.metadata["direction"] == "forward"
    assert result.metadata["source_sofa_sha256"] == [
        sha256(path.read_bytes()).hexdigest(),
        None,
        None,
    ]
    assert result.metadata["source_alpha"] == [None, None, 0.0]
    assert result.metadata["directivity"] == "sofa_local_+X"
    assert result.metadata["ray_tracing"]["source_energy"] == (
        "squared_interpolated_magnitude_at_octave_centers"
        if method == "magnitude"
        else "squared_pressure_ratio_at_octave_centers"
    )
    assert result.metadata["sofa_interpolation"]["max_angle_deg"] == 65
    assert "path_duration_s" not in result.metadata
    assert result.metadata["latency_samples"] == round(0.015 * rate)
    assert result.metadata["passband_hz"] == [400, 6000]
    measured, omni, dipole = result.rirs
    assert not measured[1].any()
    np.testing.assert_array_equal(measured[2], omni[2])
    np.testing.assert_allclose(dipole[1], -omni[1], atol=1e-7)
    # An independent complex reference checks sign, delay and absolute pressure.
    f = np.arange(400, 6001)
    reference = -0.5 * np.exp(-2j * np.pi * f * 0.01625)
    observed = np.fft.rfft(measured[0].astype(float), rate)[f] * (4 * np.pi * 0.343)
    np.testing.assert_allclose(observed, reference, atol=1e-4, rtol=0)
    # The visible path between rings keeps signed complex pressure in either mode.
    reference = 0.25 * np.exp(-2j * np.pi * f * 0.016) + 0.75 * reference
    observed = np.fft.rfft(measured[3].astype(float), rate)[f] * (4 * np.pi * 0.343)
    np.testing.assert_allclose(observed, reference, atol=1e-4, rtol=0)
    output = tmp_path / "rays.h5"
    save_hdf5(output, result)
    saved = load_hdf5(output)
    assert saved.metadata == result.metadata
    np.testing.assert_array_equal(saved.rirs, simulate_rir(**args).rirs)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_long_direct_filter_and_independent_ray_capture(tmp_path: Path, rate: int) -> None:
    args = _box(rate, absorption=1)
    args.update(
        source_positions=[[1, 0, 0.6]],
        receiver_positions=[[1, 0.343, 0.6]],
        source_orientations_deg=[(-90, 0, 0)],
        source_sofa=[ray_file(tmp_path, pole_delay_s=0.13)],
        sofa_max_angle_deg=65,
        source_normalization="green",
        n_rays=32,
        duration_s=0.22,
    )
    # More ray time alone cannot extend the separately filtered direct path.
    with pytest.raises(ValueError, match="source 0, receiver 0.*passband error"):
        simulate_rir(**args)
    tensor = simulate_rir(**args, path_duration_s=0.2)
    assert tensor.metadata["path_duration_s"] == 0.2
    assert tensor.metadata["ray_tracing"]["time_thres"] == 0.22
    y = tensor.rirs[0, 0]
    assert len(y) == round(0.22 * rate) and not y[round(0.2 * rate) :].any()
    assert y.argmin() == round((0.001 + 0.015 + 0.13) * rate)
    f = np.arange(400, 6001)
    observed = np.fft.rfft(y.astype(float), rate)[f] * (4 * np.pi * 0.343)
    np.testing.assert_allclose(observed, -0.5 * np.exp(-2j * np.pi * f * 0.146), atol=1e-4, rtol=0)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_sofa_null_can_receive_a_reflection(tmp_path: Path, rate: int) -> None:
    args = _box(rate, absorption=1.0)
    args.update(
        source_positions=[[1, -0.1, 0.6]],
        receiver_positions=[[0.314, -0.1, 0.6]],
        source_orientations_deg=[(0, 90, 0)],
        source_sofa=[ray_file(tmp_path)],
        sofa_max_angle_deg=65,
        n_rays=1024,
    )
    assert not simulate_rir(**args).rirs.any()
    args["tags"] = ["door_panel"] * 12
    args["tags"][6:8] = ["carpet", "carpet"]
    wall = args["materials"]["carpet"]
    wall["absorption"] = [0.1] * len(wall["absorption"])
    response = simulate_rir(**args).rirs
    assert response[..., rate // 50 :].any()
    np.testing.assert_array_equal(response, simulate_rir(**args).rirs)


def test_sofa_launch_and_visible_path_require_coverage(tmp_path: Path) -> None:
    args = _box()
    with pytest.raises(ValueError, match="requires a SOFA source"):
        simulate_rir(**args, path_duration_s=0.2, duration_s=0.2)
    args.update(source_orientations_deg=[(0, 0, 0)] * 2, n_rays=32, sofa_max_angle_deg=65)
    for omit, match in [(125, "source 0: ray 0"), (501, "source 0, receiver 0")]:
        with pytest.raises(ValueError, match=match + rf".*frequency.*{omit}\.0 Hz"):
            simulate_rir(**args, source_sofa=[ray_file(tmp_path, omit=omit), None])
    args.update(source_sofa=[ray_file(tmp_path), None])
    for override, match in [
        ({"source_orientations_deg": None}, "requires source_orientations_deg"),
        ({"source_alpha": [1, None]}, "both SOFA and alpha"),
        ({"sofa_ray_interpolation": "other"}, "sofa_ray_interpolation"),
        (
            {"sofa_ray_interpolation": "magnitude", "sofa_max_angle_deg": None},
            "requires sofa_max_angle_deg",
        ),
        ({"sofa_ray_interpolation": "magnitude", "source_sofa": [None, None]}, "at least one SOFA"),
        ({"duration_s": 0.05}, "80 ms"),
        ({"path_duration_s": 0.2}, "duration_s must cover path_duration_s"),
        ({"path_duration_s": np.nan}, "path_duration_s"),
        ({"sofa_max_angle_deg": 1}, "ray 0.*max_angle_deg"),
        ({"sofa_max_angle_deg": None}, "ray 0.*measured direction"),
        ({"source_sofa": [None, None]}, "at least one SOFA"),
    ]:
        with pytest.raises(ValueError, match=match):
            simulate_rir(**{**args, **override})


@pytest.mark.parametrize("rate", [16000, 48000])
def test_exact_sofa_rays_match_omni_and_half_pressure(rate: int, tmp_path: Path) -> None:
    from cabinrir.geometry import DeviceSpec
    from cabinrir.rendering import load_sofa_directivity
    from cabinrir.solvers._sofa_rays import RayLaunch
    from cabinrir.solvers.energy_bands import octave_centers

    grid = np.array(octave_centers(rate), dtype=float)
    rays = pra.doa.fibonacci_spherical_sampling(128).T
    az, co, _ = pra.doa.cart2spher(rays.T)
    points = np.vstack(
        ([0, 0, 1], np.column_stack((np.rad2deg(az), 90 - np.rad2deg(co), np.ones(128))))
    )
    source = DeviceSpec(position_m=(1, 0, 0.6), orientation_deg=(0, 0, 0))
    for gain in (1.0, -0.5):
        data = np.full((len(points), len(grid)), gain)
        data[0] = 1
        path = write_sofa(tmp_path, "source", grid, points, data)
        launch = RayLaunch(source, load_sofa_directivity(path, role="source"), rate, len(rays))
        actual, energy = launch.sample_rays(len(rays))
        np.testing.assert_array_equal(actual, rays)
        np.testing.assert_array_equal(energy, gain**2)
