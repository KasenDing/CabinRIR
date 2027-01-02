"""Batch impulse checks against complex early paths in generated cabins."""

import pickle
from dataclasses import asdict, replace
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import DeviceSpec, load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import CabinShell
from cabinrir.materials import Air, KelvinVoigtPlate, MaterialProfile, load_material_profile
from cabinrir.rendering import (
    FirstOrderDirectivity,
    MaterialPatch,
    device_positions,
    directional_impulses,
    early_impulses,
    early_response,
    early_rir_tensor,
)
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

pytestmark = pytest.mark.solvers_cpu

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SPEC = load_cabin_spec(CONFIGS / "vehicles/hatchback.json")
PROFILE = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")
AIR = Air(c0=343.2)
SOURCE = (0.785, -0.55, 0.90)
MICS = [(0.785, 0.0, 0.90), (1.32, -0.55, 0.90), (0.785, 0.55, 0.90)]
BATCH = dict(
    spec=SPEC,
    profile=PROFILE,
    air=AIR,
    sample_rate_hz=16000,
    source_positions=[SOURCE],
    receiver_positions=MICS,
)


@pytest.fixture(scope="module")
def shell() -> CabinShell:
    return build_cabin(SPEC, seats=True, occupants=True, c0=AIR.c0)


def _roof_band(band: tuple[int, int]) -> MaterialProfile:
    sources = dict(PROFILE.sources)
    sources["nonwoven"] = replace(sources["nonwoven"], frequency_range_hz=band)
    return replace(PROFILE, sources=sources)


def test_first_order_signed_pressure_and_input_limits() -> None:
    f = [400, 6000]
    assert FirstOrderDirectivity(0).gain([-1, 0, 0], f) == -1
    assert FirstOrderDirectivity(0.25).gain([0, 1, 0], f) == 0.25
    cardioid = FirstOrderDirectivity(0.5)
    assert cardioid.gain([1, 0, 0], f) == 1
    assert cardioid.gain([-1, 0, 0], f) == 0
    for bad in (True, -0.001, 1.001, np.inf, np.nan, [0.5], "0"):
        with pytest.raises(ValueError, match="alpha"):
            FirstOrderDirectivity(bad)
    for xyz in ([0, 0, 0], [1, 1, 1], [1, 0], [np.inf, 0, 0]):
        with pytest.raises(ValueError, match="bearing"):
            cardioid.gain(xyz, f)
    for invalid in ([], [0], [np.nan], 6000):
        with pytest.raises(ValueError, match="frequencies"):
            cardioid.gain([1, 0, 0], invalid)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_windshield_damping_preserves_the_finite_path_check(shell: CabinShell, rate: int) -> None:
    devices = resolve_transducers(SPEC)
    src = [devices.speaker_layout[0].position_m]
    mic = [devices.mic_array_layout[0].position_m]
    tag = "glass_windshield"
    opts = dict(
        spec=SPEC,
        air=AIR,
        sample_rate_hz=rate,
        design_band_hz=(500, 6000),
        extended_reaction_tags=[tag],
    )

    def profile(viscosity: float) -> MaterialProfile:
        model = KelvinVoigtPlate(10, 72e9 * 0.004**3 / (12 * (1 - 0.22**2)), viscosity)
        pane = replace(PROFILE.surfaces[tag], model=model)
        return replace(PROFILE, surfaces={**PROFILE.surfaces, tag: pane})

    with pytest.raises(ValueError, match="glass_windshield.*finite path response failed"):
        early_impulses(
            shell, profile=profile(0.0001), source_positions=src, receiver_positions=mic, **opts
        )
    damped = profile(0.001)
    forward = early_impulses(
        shell, profile=damped, source_positions=src, receiver_positions=mic, **opts
    )
    reverse = early_impulses(
        shell, profile=damped, source_positions=mic, receiver_positions=src, **opts
    )
    assert forward.surface_path_counts[tag][0, 0, 1] == 1
    np.testing.assert_allclose(forward.by_order, reverse.by_order, atol=1e-13, rtol=0)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_rotated_patterns_follow_each_reflection(shell: CabinShell, rate: int) -> None:
    src = DeviceSpec(position_m=SOURCE, orientation_deg=(0, 0, 90))
    mic = DeviceSpec(position_m=MICS[1], orientation_deg=(0, 90, 0))
    dipole, cardioid = FirstOrderDirectivity(0), FirstOrderDirectivity(0.5)
    scene = dict(spec=SPEC, profile=PROFILE, air=AIR, max_order=2)
    args = dict(**scene, sample_rate_hz=rate)
    forward = directional_impulses(
        shell,
        sources=[src],
        receivers=[mic],
        source_patterns=[dipole],
        receiver_patterns=[cardioid],
        **args,
    )
    reverse = directional_impulses(
        shell,
        sources=[mic],
        receivers=[src],
        source_patterns=[cardioid],
        receiver_patterns=[dipole],
        **args,
    )
    np.testing.assert_array_equal(forward.path_counts, [[[1, 4, 6]]])
    np.testing.assert_allclose(forward.by_order, reverse.by_order, atol=1e-13)
    # The visible direct path is perpendicular to the source dipole.
    assert np.max(abs(forward.by_order[0, 0, 0])) < 1e-14
    f = np.array([400, 1500, 6000])
    omni = early_response(shell, source=src, receiver=mic, frequencies_hz=f, **scene)
    for order in (1, 2):
        target = np.zeros(f.shape, complex)
        for p in omni.paths:
            if len(p.reflections) == order:
                # Compute the +Y source and -Z microphone projections in cabin axes.
                a = np.subtract(p.reflections[0].point_m, src.position_m)
                b = np.subtract(p.reflections[-1].point_m, mic.position_m)
                target += p.transfer * a[1] / np.linalg.norm(a) * (1 - b[2] / np.linalg.norm(b)) / 2
        actual = np.fft.rfft(forward.by_order[0, 0, order], rate)[f]
        assert np.linalg.norm(target) > 1e-4
        np.testing.assert_allclose(actual * np.exp(2j * np.pi * f * 0.015), target, atol=3e-5)


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize(
    "band,tags", [(None, ()), ((500, 4000), ()), ((500, 4000), ("headliner",))]
)
def test_batch_by_order_matches_complex_paths_and_reciprocity(
    shell: CabinShell, rate: int, band: tuple[int, int] | None, tags: tuple[str, ...]
) -> None:
    highest = 2 if band else 3
    scene = dict(
        spec=SPEC, profile=_roof_band(band) if band else PROFILE, air=AIR, max_order=highest
    )
    scene["extended_reaction_tags"] = tags
    args = dict(**scene, sample_rate_hz=rate, surface_pressure_tags=tuple(PROFILE.surfaces))
    if band:
        args["design_band_hz"] = band
    result = early_impulses(shell, source_positions=[SOURCE], receiver_positions=MICS, **args)
    assert result.sample_rate_hz == rate and result.direction == "forward"
    assert result.latency_s == 0.015 and result.design_band_hz == (band or (200, 7000))
    assert result.passband_hz == ((700, 3800) if band else (400, 6000))
    n = round(0.080 * rate)
    assert result.samples.shape == (1, 3, n) and result.by_order.shape == (1, 3, highest + 1, n)
    assert result.samples.dtype == result.by_order.dtype == np.float64
    np.testing.assert_array_equal(result.samples, result.by_order.sum(axis=2))
    counts = np.array([[[0, 3, 5, 5], [1, 4, 6, 15], [0, 0, 2, 11]]])
    np.testing.assert_array_equal(result.path_counts, counts[..., : highest + 1])
    assert result.surface_path_counts.keys() == PROFILE.surfaces.keys()
    # One of the five paths touches both side windows.
    assert result.surface_path_counts["glass_side_rear"][0, 0, 2] == 5
    if highest == 3:
        lower = early_impulses(shell, **dict(BATCH, sample_rate_hz=rate, max_order=2))
        np.testing.assert_array_equal(lower.by_order, result.by_order[:, :, :3])

    # The 80 ms DFT resolves the 49 overlap bins, including half-integer frequencies.
    f = np.arange(1200, 1801, 12.5)
    measured = np.fft.rfft(result.by_order[0], axis=-1)[..., 96:145]
    measured *= np.exp(2j * np.pi * f * result.latency_s)
    spectra = {
        tag: np.fft.rfft(weights[0], axis=-1)[..., 96:145]
        * np.exp(2j * np.pi * f * result.latency_s)
        for tag, weights in result.surface_by_order.items()
    }
    for i, mic in enumerate(MICS):
        ref = early_response(
            shell,
            source=DeviceSpec(position_m=SOURCE, orientation_deg=(0, 0, 0)),
            receiver=DeviceSpec(position_m=mic, orientation_deg=(0, 0, 0)),
            frequencies_hz=f,
            **scene,
        )
        for order in range(highest + 1):
            paths = [p for p in ref.paths if len(p.reflections) == order]
            for tag, values in result.surface_path_counts.items():
                touched = [p for p in paths if any(hit.tag == tag for hit in p.reflections)]
                assert values[0, i, order] == len(touched)
                if touched:
                    scale = sum(1 / (4 * np.pi * p.distance_m) for p in touched)
                    target = sum(p.transfer for p in touched)
                    assert abs(spectra[tag][i, order] - target).max() < 1e-4 * scale
                else:
                    assert not result.surface_by_order[tag][0, i, order].any()
            if not paths:
                assert not result.by_order[0, i, order].any()
                continue
            scale = sum(1 / (4 * np.pi * p.distance_m) for p in paths)
            target = sum(p.transfer for p in paths)
            assert abs(measured[i, order] - target).max() < 1e-4 * scale

    reverse = early_impulses(shell, source_positions=MICS, receiver_positions=[SOURCE], **args)
    np.testing.assert_array_equal(reverse.path_counts.swapaxes(0, 1), result.path_counts)
    for tag, values in result.surface_path_counts.items():
        assert not values.flags.writeable
        np.testing.assert_array_equal(reverse.surface_path_counts[tag].swapaxes(0, 1), values)
        assert not result.surface_by_order[tag].flags.writeable
        np.testing.assert_allclose(
            reverse.surface_by_order[tag].swapaxes(0, 1),
            result.surface_by_order[tag],
            atol=1e-13,
            rtol=0,
        )
    np.testing.assert_allclose(reverse.by_order.swapaxes(0, 1), result.by_order, atol=1e-13, rtol=0)


def test_covered_seat_oblique_paths_and_reciprocity(shell: CabinShell) -> None:
    from cabinrir.materials import PassiveImpedance, PermeableFacing

    tag = "seat_fabric"
    seat = PROFILE.surfaces[tag]
    cover = PermeableFacing(0.12, 200, seat.model)
    surfaces = {**PROFILE.surfaces, tag: replace(seat, model=cover)}
    args = dict(BATCH, profile=replace(PROFILE, surfaces=surfaces), max_order=2)
    local = early_impulses(shell, **args)
    args["extended_reaction_tags"] = [tag]
    result = early_impulses(shell, **args)
    np.testing.assert_array_equal(result.path_counts, local.path_counts)
    np.testing.assert_array_equal(result.by_order[:, :, 0], local.by_order[:, :, 0])
    assert not np.allclose(local.samples, result.samples)
    reverse = early_impulses(
        shell, **dict(args, source_positions=MICS, receiver_positions=[SOURCE])
    )
    np.testing.assert_allclose(reverse.by_order.swapaxes(0, 1), result.by_order, atol=1e-13, rtol=0)

    # Even a full-band fitted load supplies no internal wavenumber.
    load = PassiveImpedance(branches=((0, 300, 0),), frequency_range_hz=(200, 7000))
    surfaces[tag] = replace(seat, model=replace(cover, backing=load))
    args["profile"] = replace(PROFILE, surfaces=surfaces)
    with pytest.raises(ValueError, match="seat_fabric.*porous layer or stack"):
        early_impulses(shell, **args)


def test_reflected_paths_need_the_full_design_band(shell: CabinShell) -> None:
    for bounds, missing in [((501, 4000), 500), ((500, 3999), 4000)]:
        args = dict(BATCH, profile=_roof_band(bounds), design_band_hz=(500, 4000))
        with pytest.raises(ValueError, match=f"headliner.*nonwoven.*{missing} Hz"):
            early_impulses(shell, **args)
        with pytest.raises(ValueError, match=f"headliner.*nonwoven.*{missing} Hz"):
            early_impulses(shell, extended_reaction_tags=["headliner"], **args)
        # Direct-only paths never evaluate the roof.
        assert early_impulses(shell, **args, max_order=0).samples.any()


def test_omitting_a_material_matches_zero_specular_gain(shell: CabinShell) -> None:
    tag = "glass_side_rear"
    full = early_impulses(shell, **BATCH, max_order=3, surface_pressure_tags=(tag,))
    surfaces = dict(PROFILE.surfaces)
    surfaces[tag] = replace(surfaces[tag], scattering=1.0)
    muted = early_impulses(
        shell, **dict(BATCH, profile=replace(PROFILE, surfaces=surfaces)), max_order=3
    )
    assert not muted.surface_by_order
    assert set(full.surface_by_order) == {tag}
    np.testing.assert_array_equal(muted.path_counts, full.path_counts)
    np.testing.assert_allclose(
        full.by_order - full.surface_by_order[tag], muted.by_order, atol=1e-14, rtol=0
    )


def test_patch_counts_paths_once_and_checks_only_applied_sources(shell: CabinShell) -> None:
    glass = "glass_side_rear"
    box = ((-1, -1, -1), (3, 1, 2))
    patch = MaterialPatch(glass, "headliner", *box)
    result = early_impulses(
        shell,
        material_patch=patch,
        max_order=2,
        surface_pressure_tags=(glass, "headliner"),
        **BATCH,
    )
    assert not result.surface_by_order[glass].any()
    np.testing.assert_array_equal(
        result.surface_by_order["headliner"][0, 0, 2], result.by_order[0, 0, 2]
    )
    assert result.patch_path_counts[0, 0, 2] == 5  # Includes a path between two windows.
    assert not result.patch_path_counts.flags.writeable
    assert not result.surface_path_counts[glass].any()
    assert result.surface_path_counts["headliner"][0, 0, 2] == 5
    same = MaterialPatch(glass, glass, *box, profile=PROFILE)
    control = early_impulses(shell, material_patch=same, max_order=2, **BATCH)
    np.testing.assert_array_equal(control.patch_path_counts, result.patch_path_counts)
    np.testing.assert_array_equal(control.surface_path_counts[glass], result.patch_path_counts)

    # The first receiver has no visible floor reflection at this order.
    profile = _roof_band((500, 4000))
    floor = replace(profile.sources["floor_foam"], frequency_range_hz=(500, 4000))
    limited = dict(
        BATCH,
        receiver_positions=MICS[:1],
        profile=replace(profile, sources={**profile.sources, "floor_foam": floor}),
    )
    covered = MaterialPatch("headliner", glass, *box)
    assert early_impulses(shell, material_patch=covered, **limited).patch_path_counts.any()
    with pytest.raises(ValueError, match="carpet.*floor_foam"):
        early_impulses(shell, material_patch=replace(covered, material_tag="carpet"), **limited)


def test_local_profile_replaces_roof_band_and_checks_extended_reaction(shell: CabinShell) -> None:
    # Replacing every roof hit removes the base profile's roof band restriction.
    box = ((-1, -1, -1), (3, 1, 2))
    replacement = MaterialPatch("headliner", "headliner", *box, profile=PROFILE)
    args = dict(BATCH, extended_reaction_tags=["headliner"])
    expected = early_impulses(shell, **args)
    args["profile"] = _roof_band((500, 4000))
    actual = early_impulses(shell, material_patch=replacement, **args)
    np.testing.assert_array_equal(actual.samples, expected.samples)
    glass = PROFILE.surfaces["glass_side_rear"]
    rigid = replace(PROFILE, surfaces={**PROFILE.surfaces, "headliner": glass})
    with pytest.raises(ValueError, match="headliner"):
        early_impulses(shell, material_patch=replace(replacement, profile=rigid), **args)


def test_default_order_and_silent_channels(shell: CabinShell) -> None:
    direct = early_impulses(shell, max_order=0, **BATCH)
    first = early_impulses(shell, **BATCH)
    np.testing.assert_array_equal(first.path_counts, [[[0, 3], [1, 4], [0, 0]]])
    np.testing.assert_array_equal(direct.path_counts, first.path_counts[:, :, :1])
    np.testing.assert_array_equal(direct.samples, first.by_order[:, :, 0])
    assert not first.samples[0, 2].any() and first.samples[0, 0].any()
    poses = directional_impulses(
        shell,
        spec=SPEC,
        profile=PROFILE,
        air=AIR,
        sources=[DeviceSpec(position_m=SOURCE, orientation_deg=(0, 0, 90))],
        receivers=[DeviceSpec(position_m=xyz, orientation_deg=(0, 0, -90)) for xyz in MICS],
        sample_rate_hz=16000,
    )
    np.testing.assert_array_equal(poses.by_order, first.by_order)
    np.testing.assert_array_equal(poses.path_counts, first.path_counts)
    extended = early_impulses(shell, **BATCH, path_duration_s=0.2)
    assert extended.by_order.shape == (1, 3, 2, 3200)
    np.testing.assert_array_equal(extended.path_counts, first.path_counts)
    np.testing.assert_array_equal(extended.by_order[..., :1280], first.by_order)
    assert not extended.samples[0, 2].any()


def test_worker_result_serialization(shell: CabinShell) -> None:
    result = early_impulses(shell, **BATCH)
    # Process workers serialize the entire response, including the per-tag counts.
    restored = pickle.loads(pickle.dumps(result))
    fields = asdict(result)
    np.testing.assert_array_equal(restored.by_order, result.by_order)
    np.testing.assert_array_equal(restored.path_counts, result.path_counts)
    for tag, counts in result.surface_path_counts.items():
        np.testing.assert_array_equal(restored.surface_path_counts[tag], counts)
        np.testing.assert_array_equal(fields["surface_path_counts"][tag], counts)


def test_invalid_batch_and_material_coverage(shell: CabinShell) -> None:
    for invalid in (
        {"sample_rate_hz": 44100},
        {"sample_rate_hz": 16000.0},
        {"max_order": True},
        {"extended_reaction_tags": "carpet"},
        {"extended_reaction_tags": None},
        {"extended_reaction_tags": [False]},
        {"surface_pressure_tags": "carpet"},
        {"surface_pressure_tags": None},
        {"surface_pressure_tags": ["roof"]},
        {"surface_pressure_tags": ["headliner", "headliner"]},
        {"max_order": 4},
        {"source_positions": SOURCE},
        {"receiver_positions": []},
        {"receiver_positions": [MICS[0], SOURCE]},
        {"source_positions": [SOURCE, (0.785, -0.355, 0.90)]},  # Inside the driver.
    ):
        with pytest.raises(ValueError):
            early_impulses(shell, **{**BATCH, **invalid})
    # Both Miki bands cover 400–6000 Hz but exclude one transition endpoint.
    roof = PROFILE.surfaces["headliner"]
    for sigma in (7000, 20_000):
        invalid_roof = replace(roof, model=replace(roof.model, flow_resistivity=sigma))
        profile = replace(PROFILE, surfaces={**PROFILE.surfaces, "headliner": invalid_roof})
        with pytest.raises(ValueError, match="Miki"):
            early_impulses(shell, **{**BATCH, "profile": profile})


@pytest.mark.parametrize("occupied", [False, True])
def test_pickup_device_clearance(occupied: bool) -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/pickup.json")
    cabin = build_cabin(spec, seats=True, occupants=occupied)
    assert spec.transducers
    device = spec.transducers.arbitrary_devices[0]
    points = device_positions(device, [[-0.06, 0, 0], [0, 0, 0], [0.06, 0, 0]])
    args = dict(
        spec=spec,
        profile=PROFILE,
        source_positions=[[0.94, -0.05, 1.15]],
        sample_rate_hz=16000,
        max_order=0,
    )
    paths = early_impulses(cabin, receiver_positions=points, **args)
    np.testing.assert_array_equal(paths.path_counts, np.ones((1, 3, 1)))
    # The original pose clears the seat but lies inside the front passenger.
    original = [[0.86, 0.41, 0.69]]
    if occupied:
        with pytest.raises(ValueError, match="receiver 0.*inside"):
            early_impulses(cabin, receiver_positions=original, **args)
    else:
        early_impulses(cabin, receiver_positions=original, **args)


@pytest.mark.parametrize(
    "name, ns, nr, visible",
    [
        ("hatchback", 4, 2, 4),
        ("coupe", 4, 2, 2),
        ("pickup", 6, 4, 16),
        ("sedan", 6, 4, 17),
        ("suv", 8, 6, 26),
        ("mpv_3row", 12, 8, 48),
    ],
)
def test_occupied_channel_layouts(
    name: str, ns: int, nr: int, visible: int, tmp_path: Path
) -> None:
    spec = load_cabin_spec(CONFIGS / f"vehicles/{name}.json")
    devices = resolve_transducers(spec)
    src, mic = devices.speaker_layout, devices.mic_array_layout
    assert isinstance(src, tuple) and isinstance(mic, tuple)
    result = early_rir_tensor(
        spec,
        profile=PROFILE,
        sources=src,
        receivers=mic,
        sample_rate_hz=16000,
        max_order=0,
        occupants=True,
        seed=19,
    )
    path = tmp_path / "array.h5"
    save_hdf5(path, result)
    tensor = load_hdf5(path)
    assert tensor.rirs.shape == (ns, nr, 1280)
    assert tensor.metadata["source_normalization"] == "green"
    assert tensor.metadata["source_positions"] == [list(p.position_m) for p in src]
    assert tensor.metadata["receiver_positions"] == [list(p.position_m) for p in mic]
    direct = np.asarray(tensor.metadata["path_counts"])[:, :, 0]
    assert direct.sum() == visible
    np.testing.assert_array_equal(np.any(tensor.rirs, axis=2), direct)
