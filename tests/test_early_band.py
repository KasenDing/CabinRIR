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
from cabinrir.materials import Air, MaterialProfile, load_material_profile
from cabinrir.rendering import (
    device_positions,
    directional_impulses,
    early_impulses,
    early_response,
    early_rir_tensor,
)
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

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
    args = dict(**scene, sample_rate_hz=rate)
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
                expected = sum(any(hit.tag == tag for hit in p.reflections) for p in paths)
                assert values[0, i, order] == expected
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
