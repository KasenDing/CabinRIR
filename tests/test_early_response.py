"""Coherent image-source checks on generated air cavities."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import build_shell
from cabinrir.materials import Air, load_material_profile
from cabinrir.rendering import DirectPath, MaterialPatch, Reflection, early_response

pytestmark = pytest.mark.solvers_cpu

ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
F = np.array([1500, 600, 1500, 4000])
SOURCE = DeviceSpec(position_m=(1.0, 0.05, 0.6), orientation_deg=(0, 0, 0))
MIC = DeviceSpec(position_m=(1.4, 0.05, 0.6), orientation_deg=(0, 0, 180))


def test_floor_image_and_local_directional_null() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    air = Air(c0=340)
    shell = build_shell(spec, c0=air.c0)
    args = dict(spec=spec, profile=PROFILE, air=air, frequencies_hz=F)

    # A vertical half-space pattern with a horizontal null isolates the floor.
    def down(bearing: tuple[float, ...], frequencies: np.ndarray) -> np.ndarray:
        return max(-bearing[2], 0) * np.exp(-2j * np.pi * frequencies * 0.0001)

    def cardioid(bearing: tuple[float, ...], frequencies: np.ndarray) -> float:
        return (1 + bearing[0]) / 2

    result = early_response(
        shell, source=SOURCE, receiver=MIC, source_gain=down, receiver_gain=cardioid, **args
    )
    assert result.paths[0].reflection is None and not result.paths[0].transfer.any()
    (floor,) = (path for path in result.paths if path.transfer.any())
    assert floor.reflection.tag == "carpet"
    assert floor.reflection.point_m == pytest.approx((1.2, 0.05, 0.0))
    length = np.hypot(0.4, 1.2)
    mu = 1.2 / length
    assert floor.distance_m == pytest.approx(length)
    assert floor.delay_s == pytest.approx(length / 340)
    assert floor.reflection.incidence_cosine == pytest.approx(mu)
    for bearing in (floor.departure_xyz, floor.arrival_xyz):
        assert bearing == pytest.approx((0.4 / length, 0, -mu))
    mat = PROFILE.surfaces["carpet"]
    z = mat.model.surface_impedance(F, air=air)
    reflection = (z - air.z0 / mu) / (z + air.z0 / mu)
    pressure = mu * (1 + 0.4 / length) / 2 * np.sqrt(1 - mat.scattering) * reflection
    expected = pressure * np.exp(-2j * np.pi * F * (length / 340 + 0.0001)) / (4 * np.pi * length)
    np.testing.assert_allclose(result.total, expected, atol=1e-14)
    np.testing.assert_array_equal(result.frequencies_hz, F)
    reverse = early_response(
        shell, source=MIC, receiver=SOURCE, source_gain=cardioid, receiver_gain=down, **args
    )
    np.testing.assert_allclose(reverse.total, expected, atol=1e-14)


def test_material_patch_bounds_and_tags() -> None:
    lo = [0, -1, 1]
    patch = MaterialPatch("headliner", "glass_side_rear", lo, (2, 1, 1.4))
    lo[0] = 5
    hit = Reflection((0, 1, 1.4), "headliner", 1)
    assert patch.covers(hit)
    assert patch.covers(replace(hit, point_m=(-5e-10, 1, 1.4)))
    assert not patch.covers(replace(hit, point_m=(-2e-9, 1, 1.4)))
    assert not patch.covers(replace(hit, tag="carpet"))
    assert "reaction" not in patch.to_dict()
    for invalid_reaction in (None, True, 0, "auto", ["extended"]):
        with pytest.raises(ValueError, match="reaction"):
            MaterialPatch.from_dict({**patch.to_dict(), "reaction": invalid_reaction})
    for invalid in (None, {}, {"extra": 1}, {"profile": None}, {"profile": {}}):
        with pytest.raises(ValueError):
            MaterialPatch.from_dict(invalid)
    for bad in (
        {"surface_tag": "roof"},
        {"material_tag": "glass"},
        {"material_tag": "headliner"},
        {"profile": PROFILE.to_dict()},
        {"lower_m": (0, False, 1)},
        {"upper_m": (2, 1)},
        {"lower_m": (np.nan, 0, 0)},
        {"upper_m": (2, 1, np.inf)},
        {"upper_m": (2, 1, 1)},
        {"lower_m": (0, 2, 1)},
    ):
        with pytest.raises(ValueError, match="patch"):
            replace(patch, **bad)


def test_patch_area_excludes_dashboard_and_seat_mount() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True)
    patch = MaterialPatch(
        "carpet", "carpet", (0.25, 0.10, -0.01), (0.75, 0.62, 0.01), profile=PROFILE
    )
    # The dashboard ends at 0.51 m. The mount starts at 0.70 m and
    # spans 0.20 m across the footwell. The console ends at Y = 0.095 m.
    expected = (0.75 - 0.51) * 0.52 - (0.75 - 0.70) * 0.20
    assert patch.area_m2(shell, spec=spec) == pytest.approx(expected, abs=1e-12)
    assert replace(patch, surface_tag="seat_leather").area_m2(shell, spec=spec) == 0
    whole = replace(patch, lower_m=(-1, -2, -1), upper_m=(5, 2, 2))
    assert whole.area_m2(shell, spec=spec) == shell.report.area_by_tag_m2["carpet"]
    with pytest.raises(ValueError, match="since shell verification"):
        patch.area_m2(replace(shell, report=replace(shell.report, area_by_tag_m2={})), spec=spec)


def test_patch_area_measures_slope_even_when_no_vertex_lies_inside() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec)
    z = spec.envelope.sill_height
    patch = MaterialPatch("glass_windshield", "carpet", (0, -0.15, z + 0.1), (1, 0.15, z + 0.3))
    expected = 0.3 * 0.2 / np.sin(np.deg2rad(spec.envelope.windshield_rake_deg))
    assert patch.area_m2(shell, spec=spec) == pytest.approx(expected, abs=1e-12)
    left = replace(patch, upper_m=(1, 0, z + 0.3))
    right = replace(patch, lower_m=(0, 0, z + 0.1))
    split = left.area_m2(shell, spec=spec) + right.area_m2(shell, spec=spec)
    assert split == pytest.approx(expected, abs=1e-12)


def test_patch_area_uses_nominal_box_without_thickening_contacts() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec)
    patch = MaterialPatch("carpet", "headliner", (0, -0.1, 0), (0.2, 0.1, 0.2))
    assert patch.area_m2(shell, spec=spec) == pytest.approx(0.04, abs=1e-12)
    raised = replace(patch, lower_m=(0, -0.1, 5e-10))
    assert raised.covers(Reflection((0.1, 0, 0), "carpet", 1))
    assert raised.area_m2(shell, spec=spec) == 0
    edge = replace(patch, lower_m=(-1, -1, 0), upper_m=(0, 1, 0.2))
    assert edge.area_m2(shell, spec=spec) == 0
    corner = replace(edge, lower_m=(-1, spec.envelope.cabin_width_shoulder / 2, 0))
    assert corner.area_m2(shell, spec=spec) == 0


def test_material_patch_resolves_each_hit_between_opposite_windows() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec)
    glass = "glass_side_rear"
    patch = MaterialPatch(glass, "headliner", (0, 0.5, 0), (2, 1, 1))
    args = dict(
        spec=spec,
        profile=PROFILE,
        frequencies_hz=F,
        max_order=2,
        extended_reaction_tags=["headliner"],
    )
    before = early_response(shell, source=SOURCE, receiver=MIC, **args)
    result = early_response(shell, source=SOURCE, receiver=MIC, material_patch=patch, **args)
    reverse = early_response(shell, source=MIC, receiver=SOURCE, material_patch=patch, **args)
    np.testing.assert_allclose(result.total, reverse.total, rtol=0, atol=1e-13)
    windows = set()
    for old, new in zip(before.paths, result.paths, strict=True):
        assert old.reflections == new.reflections
        assert old.distance_m == new.distance_m and old.delay_s == new.delay_s
        assert old.material_tags == tuple(hit.tag for hit in old.reflections)
        if old.material_tags == new.material_tags:
            np.testing.assert_array_equal(old.transfer, new.transfer)
        if old.material_tags != (glass, glass):
            continue
        windows.add(new.material_tags)
        expected = np.exp(-2j * np.pi * F * old.delay_s) / (4 * np.pi * old.distance_m)
        for hit, tag in zip(new.reflections, new.material_tags, strict=True):
            right = hit.point_m[1] > 0
            assert tag == ("headliner" if right else glass)
            expected *= PROFILE.surfaces[tag].specular_gain(
                F, incidence_cosine=hit.incidence_cosine, extended_reaction=right
            )
        np.testing.assert_allclose(new.transfer, expected, rtol=0, atol=1e-14)
    assert windows == {(glass, "headliner"), ("headliner", glass)}


@pytest.mark.parametrize("inside", [None, "extended", "local"])
def test_same_tag_on_opposite_windows_uses_each_profile_once(inside: str | None) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec)
    glass = "glass_side_rear"
    window = replace(PROFILE.surfaces["headliner"], scattering=0.6)
    second = replace(PROFILE, surfaces={**PROFILE.surfaces, glass: window})
    outside = PROFILE
    if inside == "local":
        outside, second = second, PROFILE
    patch = MaterialPatch(glass, glass, (0, 0.5, 0), (2, 1, 1), profile=second, reaction=inside)
    args = dict(
        spec=spec,
        profile=outside,
        frequencies_hz=F,
        max_order=2,
        extended_reaction_tags=[glass] if inside == "local" else [],
    )
    base = early_response(shell, source=SOURCE, receiver=MIC, **args)
    result = early_response(shell, source=SOURCE, receiver=MIC, material_patch=patch, **args)
    reverse = early_response(shell, source=MIC, receiver=SOURCE, material_patch=patch, **args)
    np.testing.assert_allclose(result.total, reverse.total, rtol=0, atol=1e-13)
    orders = set()
    for old, new in zip(base.paths, result.paths, strict=True):
        assert new.reflections == old.reflections and new.material_tags == old.material_tags
        assert new.delay_s == old.delay_s and new.distance_m == old.distance_m
        if not new.patch_hits:
            np.testing.assert_array_equal(old.transfer, new.transfer)
        if new.material_tags == (glass, glass):
            orders.add(new.patch_hits)
            expected = np.exp(-2j * np.pi * F * old.delay_s) / (4 * np.pi * old.distance_m)
            for hit in new.reflections:
                surface = (second if hit.point_m[1] > 0 else outside).surfaces[glass]
                expected *= surface.specular_gain(
                    F,
                    incidence_cosine=hit.incidence_cosine,
                    extended_reaction=inside is not None and surface is window,
                )
            np.testing.assert_allclose(new.transfer, expected, rtol=0, atol=1e-14)
    assert orders == {(0,), (1,)}

    if inside == "local":
        # Without the override, the second profile's resistor would inherit extended reaction.
        with pytest.raises(ValueError, match="glass_side_rear.*extended reaction"):
            early_response(
                shell,
                source=SOURCE,
                receiver=MIC,
                material_patch=replace(patch, reaction=None),
                **args,
            )
        return

    # A previous hit with the same tag must not suppress the other profile's band check.
    narrow = replace(PROFILE.sources["nonwoven"], frequency_range_hz=(700, 4000))
    restricted = replace(second, sources={**second.sources, "nonwoven": narrow})
    with pytest.raises(ValueError, match="glass_side_rear.*nonwoven.*600 Hz"):
        early_response(
            shell,
            source=SOURCE,
            receiver=MIC,
            material_patch=replace(patch, profile=restricted),
            **args,
        )


def test_occupied_hatchback_visibility_and_complex_sum() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    source = replace(SOURCE, position_m=(0.785, -0.55, 0.90))
    across = replace(MIC, position_m=(0.785, 0, 0.90))
    behind = replace(MIC, position_m=(1.32, -0.55, 0.90))
    args = dict(spec=spec, profile=PROFILE, frequencies_hz=F)
    for driver in (False, True):
        shell = build_cabin(spec, seats=True, occupants=driver)
        for receiver in (across, behind):
            response = early_response(shell, source=source, receiver=receiver, **args)
            paths = response.paths
            if driver and receiver == across:
                assert len(paths) == 3
                assert {p.reflection.tag for p in paths} == {
                    "glass_windshield",
                    "headliner",
                    "seat_fabric",
                }
            else:
                assert paths[0].reflection is None
                np.testing.assert_allclose(
                    paths[0].transfer, DirectPath(source, receiver).transfer(F)
                )
            assert np.linalg.norm(response.total) > 0
            np.testing.assert_allclose(response.total, np.sum([p.transfer for p in paths], axis=0))
            reverse = early_response(shell, source=receiver, receiver=source, **args)
            np.testing.assert_allclose(response.total, reverse.total, rtol=0, atol=1e-13)
            for a, b in zip(paths, reverse.paths, strict=True):
                assert a.reflection == b.reflection
                assert a.arrival_xyz == pytest.approx(b.departure_xyz)
                np.testing.assert_allclose(a.transfer, b.transfer, rtol=0, atol=1e-13)


def test_rejects_invalid_inputs_and_stale_geometry() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec)
    args = dict(spec=spec, profile=PROFILE, frequencies_hz=F, source=SOURCE, receiver=MIC)
    for bad in (
        {"receiver": SOURCE},
        {"receiver": replace(MIC, position_m=(1, 0, 0))},
        {"frequencies_hz": [500, 0]},
        {"frequencies_hz": [500, True]},
        {"source_gain": 1},
        {"source_gain": lambda d, f: [1, 2]},
        {"receiver_gain": lambda d, f: np.nan},
        {"profile": None},
        {"material_patch": {}},
    ):
        with pytest.raises(ValueError):
            early_response(shell, **{**args, **bad})
    stale = replace(shell, report=replace(shell.report, volume_m3=2.0))
    with pytest.raises(ValueError, match="verification"):
        early_response(stale, **args)


def test_no_visible_path_preserves_frequency_bins() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/coupe.json")
    shell = build_cabin(spec, seats=True)
    result = early_response(
        shell,
        spec=spec,
        profile=PROFILE,
        source=replace(SOURCE, position_m=(0.69, -0.22, 0.30)),
        receiver=replace(MIC, position_m=(1.27, -0.62, 0.16)),
        frequencies_hz=F,
    )
    assert result.paths == ()
    np.testing.assert_array_equal(result.frequencies_hz, F)
    np.testing.assert_array_equal(result.total, np.zeros_like(F, dtype=np.complex128))


def test_two_parallel_mirrors_use_one_spreading_factor() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec)
    args = dict(spec=spec, profile=PROFILE, source=SOURCE, receiver=MIC, frequencies_hz=F)
    direct = early_response(shell, max_order=0, **args)
    assert len(direct.paths) == 1 and not direct.paths[0].reflections
    np.testing.assert_array_equal(direct.total, DirectPath(SOURCE, MIC).transfer(F))
    baseline = early_response(shell, **args)
    np.testing.assert_array_equal(baseline.total, early_response(shell, max_order=1, **args).total)
    result = early_response(shell, max_order=2, **args)
    for old, new in zip(baseline.paths, result.paths[: len(baseline.paths)], strict=True):
        assert old.reflections == new.reflections
        np.testing.assert_array_equal(old.transfer, new.transfer)
    tags = ("dashboard_trim", "door_panel")
    (path,) = (
        p
        for p in result.paths
        if tuple(h.tag for h in p.reflections) == tags
        and all(h.incidence_cosine == 1 for h in p.reflections)
    )
    # At normal incidence the physical legs are 1.0, 2.45 and 1.05 m.
    assert path.distance_m == pytest.approx(4.5)
    assert path.departure_xyz == pytest.approx((-1, 0, 0))
    assert path.arrival_xyz == pytest.approx((-1, 0, 0))
    expected = np.exp(-2j * np.pi * F * 4.5 / 343) / (4 * np.pi * 4.5)
    for tag in tags:
        expected *= PROFILE.surfaces[tag].specular_gain(F, incidence_cosine=1)
    np.testing.assert_allclose(path.transfer, expected, rtol=0, atol=1e-14)
    for order in (True, 1.0, -1, 4):
        with pytest.raises(ValueError, match="max_order"):
            early_response(shell, max_order=order, **args)


def test_second_and_third_order_paths_to_the_occluded_far_side() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, seats=True, occupants=True, c0=343.2)
    source = DeviceSpec(position_m=(0.785, -0.55, 0.90), orientation_deg=(0, 0, 90))
    mic = DeviceSpec(position_m=(0.785, 0.55, 0.90), orientation_deg=(0, 0, -90))
    air = Air(c0=343.2)
    args = dict(spec=spec, profile=PROFILE, air=air, frequencies_hz=F)
    assert not early_response(shell, source=source, receiver=mic, **args).paths

    def pattern(d: tuple[float, ...], f: np.ndarray) -> np.ndarray:
        return (1 + d[0]) / 2 * np.exp(1j * f * d[2] * 0.0001)

    forward = early_response(
        shell, source=source, receiver=mic, source_gain=pattern, max_order=2, **args
    )
    reverse = early_response(
        shell, source=mic, receiver=source, receiver_gain=pattern, max_order=2, **args
    )
    expected = {"glass_windshield": 1.40868267, "headliner": 1.41199400}
    assert len(forward.paths) == len(reverse.paths) == 2
    assert np.linalg.norm(forward.total) > 0
    np.testing.assert_allclose(reverse.total, forward.total, atol=1e-13, rtol=0)
    for path in forward.paths:
        first, last = path.reflections
        assert first.tag == "glass_side_rear"
        assert path.distance_m == pytest.approx(expected.pop(last.tag), abs=1e-7)
        (back,) = (p for p in reverse.paths if p.reflection.tag == last.tag)
        assert back.reflections[-1].tag == first.tag
        for hit, other in zip(path.reflections, reversed(back.reflections), strict=True):
            assert hit.point_m == pytest.approx(other.point_m)
            assert hit.incidence_cosine == pytest.approx(other.incidence_cosine)
        assert path.departure_xyz == pytest.approx(back.arrival_xyz)
        np.testing.assert_allclose(path.transfer, back.transfer, atol=1e-13, rtol=0)

    def mic_gain(d: tuple[float, ...], f: np.ndarray) -> float:
        return (1 + d[1]) / 2

    triple = dict(args, max_order=3)
    forward = early_response(
        shell, source=source, receiver=mic, source_gain=pattern, receiver_gain=mic_gain, **triple
    )
    reverse = early_response(
        shell, source=mic, receiver=source, source_gain=mic_gain, receiver_gain=pattern, **triple
    )
    assert len(forward.paths) == len(reverse.paths) == 13
    np.testing.assert_allclose(forward.total, reverse.total, rtol=0, atol=1e-13)
    tags = ("occupant", "glass_side_rear", "glass_windshield")
    (path,) = (p for p in forward.paths if tuple(h.tag for h in p.reflections) == tags)
    assert path.reflections == (path.reflection, path.second_reflection, path.third_reflection)

    # Independent source images across the driver, side glass and windshield.
    distance = 1.571771184678
    assert path.distance_m == pytest.approx(distance, abs=1e-9)
    assert path.delay_s == pytest.approx(distance / air.c0, abs=1e-11)
    points = [source.position_m, *(h.point_m for h in path.reflections), mic.position_m]
    legs = np.diff(points, axis=0)
    rays = legs / np.linalg.norm(legs, axis=1, keepdims=True)
    # Local bearing at +90° source and −90° receiver looking back along the final leg.
    departure = (rays[0, 1], -rays[0, 0], rays[0, 2])
    arrival = (rays[-1, 1], -rays[-1, 0], -rays[-1, 2])
    assert path.departure_xyz == pytest.approx(departure)
    assert path.arrival_xyz == pytest.approx(arrival)
    pressure = pattern(departure, F) * mic_gain(arrival, F)
    pressure *= np.exp(-2j * np.pi * F * distance / air.c0) / (4 * np.pi * distance)
    # Reflection reverses the normal component, so the direction jump has length 2 cos θ.
    cosines = np.linalg.norm(np.diff(rays, axis=0), axis=1) / 2
    for hit, mu in zip(path.reflections, cosines, strict=True):
        assert hit.incidence_cosine == pytest.approx(mu, abs=1e-12)
        mat = PROFILE.surfaces[hit.tag]
        z = mat.model.surface_impedance(F, air=air) * mu
        pressure *= np.sqrt(1 - mat.scattering) * (z - air.z0) / (z + air.z0)
    np.testing.assert_allclose(path.transfer, pressure, atol=1e-12, rtol=0)


def test_only_reflections_require_scattering_evidence() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec)
    sources = dict(PROFILE.sources)
    sources["scattering"] = replace(sources["scattering"], frequency_range_hz=(500, 3150))
    profile = replace(PROFILE, sources=sources)
    args = dict(spec=spec, source=SOURCE, receiver=MIC, profile=profile, frequencies_hz=F)
    assert early_response(shell, max_order=0, **args).paths
    with pytest.raises(ValueError, match="carpet.*scattering.*4000 Hz"):
        early_response(shell, max_order=1, **args)


def test_only_selected_hits_use_extended_reaction() -> None:
    from cabinrir.materials import LimpSheet, MikiModel, PorousStack

    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    air = Air(c0=341)
    shell = build_shell(spec, c0=air.c0)
    carpet = PROFILE.surfaces["carpet"]
    stack = PorousStack((MikiModel(16000, 0.0065), LimpSheet(1.7), carpet.model), air_gap=0.03)
    surfaces = {**PROFILE.surfaces, "carpet": replace(carpet, model=stack)}
    args = dict(
        spec=spec,
        air=air,
        profile=replace(PROFILE, surfaces=surfaces),
        source=SOURCE,
        receiver=MIC,
        frequencies_hz=F,
        max_order=3,
        source_gain=lambda xyz, f: (1 + xyz[0]) / 2,
        receiver_gain=lambda xyz, f: np.exp(-2j * np.pi * f * 0.0001),
    )
    local = early_response(shell, **args)
    result = early_response(shell, **args, extended_reaction_tags=["carpet"])
    angles = set()
    orders = set()
    for original, path in zip(local.paths, result.paths, strict=True):
        assert path.reflections == original.reflections
        if not any(hit.tag == "carpet" for hit in path.reflections):
            np.testing.assert_array_equal(path.transfer, original.transfer)
            continue
        orders.add(len(path.reflections))
        pressure = (1 + path.departure_xyz[0]) / (8 * np.pi * path.distance_m)
        expected = pressure * np.exp(-2j * np.pi * F * (path.delay_s + 0.0001))
        for hit in path.reflections:
            mu = hit.incidence_cosine
            if hit.tag == "carpet":
                angles.add(round(mu, 3))
                expected *= np.sqrt(1 - carpet.scattering) * stack.plane_wave_reflection(
                    F, incidence_cosine=mu, air=air
                )
            else:
                expected *= surfaces[hit.tag].specular_gain(F, incidence_cosine=mu, air=air)
        np.testing.assert_allclose(path.transfer, expected, atol=1e-14)
    assert orders == {1, 2, 3} and len(angles) > 2
    assert not np.allclose(result.total, local.total)
