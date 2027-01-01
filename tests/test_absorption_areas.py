"""Diffuse incidence, equivalent area and the limits of a supplied profile."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    LimpMembrane,
    LimpSheet,
    MikiModel,
    PorousStack,
    ResistiveMaterial,
    load_material_profile,
    partitioned_absorption_area,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")


@pytest.mark.parametrize("ratio", [0.25, 1, 10, 100, 1000])
def test_resistor_closed_form(ratio: float) -> None:
    air = Air(rho0=1.15, c0=350)
    model = ResistiveMaterial(air.z0 * ratio)
    # Antiderivative of 8 r u² / (1 + r u)² from grazing to normal.
    expected = 8 / ratio**2 * (ratio + 1 - 2 * np.log1p(ratio) - 1 / (1 + ratio))
    np.testing.assert_allclose(model.diffuse_absorption([750], air=air), [expected], rtol=1e-10)


def test_seat_areas_against_angle_integration() -> None:
    frequencies = [4000, 250, 1000, 250]
    areas = {"seat_fabric": 2.5, "seat_leather": 0.7}
    air = Air(c0=330)
    contributions = PROFILE.absorption_areas(areas, frequencies, air=air)
    assert contributions.keys() == areas.keys()
    # Equal angle bins, including the projected area and solid angle weights.
    step = np.pi / (2 * 100_000)
    theta = (np.arange(100_000) + 0.5) * step
    for tag, area in areas.items():
        model = PROFILE.surfaces[tag].model
        z = model.surface_impedance(frequencies, air=air)[:, None] * np.cos(theta)
        reflected = np.abs((z - air.z0) / (z + air.z0)) ** 2
        expected = area * step * ((1 - reflected) @ np.sin(2 * theta))
        np.testing.assert_allclose(contributions[tag], expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("extended", [False, True])
def test_carpet_patches_against_angle_integration(extended: bool) -> None:
    air = Air(c0=350, rho0=1.17)
    f = np.array([2000, 500, 1000, 500])
    step = np.pi / (2 * 32768)
    theta = (np.arange(32768) + 0.5) * step
    u = np.cos(theta)[:, None]
    expected = np.zeros(len(f))
    patches = []
    for fraction, depth in [(0.7, 0.010), (0.3, 0.040)]:
        layer = MikiModel(15_000, depth)
        carpet = replace(PROFILE.surfaces["carpet"], model=layer, scattering=1.0)
        patches.append(
            (fraction, replace(PROFILE, surfaces={**PROFILE.surfaces, "carpet": carpet}))
        )
        # Integrate absorbed power separately on each rigid-backed patch.
        zc, k = layer._waves(f, air)
        q = np.sqrt(k**2 - (2 * np.pi * f / air.c0) ** 2 * (1 - u**2)) if extended else k
        z = -1j * u * zc * k / (q * np.tan(q * depth))
        r = (z - air.z0) / (z + air.z0)
        expected += 2.3 * fraction * step * np.sin(2 * theta) @ (1 - abs(r) ** 2)

    actual = partitioned_absorption_area(
        "carpet", 2.3, f, patches=patches, air=air, extended_reaction=extended
    )
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("width, count", [("octave", 257), ("third-octave", 129)])
def test_cabin_band_sums_at_matching_frequencies(width: str, count: int) -> None:
    air = Air(c0=331)
    f, area = PROFILE.sample_absorption_area_band(
        {"seat_fabric": 2.3, "carpet": 3.1},
        1000,
        width=width,
        air=air,
        extended_reaction_tags=("carpet",),
    )
    assert len(f) == count and f[count // 2] == 1000
    seat_f, seat = PROFILE.sample_absorption_band(
        "seat_fabric", 1000, width=width, incidence="diffuse", air=air
    )
    floor_f, floor = PROFILE.sample_absorption_band(
        "carpet", 1000, width=width, incidence="extended-diffuse", air=air
    )
    np.testing.assert_array_equal(f, seat_f)
    np.testing.assert_array_equal(f, floor_f)
    np.testing.assert_allclose(area, 2.3 * seat + 3.1 * floor, rtol=1e-12)
    assert area.max() < 2.3 * seat.max() + 3.1 * floor.max() - 0.005


def test_cabin_band_checks_coverage_and_total() -> None:
    # The center is supported but the lower edge falls below the Miki limit.
    with pytest.raises(ValueError, match="seat_fabric"):
        PROFILE.sample_absorption_area_band({"seat_fabric": 1}, 200, width="octave")
    with pytest.raises(ValueError, match="width"):
        PROFILE.sample_absorption_area_band({"carpet": 1}, 1000, width="half")
    with pytest.raises(ValueError, match="total"):
        PROFILE.sample_absorption_area_band(
            {"seat_fabric": 1.7e308, "carpet": 1.7e308}, 1000, width="third-octave"
        )


def test_patch_sources_checked_per_profile() -> None:
    sources = dict(PROFILE.sources)
    sources["trim"] = replace(sources["trim"], frequency_range_hz=(500, 2000))
    sources["pvc_facing"] = replace(sources["pvc_facing"], frequency_range_hz=(250, 1000))
    sources["car_simulation"] = replace(sources["car_simulation"], frequency_range_hz=(2000, 3000))
    patches = [(0.99, PROFILE), (0.01, replace(PROFILE, sources=sources))]
    for f, source in [(250, "trim"), (2000, "pvc_facing")]:
        with pytest.raises(ValueError, match=rf"patch 2.*seat_leather source '{source}'"):
            partitioned_absorption_area("seat_leather", 2, [f], patches=patches)
    expected = PROFILE.absorption_areas({"seat_leather": 2}, [500])
    actual = partitioned_absorption_area("seat_leather", 2, [500], patches=patches)
    np.testing.assert_allclose(actual, expected["seat_leather"])


@pytest.mark.parametrize(
    "fractions",
    [[], [0.48, 0.08, 0.15, 0.19], [0.9, 0.2], [1, 0], [-0.1, 1.1], [np.nan], [np.inf], [True]],
)
def test_invalid_patch_fractions(fractions: list[float]) -> None:
    with pytest.raises(ValueError, match="fraction|patches"):
        partitioned_absorption_area("carpet", 1, [500], patches=[(x, PROFILE) for x in fractions])


def test_invalid_patch_inputs() -> None:
    patches = [(1, PROFILE)]
    for invalid in (None, "carpet", [1], [(1,)], [(1, PROFILE.surfaces["carpet"])]):
        with pytest.raises(ValueError, match="patch"):
            partitioned_absorption_area("carpet", 1, [500], patches=invalid)
    with pytest.raises(ValueError, match="area"):
        partitioned_absorption_area("carpet", 0, [500], patches=patches)
    with pytest.raises(ValueError, match="unknown surface"):
        partitioned_absorption_area("floor", 1, [500], patches=patches)
    with pytest.raises(ValueError, match="boolean"):
        partitioned_absorption_area("carpet", 1, [500], patches=patches, extended_reaction=1)
    with pytest.raises(ValueError, match="patch 1.*door_panel.*porous"):
        partitioned_absorption_area("door_panel", 1, [500], patches=patches, extended_reaction=True)


def test_extended_seat_area_against_oblique_input_impedance() -> None:
    air = Air(c0=350, rho0=1.17)
    f = np.array([3200.0, 500.0, 1200.0, 500.0])
    foam = MikiModel(24_000, 0.028)
    stack = PorousStack((foam,), air_gap=0.035)
    sheet = LimpMembrane(0.075, stack)
    seat = replace(PROFILE.surfaces["seat_leather"], model=sheet, scattering=1.0)
    profile = replace(PROFILE, surfaces={**PROFILE.surfaces, "seat_leather": seat})
    areas = {"seat_leather": 1.7, "headliner": 2.4}
    local = profile.absorption_areas(areas, f, air=air)
    actual = profile.absorption_areas(areas, f, air=air, extended_reaction_tags=["seat_leather"])
    np.testing.assert_array_equal(actual["headliner"], local["headliner"])
    np.testing.assert_array_equal(
        seat.diffuse_absorption(f, air=air), sheet.diffuse_absorption(f, air=air)
    )

    # Transform the rigid-backed air impedance through the foam with the tangent
    # formula, add the membrane, then integrate over equal incidence-angle bins.
    step = np.pi / (2 * 32768)
    theta = (np.arange(32768) + 0.5) * step
    u = np.cos(theta)[:, None]
    k0 = 2 * np.pi * f / air.c0
    zc, k = foam._waves(f, air)
    q = np.sqrt(k**2 - k0**2 * (1 - u**2))
    z = zc * k / q
    gap = -1j * air.z0 / (u * np.tan(k0 * stack.air_gap * u))
    jt = 1j * np.tan(q * foam.thickness)
    backing = (gap + jt * z) / (1 + jt * gap / z)
    projected = u * (backing + 2j * np.pi * f * sheet.surface_mass)
    r = (projected - air.z0) / (projected + air.z0)
    expected = step * np.sin(2 * theta) @ (1 - abs(r) ** 2)
    np.testing.assert_allclose(actual["seat_leather"], 1.7 * expected, atol=1e-9, rtol=0)
    # The same loss applies when some reflected energy remains specular.
    partial = replace(seat, scattering=0.1)
    alpha = partial.diffuse_absorption(f, air=air, extended_reaction=True)
    np.testing.assert_array_equal(actual["seat_leather"], 1.7 * alpha)


@pytest.mark.parametrize("tags", [(), ("seat_leather",)])
def test_only_exposed_models_and_backings_constrain_the_band(tags: tuple[str, ...]) -> None:
    sources = dict(PROFILE.sources)
    sources["trim"] = replace(sources["trim"], frequency_range_hz=(500, 2000))
    sources["pvc_facing"] = replace(sources["pvc_facing"], frequency_range_hz=(250, 1000))
    sources["car_simulation"] = replace(sources["car_simulation"], frequency_range_hz=(2000, 3000))
    profile = replace(PROFILE, sources=sources)
    assert profile.absorption_areas({"headliner": 1}, [250])["headliner"][0] > 0
    seat = {"seat_leather": 1}
    expected = PROFILE.absorption_areas(seat, [500], extended_reaction_tags=tags)
    np.testing.assert_array_equal(
        profile.absorption_areas(seat, [500], extended_reaction_tags=tags)["seat_leather"],
        expected["seat_leather"],
    )
    with pytest.raises(ValueError, match="seat_leather source 'trim'"):
        profile.absorption_areas(seat, [250], extended_reaction_tags=tags)
    with pytest.raises(ValueError, match="seat_leather source 'pvc_facing'"):
        profile.absorption_areas(seat, [2000], extended_reaction_tags=tags)
    with pytest.raises(ValueError, match="seat_leather source 'trim'"):
        profile.sample_absorption_area_band(
            seat, 500, width="third-octave", extended_reaction_tags=tags
        )
    with pytest.raises(ValueError, match="seat_fabric"):
        PROFILE.absorption_areas({"seat_fabric": 1}, [160])


@pytest.mark.parametrize(
    "tags", ["carpet", ("carpet", "carpet"), ("roof",), ("headliner",), ("door_panel",)]
)
def test_extended_selection_requires_unique_supported_exposed_tags(tags: object) -> None:
    with pytest.raises(ValueError):
        PROFILE.absorption_areas(
            {"carpet": 2, "door_panel": 1}, [1000], extended_reaction_tags=tags
        )


def test_extended_diffuse_inputs() -> None:
    surface = PROFILE.surfaces["headliner"]
    with pytest.raises(ValueError, match="boolean"):
        surface.diffuse_absorption([1000], extended_reaction=1)
    with pytest.raises(ValueError, match="Air"):
        surface.diffuse_absorption([1000], air=343, extended_reaction=True)
    with pytest.raises(ValueError, match="porous"):
        PROFILE.surfaces["door_panel"].diffuse_absorption([1000], extended_reaction=True)


@pytest.mark.parametrize(
    "areas", [[], {}, {"roof": 1}, *({"carpet": x} for x in (0, -1, np.nan, np.inf, True))]
)
def test_invalid_coverage(areas: object) -> None:
    with pytest.raises(ValueError):
        PROFILE.absorption_areas(areas, [1000])


def test_invalid_grid_or_air() -> None:
    with pytest.raises(ValueError, match="frequencies_hz"):
        PROFILE.absorption_areas({"carpet": 2}, [250, True])
    with pytest.raises(ValueError, match="Air"):
        PROFILE.absorption_areas({"carpet": 2}, [250], air=343)


def test_extended_refinement_with_rear_cavity() -> None:
    # Independent adaptive integration in incidence angle for the 9 mm
    # roof board and 200 mm gap. A single 64-node rule misses by 1.05e-4.
    board = PorousStack((MikiModel(50_000, 0.009),), air_gap=0.2)
    roof = replace(PROFILE.surfaces["headliner"], model=board)
    air = Air(rho0=1.205, c0=340)
    alpha = roof.diffuse_absorption([3900, 800, 3900], air=air, extended_reaction=True)
    assert alpha[0] == pytest.approx(0.8195926728578012, abs=1e-9)
    assert alpha[0] == alpha[2]
    assert alpha[1] == roof.diffuse_absorption([800], air=air, extended_reaction=True)[0]


@pytest.mark.parametrize(
    "stack, frequency",
    [
        (PorousStack((MikiModel(15_000, 0.005), LimpSheet(0.10)), air_gap=0.05), 8000),
        # At 2868 Hz the first two estimates agree within 2e-10 but miss the
        # narrow peak. The next refinement changes absorption by over 7e-5.
        (PorousStack((MikiModel(16_000, 0.0065), LimpSheet(5.0)), air_gap=0.034), 2868),
    ],
)
def test_unresolved_sheet_resonance(stack: PorousStack, frequency: int) -> None:
    carpet = replace(PROFILE.surfaces["carpet"], model=stack)
    profile = replace(PROFILE, surfaces={**PROFILE.surfaces, "carpet": carpet})
    with pytest.raises(ValueError, match=rf"carpet.*converge.*{frequency}"):
        profile.absorption_areas({"carpet": 1}, [500, frequency], extended_reaction_tags=["carpet"])
