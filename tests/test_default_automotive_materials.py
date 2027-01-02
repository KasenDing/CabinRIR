"""Verify configs/materials/default_automotive_materials.json and bounded sampling."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.materials import (
    AUTOMOTIVE_ALLOWED_COMBINATIONS,
    AUTOMOTIVE_COMMON_BAND_HZ,
    AUTOMOTIVE_SI_LIMITS,
    Air,
    MaterialBounds,
    MaterialProfile,
    automotive_material_bounds,
    default_automotive_profile,
    load_material_profile,
    sample_material_profile,
)
from cabinrir.materials.randomizer import _numeric_fields
from cabinrir.surfaces import SURFACE_TAGS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "configs/materials/default_automotive_materials.json"
EXAMPLE_JSON = ROOT / "configs/materials/illustrative_cabin.json"


def test_default_automotive_profile_validates_and_matches_json(tmp_path: Path) -> None:
    profile = load_material_profile(DEFAULT_JSON)
    assert profile.surfaces.keys() == SURFACE_TAGS
    assert profile == default_automotive_profile()
    assert profile.to_dict() == json.loads(DEFAULT_JSON.read_text(encoding="utf-8"))

    copy = tmp_path / "default_copy.json"
    copy.write_text(json.dumps(profile.to_dict(), allow_nan=False), encoding="utf-8")
    assert load_material_profile(copy) == profile

    # Every impedance model source must cite primary literature with a DOI/URL and band.
    for tag, surface in profile.surfaces.items():
        source = profile.sources[surface.model_source]
        assert source.kind == "literature", tag
        assert "https://" in source.reference, tag
        assert source.frequency_range_hz is not None, tag
        low, high = source.frequency_range_hz
        assert low <= AUTOMOTIVE_COMMON_BAND_HZ[0]
        assert high >= AUTOMOTIVE_COMMON_BAND_HZ[1]
        assert 0.1 <= surface.scattering <= 1.0


def test_default_profile_common_band_passivity_and_trends() -> None:
    profile = load_material_profile(DEFAULT_JSON)
    grid = np.linspace(500.0, 2000.0, 301)
    for tag, surface in profile.surfaces.items():
        profile.check_source_bands(tag, grid)
        z = surface.model.surface_impedance(grid)
        alpha = surface.model.absorption(grid)
        diffuse = surface.diffuse_absorption(grid)
        assert np.all(np.isfinite(z) & (z.real >= 0)), tag
        assert np.all(np.isfinite(alpha) & (0 <= alpha) & (alpha <= 1)), tag
        assert np.all(np.isfinite(diffuse) & (0 <= diffuse) & (diffuse <= 1)), tag

    # Endpoints outside the declared [500, 2000] Hz common band are rejected.
    with pytest.raises(ValueError, match="499 Hz"):
        profile.check_source_bands("headliner", [499])
    with pytest.raises(ValueError, match="2001 Hz"):
        profile.check_source_bands("headliner", [2001])
    with pytest.raises(ValueError, match="2001 Hz"):
        profile.check_source_bands("door_panel", [2001])

    # Physical ordering at 1 kHz (normal incidence): seats > headliner > carpet > hard trim/glass.
    at_1k = {tag: float(s.model.absorption([1000.0])[0]) for tag, s in profile.surfaces.items()}
    assert at_1k["seat_fabric"] > at_1k["seat_leather"] > at_1k["headliner"]
    assert at_1k["headliner"] > at_1k["carpet"] > at_1k["dashboard_trim"]
    assert at_1k["carpet"] > at_1k["glass_side_rear"] > at_1k["glass_windshield"]
    assert at_1k["carpet"] > at_1k["door_panel"]
    assert at_1k["occupant"] > at_1k["glass_windshield"]


def test_default_profile_improves_on_illustrative_against_in_car_references() -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(ROOT / "scripts"))
        from _material_checks import installed

    table = installed.default_profile_comparison()
    assert table in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")

    air = Air()
    example = load_material_profile(EXAMPLE_JSON)
    default = load_material_profile(DEFAULT_JSON)

    # Pyzik (2016) 1 kHz normal-incidence floor (0.27) and headliner (0.38) readings.
    for tag, pyzik_1k, z_aretz in (
        ("carpet", 0.27, 1.7 - 3.3j),
        ("headliner", 0.38, 3.4 - 4.4j),
    ):
        a_ex = float(example.surfaces[tag].model.absorption([1000.0], air=air)[0])
        a_def = float(default.surfaces[tag].model.absorption([1000.0], air=air)[0])
        assert abs(a_def - pyzik_1k) < abs(a_ex - pyzik_1k)

        r_car = (z_aretz - 1) / (z_aretz + 1)
        z_ex = example.surfaces[tag].model.surface_impedance([1000.0], air=air)[0] / air.z0
        z_def = default.surfaces[tag].model.surface_impedance([1000.0], air=air)[0] / air.z0
        err_ex = abs((z_ex - 1) / (z_ex + 1) - r_car)
        err_def = abs((z_def - 1) / (z_def + 1) - r_car)
        assert err_def < 0.05 < err_ex


def test_default_profile_cli_check_materials(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["cabinrir", "check-materials", str(DEFAULT_JSON), "--frequencies", "500", "1000", "2000"],
    )
    main()
    out = capsys.readouterr().out
    assert "Checked all surfaces at 500, 1000, 2000 Hz." in out

    monkeypatch.setattr(
        sys,
        "argv",
        ["cabinrir", "check-materials", str(DEFAULT_JSON)],
    )
    main()
    summary = capsys.readouterr().out
    assert "All surfaces | unspecified | [500, 2000]" in summary

    monkeypatch.setattr(
        sys,
        "argv",
        ["cabinrir", "check-materials", str(DEFAULT_JSON), "--frequencies", "2001"],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "2001 Hz" in capsys.readouterr().err


@pytest.mark.parametrize("all_angles", [False, True])
@pytest.mark.parametrize(
    "dt",
    [0.999 / (8 * 2000), 0.999 / (8 * 2000 * np.sqrt(3))],
    ids=["fcc", "cartesian"],
)
def test_default_profile_pffdtd_passive_boundary_fits(dt: float, all_angles: bool) -> None:
    pytest.importorskip("scipy")
    from cabinrir.solvers.pffdtd_boundary import fit_profile

    profile = load_material_profile(DEFAULT_JSON)
    air = Air(c0=343.2)
    fits = fit_profile(
        profile,
        SURFACE_TAGS,
        air=air,
        time_step_s=dt,
        frequency_range_hz=(500, 2000),
        max_reflection_error=0.02,
        all_angles=all_angles,
    )
    assert set(fits) == SURFACE_TAGS
    for tag, fit in fits.items():
        assert fit.max_error <= 0.02, tag
        assert fit.all_angles is all_angles


def test_automotive_bounds_si_distributions_across_200_seeds() -> None:
    """Verify Issue #7: parameter distributions stay strictly within documented SI bounds."""
    grid = (500.0, 1000.0, 1500.0, 2000.0)
    bounds = automotive_material_bounds(frequencies_hz=grid)
    assert bounds.profiles[0] == load_material_profile(DEFAULT_JSON)

    seen_per_field: dict[str, set[float]] = {path: set() for path in AUTOMOTIVE_SI_LIMITS}
    seen_tuples: dict[tuple[str, ...], set[tuple[float, ...]]] = {
        fields: set() for fields in AUTOMOTIVE_ALLOWED_COMBINATIONS
    }
    seen_sources: dict[str, set[str]] = {tag: set() for tag in SURFACE_TAGS}

    for seed in range(200):
        draw = sample_material_profile(seed, bounds=bounds)
        # Exact deterministic replay and JSON round-trip.
        replay = sample_material_profile(seed, bounds=bounds)
        assert draw == replay
        assert MaterialProfile.from_dict(draw.to_dict()) == draw

        values = dict(_numeric_fields(draw.to_dict()["surfaces"]))
        for path, (low, high) in AUTOMOTIVE_SI_LIMITS.items():
            assert path in values, f"missing SI field {path} for seed {seed}"
            val = values[path]
            assert np.isfinite(val) and low <= val <= high, (
                f"seed {seed}: {path}={val} outside [{low}, {high}]"
            )
            seen_per_field[path].add(val)

        for fields, allowed in AUTOMOTIVE_ALLOWED_COMBINATIONS.items():
            row = tuple(values[path] for path in fields)
            assert row in allowed, f"seed {seed}: {fields}={row} not in allowed combinations"
            seen_tuples[fields].add(row)

        for tag, surface in draw.surfaces.items():
            seen_sources[tag].add(surface.model_source)
            draw.check_source_bands(tag, grid)
            z = surface.model.surface_impedance(grid, air=bounds.air)
            alpha = surface.model.absorption(grid, air=bounds.air)
            assert np.all(np.isfinite(z) & (z.real >= 0)), (seed, tag)
            assert np.all(np.isfinite(alpha) & (0 <= alpha) & (alpha <= 1)), (seed, tag)
            assert 0.1 <= surface.scattering <= 1.0

    # Every documented specimen combination across all zones is exercised over 200 seeds.
    for fields, allowed in AUTOMOTIVE_ALLOWED_COMBINATIONS.items():
        assert seen_tuples[fields] == allowed, f"not all combinations visited for {fields}"
    assert seen_per_field["dashboard_trim.model.surface_mass"] == {2.3058, 2.745, 3.3855}
    assert seen_per_field["door_panel.model.air_gap"] == {0.0135, 0.0841}
    assert len(seen_sources["glass_windshield"]) == 3
    assert len(seen_sources["seat_fabric"]) == 3
    assert len(seen_sources["headliner"]) == 4
    assert len(seen_sources["carpet"]) == 3
    assert len(seen_sources["dashboard_trim"]) == 3
    assert len(seen_sources["door_panel"]) == 2
    assert len(seen_sources["occupant"]) == 5


def test_automotive_bounds_reject_out_of_bound_si_and_crossed_specimens() -> None:
    bounds = automotive_material_bounds()
    p0, p1, p2, p3, p4 = bounds.profiles

    # Out-of-band frequency rejected before any draw.
    for outside in (499.0, 2001.0):
        with pytest.raises(ValueError, match="outside"):
            automotive_material_bounds(frequencies_hz=[outside])

    # Mutating a single SI field 1 ULP past its upper or lower bound must fail.
    bad_dash = replace(
        p0,
        surfaces={
            **p0.surfaces,
            "dashboard_trim": replace(
                p0.surfaces["dashboard_trim"],
                model=replace(
                    p0.surfaces["dashboard_trim"].model,
                    surface_mass=float(np.nextafter(3.3855, np.inf)),
                ),
            ),
        },
    )
    with pytest.raises(ValueError, match=r"dashboard_trim\.model\.surface_mass"):
        replace(bounds, profiles=(bad_dash, p1, p2, p3, p4))

    # Cross-paper JCA mixing (Liu A1 thickness + Liu B1 flow resistivity) passes
    # individual SI limits but must be rejected by allowed_combinations.
    mixed_carpet = replace(
        p0,
        surfaces={
            **p0.surfaces,
            "carpet": replace(
                p0.surfaces["carpet"],
                model=replace(p0.surfaces["carpet"].model, flow_resistivity=65795.0),
            ),
        },
    )
    with pytest.raises(ValueError, match="not an allowed combination"):
        replace(bounds, profiles=(mixed_carpet, p1, p2, p3, p4))


def test_linked_automotive_subset_respects_si_bounds_across_100_seeds() -> None:
    """Linked zones on the first three full profiles preserve SI limits and combinations."""
    full = automotive_material_bounds()
    subset = MaterialBounds(
        profiles=full.profiles[:3],
        frequencies_hz=(500.0, 1000.0, 2000.0),
        limits=AUTOMOTIVE_SI_LIMITS,
        allowed_combinations=AUTOMOTIVE_ALLOWED_COMBINATIONS,
        linked_zones=(("glass", "dashboard_trim"), ("seats", "carpet")),
    )
    for seed in range(100):
        draw = sample_material_profile(seed, bounds=subset)
        assert (
            draw.surfaces["glass_windshield"].model_source.split(".")[0]
            == draw.surfaces["dashboard_trim"].model_source.split(".")[0]
        )
        assert (
            draw.surfaces["seat_fabric"].model_source.split(".")[0]
            == draw.surfaces["carpet"].model_source.split(".")[0]
        )
        values = dict(_numeric_fields(draw.to_dict()["surfaces"]))
        for path, (low, high) in AUTOMOTIVE_SI_LIMITS.items():
            assert low <= values[path] <= high
        for fields, allowed in AUTOMOTIVE_ALLOWED_COMBINATIONS.items():
            assert tuple(values[path] for path in fields) in allowed
