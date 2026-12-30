"""Diffuse incidence, equivalent area and the limits of a supplied profile."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import Air, ResistiveMaterial, load_material_profile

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


def test_only_exposed_models_and_backings_constrain_the_band() -> None:
    sources = dict(PROFILE.sources)
    sources["trim"] = replace(sources["trim"], frequency_range_hz=(500, 2000))
    sources["car_simulation"] = replace(sources["car_simulation"], frequency_range_hz=(2000, 3000))
    profile = replace(PROFILE, sources=sources)
    assert profile.absorption_areas({"headliner": 1}, [250])["headliner"][0] > 0
    seat = {"seat_leather": 1}
    expected = PROFILE.absorption_areas(seat, [500])
    np.testing.assert_array_equal(
        profile.absorption_areas(seat, [500])["seat_leather"], expected["seat_leather"]
    )
    with pytest.raises(ValueError, match="seat_leather source 'trim'"):
        profile.absorption_areas(seat, [250])
    with pytest.raises(ValueError, match="seat_fabric"):
        PROFILE.absorption_areas({"seat_fabric": 1}, [160])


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
