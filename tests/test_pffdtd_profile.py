"""Offline checks of exposed surface tags and grid-specific boundary fits."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.materials import Air, MaterialProfile, load_material_profile
from cabinrir.solvers.pffdtd_boundary import BoundaryFit, fit_profile

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
AIR = Air(c0=343.2)
FCC_DT = 0.999 / (8 * 2000)
SETTINGS = dict(
    air=AIR, time_step_s=FCC_DT, frequency_range_hz=(200, 2000), max_reflection_error=0.025
)


@pytest.fixture(scope="module")
def profile() -> MaterialProfile:
    return load_material_profile(EXAMPLE)


@pytest.mark.parametrize("dt", [FCC_DT, FCC_DT / np.sqrt(3)], ids=["fcc", "cartesian"])
def test_exposed_models_on_solver_clock(profile: MaterialProfile, dt: float) -> None:
    tags = ["seat_leather", "glass_windshield", "seat_fabric", "glass_side_rear", "seat_leather"]
    fits = fit_profile(profile, iter(tags), **dict(SETTINGS, time_step_s=dt))
    # The two glass tags remain distinct even though they share a resistance.
    assert list(fits) == sorted(set(tags))
    f = np.linspace(200, 2000, 513)
    for tag, fit in fits.items():
        model = profile.surfaces[tag].model
        assert isinstance(fit, BoundaryFit) and fit.model == model
        assert fit.air == AIR and fit.time_step_s == dt
        assert fit.frequency_range_hz == (200, 2000)
        assert fit.max_error <= fit.max_reflection_error == 0.025
        z = model.surface_impedance(f, air=AIR)
        expected = (z - AIR.z0) / (z + AIR.z0)
        assert np.max(np.abs(fit.reflection(f) - expected)) <= 0.025


def test_unexposed_miki_layers_do_not_limit_the_band(profile: MaterialProfile) -> None:
    settings = dict(SETTINGS, frequency_range_hz=(125, 2000))
    fits = fit_profile(profile, ["occupant", "carpet"], **settings)
    assert list(fits) == ["carpet", "occupant"]
    for tag, fit in fits.items():
        assert fit.frequency_range_hz == (125, 2000)
        assert fit.model == profile.surfaces[tag].model


def test_report_each_unsupported_exposed_seat_once(profile: MaterialProfile) -> None:
    tags = ["seat_leather", "glass_windshield", "seat_fabric", "seat_leather"]
    with pytest.raises(ValueError) as caught:
        fit_profile(profile, tags, **dict(SETTINGS, frequency_range_hz=(125, 2000)))
    message = str(caught.value)
    for seat in ("seat_fabric", "seat_leather"):
        assert message.count(seat) == 1
        assert any(seat in line and "Miki" in line for line in message.splitlines())
    assert "headliner" not in message and "glass_windshield" not in message


def test_branch_limit_failure_names_the_surface(profile: MaterialProfile) -> None:
    with pytest.raises(ValueError, match="seat_fabric"):
        fit_profile(profile, ["door_panel", "seat_fabric"], max_branches=1, **SETTINGS)


@pytest.mark.parametrize("tags", [[], "carpet", ["door_panel", "hood"], [None], [1]])
def test_invalid_tags(profile: MaterialProfile, tags: object) -> None:
    with pytest.raises(ValueError):
        fit_profile(profile, tags, **SETTINGS)


def test_raw_dictionary_is_not_a_validated_profile(profile: MaterialProfile) -> None:
    with pytest.raises(ValueError):
        fit_profile(profile.to_dict(), ["door_panel"], **SETTINGS)


def test_wave_fit_requires_backing_band_but_ignores_scattering(profile: MaterialProfile) -> None:
    sources = dict(profile.sources)
    for key in ("trim", "car_simulation"):
        sources[key] = replace(sources[key], frequency_range_hz=(250, 2000))
    limited = replace(profile, sources=sources)
    assert fit_profile(limited, ["headliner"], **SETTINGS)
    with pytest.raises(ValueError, match="seat_leather.*trim.*200 Hz"):
        fit_profile(limited, ["seat_leather"], **SETTINGS)
