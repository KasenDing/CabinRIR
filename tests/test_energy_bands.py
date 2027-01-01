"""Check profile-to-energy conversion without a ray tracer or CAD installation."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    JCAModel,
    LimpMembrane,
    MaterialProfile,
    MikiModel,
    load_material_profile,
)
from cabinrir.solvers.energy_bands import resolve_profile_bands

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
CENTERS = [125, 250, 500, 1000, 2000, 4000, 8000]


@pytest.fixture
def profile() -> MaterialProfile:
    return load_material_profile(EXAMPLE)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_synthetic_control_covers_all_tags(rate: int) -> None:
    control = load_material_profile(EXAMPLE.with_name("synthetic_jca.json"))
    assert all(source.kind == "illustrative" for source in control.sources.values())
    table = resolve_profile_bands(control, list(control.surfaces), rate)
    centers = CENTERS if rate == 16000 else [*CENTERS, 16000]
    assert table.keys() == control.surfaces.keys()
    for tag, row in table.items():
        assert row["scattering"] == [0.2] * len(centers)
        model = control.surfaces[tag].model
        z = model.surface_impedance(centers)
        assert np.all(z.real > 0)
        r = (z - Air().z0) / (z + Air().z0)
        np.testing.assert_allclose(row["absorption"], 1 - abs(r) ** 2)
    assert table["seat_fabric"]["absorption"] != table["seat_leather"]["absorption"]


@pytest.mark.parametrize("rate,centers", [(16000, CENTERS), (48000, [*CENTERS, 16000])])
@pytest.mark.parametrize("trim", ["seat_fabric", "seat_leather"])
def test_native_bands_and_air(
    profile: MaterialProfile, rate: int, centers: list[int], trim: str
) -> None:
    surfaces = dict(profile.surfaces)
    foam = JCAModel(0.96, 16_000, 1.1, 100e-6, 200e-6, 0.08)
    seat = foam if trim == "seat_fabric" else LimpMembrane(0.5, foam)
    surfaces[trim] = replace(surfaces[trim], model=seat, scattering=0.45)
    synthetic = replace(profile, surfaces=surfaces)
    air = Air(c0=350, rho0=1.18)
    tags = [trim, "door_panel", "carpet", trim]
    table = resolve_profile_bands(synthetic, tags, rate, air=air)
    assert set(table) == set(tags)
    for tag, row in table.items():
        spec = surfaces[tag]
        assert set(row) == {"absorption", "scattering"}
        assert row["scattering"] == [spec.scattering] * len(centers)
        assert isinstance(row["absorption"], list)
        np.testing.assert_allclose(row["absorption"], spec.model.absorption(centers, air=air))


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("trim", ["seat_fabric", "seat_leather"])
def test_all_unsupported_used_bands(profile: MaterialProfile, rate: int, trim: str) -> None:
    with pytest.raises(ValueError) as caught:
        resolve_profile_bands(profile, ["carpet", trim, "headliner", trim], rate)
    message = str(caught.value)
    for tag in (trim, "headliner"):
        failures = [line for line in message.splitlines() if tag in line]
        assert sum("125 Hz" in line for line in failures) == 1
        assert sum("16000 Hz" in line for line in failures) == (1 if rate == 48000 else 0)
    for tag in profile.surfaces.keys() - {trim, "headliner"}:
        assert tag not in message


def test_occupant_only_needs_its_own_bands(profile: MaterialProfile) -> None:
    table = resolve_profile_bands(profile, ["occupant"], 16000)
    expected = profile.surfaces["occupant"].model.absorption(CENTERS)
    np.testing.assert_allclose(table["occupant"]["absorption"], expected)
    with pytest.raises(ValueError) as caught:
        resolve_profile_bands(profile, ["occupant"], 48000)
    message = str(caught.value)
    assert "occupant" in message and "16000 Hz" in message and "125 Hz" not in message


@pytest.mark.parametrize("sigma,endpoint", [(12_500, 125), (8_000, 8000)])
@pytest.mark.parametrize("trim", ["seat_fabric", "seat_leather"])
def test_open_miki_endpoints(
    profile: MaterialProfile, sigma: int, endpoint: int, trim: str
) -> None:
    surfaces = dict(profile.surfaces)
    foam = MikiModel(sigma, 0.08)
    model = foam if trim == "seat_fabric" else LimpMembrane(0.5, foam)
    surfaces[trim] = replace(surfaces[trim], model=model)
    with pytest.raises(ValueError) as caught:
        resolve_profile_bands(replace(profile, surfaces=surfaces), [trim], 16000)
    assert trim in str(caught.value) and f"{endpoint} Hz" in str(caught.value)


@pytest.mark.parametrize("tags,rate", [([], 16000), (["unknown"], 16000), (["carpet"], 44100)])
def test_invalid_inputs(profile: MaterialProfile, tags: list[str], rate: int) -> None:
    with pytest.raises(ValueError):
        resolve_profile_bands(profile, tags, rate)


@pytest.mark.parametrize("key", ["floor_foam", "scattering"])
def test_source_band_limited_to_exposed_tags(profile: MaterialProfile, key: str) -> None:
    sources = dict(profile.sources)
    sources[key] = replace(sources[key], frequency_range_hz=(50, 6400))
    limited = replace(profile, sources=sources)
    assert resolve_profile_bands(limited, ["glass_side_rear"], 48000)
    with pytest.raises(ValueError) as caught:
        resolve_profile_bands(limited, ["carpet", "carpet", "glass_side_rear"], 48000)
    lines = str(caught.value).splitlines()[1:]
    assert len(lines) == 2
    for line, hz in zip(lines, (8000, 16000), strict=True):
        assert key in line and "carpet" in line and f"{hz} Hz" in line
