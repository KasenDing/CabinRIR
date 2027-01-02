"""Check double-panel transfer against repeated reflections between individual sheets."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    DoublePanel,
    MassLawPanel,
    MaterialProfile,
    compose_material_profile,
    load_material_profile,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PANEL = DoublePanel(2.835, 5.523, 0.0135)


@pytest.mark.parametrize("field", ["front_surface_mass", "rear_surface_mass", "air_gap"])
@pytest.mark.parametrize("value", [0, -1, np.inf, True])
def test_positive_parameters(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        replace(PANEL, **{field: value})


@pytest.mark.parametrize("mu", [1.0, 0.43, 0.0001])
def test_internal_reflections_and_reciprocity(mu: float) -> None:
    air = Air(c0=351, rho0=1.16)
    f = np.array([1800, 125, 376, 6800, 125])
    phase = np.exp(-2j * np.pi * f * mu * PANEL.air_gap / air.c0)
    r1, r2 = (
        MassLawPanel(m).plane_wave_reflection(f, incidence_cosine=mu, air=air)
        for m in (PANEL.front_surface_mass, PANEL.rear_surface_mass)
    )
    series = 1 / (1 - r1 * r2 * phase**2)
    r = PANEL.plane_wave_reflection(f, incidence_cosine=mu, air=air)
    t = PANEL.plane_wave_transmission(f, incidence_cosine=mu, air=air)
    np.testing.assert_allclose(r, r1 + (1 - r1) ** 2 * r2 * phase**2 * series, atol=1e-13)
    np.testing.assert_allclose(t, (1 - r1) * (1 - r2) * phase * series, atol=1e-13)
    np.testing.assert_allclose(abs(r) ** 2 + abs(t) ** 2, 1, atol=1e-13, rtol=0)
    reverse = DoublePanel(PANEL.rear_surface_mass, PANEL.front_surface_mass, PANEL.air_gap)
    np.testing.assert_allclose(reverse.plane_wave_transmission(f, incidence_cosine=mu, air=air), t)
    if mu == 1:
        z = PANEL.surface_impedance(f, air=air)
        np.testing.assert_allclose((z - air.z0) / (z + air.z0), r)
        np.testing.assert_allclose(PANEL.absorption(f, air=air), abs(t) ** 2)
        assert not np.allclose(reverse.plane_wave_reflection(f, incidence_cosine=mu, air=air), r)


def test_half_wave_gap_and_transparent_sheets() -> None:
    mu = 0.7
    f = np.array([Air().c0 / (2 * mu * PANEL.air_gap)])
    combined = MassLawPanel(PANEL.front_surface_mass + PANEL.rear_surface_mass)
    r = combined.plane_wave_reflection(f, incidence_cosine=mu)
    np.testing.assert_allclose(PANEL.plane_wave_reflection(f, incidence_cosine=mu), r)
    np.testing.assert_allclose(PANEL.plane_wave_transmission(f, incidence_cosine=mu), -(1 - r))
    light = DoublePanel(1e-18, 1e-18, PANEL.air_gap)
    t = light.plane_wave_transmission(f / 2, incidence_cosine=mu)
    np.testing.assert_allclose(t, -1j)
    with pytest.raises(ValueError, match="incidence_cosine"):
        PANEL.plane_wave_transmission(f, incidence_cosine=0)


@pytest.mark.parametrize(("gap", "peak"), [(0.0135, 376), (0.0841, 149)])
def test_door_spacing_and_diffuse_power(gap: float, peak: int) -> None:
    model = replace(PANEL, air_gap=gap)
    frequencies = np.arange(125, 501)
    assert frequencies[np.argmax(model.absorption(frequencies))] == peak
    # Integrate the geometric series independently on a uniform midpoint grid.
    mu = (np.arange(100000) + 0.5) / 100000
    f = np.array([500, 1000, 2000])
    k = 2 * np.pi * f[:, None] * mu / Air().c0
    a, b = (1j * k * mass / (2 * Air().rho0) for mass in (2.835, 5.523))
    t = 1 / ((1 + a) * (1 + b) - a * b * np.exp(-2j * k * gap))
    expected = np.mean(2 * mu * abs(t) ** 2, axis=1)
    np.testing.assert_allclose(model.diffuse_transmission(f), expected, rtol=1e-8)


def test_door_donor_preserves_local_default_and_opt_in_reaction() -> None:
    base = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")
    f = [500, 1000, 2000]
    profile = compose_material_profile(
        base, CONFIGS / "examples/camry_door_trim.json", zones=["door_panel"], frequencies_hz=f
    )
    door = MaterialProfile.from_dict(profile.to_dict()).surfaces["door_panel"]
    assert door.model == PANEL
    assert door.scattering_source != door.model_source
    with pytest.raises(ValueError, match="outside"):
        profile.check_source_bands("door_panel", [2001])
    mu = 0.6
    z = PANEL.surface_impedance(f) * mu
    local = door.specular_gain(f, incidence_cosine=mu)
    extended = door.specular_gain(f, incidence_cosine=mu, extended_reaction=True)
    np.testing.assert_allclose(local, np.sqrt(0.9) * (z - Air().z0) / (z + Air().z0))
    np.testing.assert_allclose(
        extended, np.sqrt(0.9) * PANEL.plane_wave_reflection(f, incidence_cosine=mu)
    )
    assert not np.allclose(local, extended)
    np.testing.assert_allclose(
        door.diffuse_absorption(f, extended_reaction=True), PANEL.diffuse_transmission(f)
    )
