"""Moving and stationary fabric on rigid-backed porous layers."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    JCALModel,
    JCAModel,
    LimpMembrane,
    MaterialBounds,
    MaterialSpec,
    MikiModel,
    PermeableFacing,
    PorousStack,
    ResistiveFacing,
    ResistiveMaterial,
    load_material_profile,
    sample_material_profile,
)
from cabinrir.materials.models import PorousBacking, PorousLayer
from cabinrir.solvers.energy_bands import octave_centers, resolve_profile_bands

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
AIR = Air(rho0=1.18, c0=350)
MIKI = MikiModel(12_000, 0.03)
JCA = JCAModel(0.96, 13_000, 1.15, 110e-6, 220e-6, 0.04)
JCAL = JCALModel(**asdict(JCA), thermal_permeability=2.3e-9)
MASS, R = 0.2, 400


@pytest.mark.parametrize("backing", [MIKI, JCA, JCAL, PorousStack((JCA, MIKI), air_gap=0.01)])
def test_sheet_resistance_reactance_and_limits(backing: PorousBacking) -> None:
    f = np.array([150, R / (2 * np.pi * MASS), 4000])
    bare = backing.surface_impedance(f, air=AIR)
    delta = PermeableFacing(MASS, R, backing).surface_impedance(f, air=AIR) - bare
    x = 2 * np.pi * f * MASS
    np.testing.assert_allclose(delta.real, R * x**2 / (R**2 + x**2), rtol=1e-12)
    np.testing.assert_allclose(delta.imag, R**2 * x / (R**2 + x**2), rtol=1e-12)

    open_sheet = PermeableFacing(MASS, 1e-12, backing)
    sealed = PermeableFacing(MASS, 1e17, backing)
    limp = LimpMembrane(MASS, backing)
    np.testing.assert_allclose(open_sheet.surface_impedance(f, air=AIR), bare, rtol=1e-12)
    np.testing.assert_allclose(sealed.surface_impedance(f), limp.surface_impedance(f), rtol=1e-12)

    # At fixed resistance, increasing mass suppresses sheet motion but leaves airflow.
    fixed = ResistiveFacing(R, backing).surface_impedance(f, air=AIR)
    heavy = PermeableFacing(1e15, R, backing).surface_impedance(f, air=AIR)
    np.testing.assert_allclose(fixed, bare + R, rtol=1e-12)
    np.testing.assert_allclose(heavy, fixed, rtol=1e-12)


@pytest.mark.parametrize("gap", [0.0, 0.035])
@pytest.mark.parametrize("mu", [1.0, 0.5, 0.04])
def test_facing_over_continuous_foam(gap: float, mu: float) -> None:
    backing = PorousStack((MIKI,), air_gap=gap) if gap else MIKI
    f = np.array([250, 1000, 2500, 5000])
    k0 = 2 * np.pi * f / AIR.c0
    x = 1000 * f / MIKI.flow_resistivity
    k = k0 * (1 + (7.81 - 11.41j) * x**-0.618)
    cosine = np.sqrt(1 - (k0 / k) ** 2 * (1 - mu**2))
    foam = AIR.z0 * (1 + (5.50 - 8.43j) * x**-0.632) / cosine
    air = AIR.z0 / mu
    # Reflect at the foam/cavity interface, then propagate back to the sheet.
    phase = k0 * mu * gap
    p, u = np.cos(phase), 1j * np.sin(phase) / air
    rear = (p - foam * u) / (p + foam * u)
    front = rear * np.exp(-2j * k * cosine * MIKI.thickness)
    velocity = (1 - front) / foam
    mass = 2j * np.pi * f * MASS
    for model, jump in (
        (LimpMembrane(MASS, backing), mass),
        (ResistiveFacing(R, backing), R),
        (PermeableFacing(MASS, R, backing), R * mass / (R + mass)),
    ):
        spec = MaterialSpec(
            model=model, scattering=0.36, model_source="cover", scattering_source="test"
        )
        pressure = 1 + front + jump * velocity
        expected = (pressure - air * velocity) / (pressure + air * velocity)
        gain = spec.specular_gain(f, incidence_cosine=mu, air=AIR, extended_reaction=True)
        np.testing.assert_allclose(gain, 0.8 * expected, atol=1e-12, rtol=0)
        assert np.all(abs(gain) <= 0.8)
        if mu == 1:
            local = spec.specular_gain(f, incidence_cosine=mu, air=AIR)
            np.testing.assert_allclose(gain, local, atol=1e-12, rtol=0)


@pytest.mark.parametrize("bad", [0, -1, True, np.inf, np.nan])
def test_invalid_sheet(bad: float) -> None:
    with pytest.raises(ValueError, match="surface_mass"):
        PermeableFacing(bad, R, MIKI)
    with pytest.raises(ValueError, match="specific_resistance"):
        PermeableFacing(MASS, bad, MIKI)
    with pytest.raises(ValueError, match="specific_resistance"):
        ResistiveFacing(bad, MIKI)


def test_backing_constraints() -> None:
    with pytest.raises(ValueError, match="backing"):
        PermeableFacing(MASS, R, ResistiveMaterial(500))
    for invalid in (ResistiveMaterial(500), PermeableFacing(MASS, R, MIKI)):
        with pytest.raises(ValueError, match="backing"):
            ResistiveFacing(R, invalid)
    for model in (PermeableFacing(MASS, R, MIKI), ResistiveFacing(R, MIKI)):
        for endpoint in (120, 12_000):
            with pytest.raises(ValueError, match="Miki"):
                model.absorption([1000, endpoint])


def test_fixed_facing_cannot_replace_the_leather_membrane() -> None:
    profile = load_material_profile(EXAMPLE)
    seat = replace(profile.surfaces["seat_leather"], model=ResistiveFacing(R, MIKI))
    with pytest.raises(ValueError, match="seat_leather"):
        replace(profile, surfaces={**profile.surfaces, "seat_leather": seat})


@pytest.mark.parametrize(("kind", "backing"), [("miki", MIKI), ("jca", JCA), ("jcal", JCAL)])
@pytest.mark.parametrize("facing", ["permeable_facing", "resistive_facing"])
def test_profile_and_ray_bands(
    tmp_path: Path, kind: str, backing: PorousLayer, facing: str
) -> None:
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    data["sources"]["cloth"] = dict(kind="illustrative", reference="test", conditions="thin")
    seat = data["surfaces"]["seat_fabric"]
    seat.update(model_source="cloth", backing_source="trim")
    seat["model"] = {
        "type": facing,
        "specific_resistance": R,
        "backing": {"type": kind, **asdict(backing)},
    }
    if facing == "permeable_facing":
        seat["model"]["surface_mass"] = MASS
        expected = PermeableFacing(MASS, R, backing)
    else:
        expected = ResistiveFacing(R, backing)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    profile = load_material_profile(path)
    assert profile.to_dict() == data
    bounds = MaterialBounds(profiles=[profile], frequencies_hz=[250, 1000, 2000])
    draw = sample_material_profile(42, bounds=bounds)
    spec = draw.surfaces["seat_fabric"]
    assert spec.model == expected
    for field in ("model_source", "backing_source", "scattering_source"):
        assert draw.sources[getattr(spec, field)] == profile.sources[seat[field]]

    bands = resolve_profile_bands(draw, ["seat_fabric"], 16000, air=AIR)["seat_fabric"]
    z = spec.model.surface_impedance(octave_centers(16000), air=AIR)
    np.testing.assert_allclose(bands["absorption"], 1 - abs((z - AIR.z0) / (z + AIR.z0)) ** 2)
    assert bands["scattering"] == [seat["scattering"]] * len(z)


@pytest.mark.parametrize("model", [PermeableFacing(MASS, R, JCA), ResistiveFacing(R, JCA)])
def test_wave_fit(model: PermeableFacing | ResistiveFacing) -> None:
    pytest.importorskip("scipy")
    from cabinrir.solvers.pffdtd_boundary import fit_boundary

    fit = fit_boundary(
        model,
        air=AIR,
        time_step_s=0.999 / 16_000,
        frequency_range_hz=(200, 2000),
        max_reflection_error=0.025,
    )
    f = np.linspace(200, 2000, 513)
    z = model.surface_impedance(f, air=AIR)
    assert np.max(abs(fit.reflection(f) - (z - AIR.z0) / (z + AIR.z0))) <= 0.025
