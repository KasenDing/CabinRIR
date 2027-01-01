"""Normal-incidence checks on synthetic inputs, independent of CAD and recordings."""

from dataclasses import asdict, replace

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    JCALModel,
    JCAModel,
    KelvinVoigtPlate,
    LimpMembrane,
    MassLawPanel,
    MikiModel,
    ResistiveMaterial,
    ThinPlate,
)
from cabinrir.materials.models import PorousLayer

MIKI = MikiModel(16_000, 0.08)
JCA = JCAModel(0.96, 16_000, 1.1, 100e-6, 200e-6, 0.08)
JCAL = JCALModel(**asdict(JCA), thermal_permeability=1.9e-9)


@pytest.mark.parametrize(
    ("model", "impedance", "alpha"),
    [
        (
            MIKI,
            [
                452.820270167577 - 816.862880944086j,
                610.473815324464 - 166.338288993538j,
                473.466735924206 - 114.262290269307j,
                443.250759449009 - 45.517837851052j,
            ],
            [0.527933406022557, 0.937982710493028, 0.979075029179097, 0.995934819933064],
        ),
        (
            JCA,
            [
                510.005418167884 - 836.761570719578j,
                560.551534406414 - 170.625113804989j,
                481.916945354869 - 115.495165963960j,
                482.682533339481 - 35.444556057226j,
            ],
            [0.542809767658365, 0.947901852609309, 0.977777808063275, 0.992388014887055],
        ),
        (
            JCAL,
            [
                468.271811549782 - 814.359250900149j,
                549.366164687480 - 171.246979126666j,
                485.075062346116 - 91.428185795170j,
                483.084157934039 - 31.936766421209j,
            ],
            [0.537260605850835, 0.949834750766882, 0.983361349898049, 0.992616741450886],
        ),
        (
            LimpMembrane(surface_mass=0.5, backing=MIKI),
            [
                452.820270167577 - 31.464717546638j,
                610.473815324464 + 2975.254364596256j,
                473.466735924206 + 12452.108324089866j,
                443.250759449009 + 47078.371965995846j,
            ],
            [0.996565467365715, 0.101866380492316, 0.00501867382094835, 0.000330250577294124],
        ),
    ],
)
def test_rigid_backing_reference(
    model: PorousLayer | LimpMembrane, impedance: list[complex], alpha: list[float]
) -> None:
    # Independent 70-decimal reflected-wave calculation, see material_impedance_spec.md §3.
    f = [250, 1000, 4000, 15_000]
    np.testing.assert_allclose(model.surface_impedance(f), impedance, rtol=1e-12)
    np.testing.assert_allclose(model.absorption(f), alpha, rtol=1e-12)


@pytest.mark.parametrize("sigma", [16_000, 10_002])
def test_strict_miki_band(sigma: float) -> None:
    model = MikiModel(sigma, 0.08)
    # At sigma=10002 the first interior frequency divided by sigma rounds to 0.01.
    model.surface_impedance([np.nextafter(sigma / 100, np.inf), np.nextafter(float(sigma), 0)])
    for invalid in (sigma / 200, sigma / 100, sigma, sigma * 2):
        with pytest.raises(ValueError, match="0.01"):
            model.surface_impedance([250, invalid])
        with pytest.raises(ValueError, match="0.01"):
            model.absorption([invalid])


def test_jcal_reduces_to_jca() -> None:
    air = Air(rho0=1.1, viscosity=1.91e-5, prandtl=0.69, gamma=1.37, c0=351)
    layer = replace(JCAL, thermal_permeability=JCA.porosity * JCA.thermal_length**2 / 8)
    f = np.geomspace(20, 20_000, 257)
    np.testing.assert_allclose(
        layer.surface_impedance(f, air=air), JCA.surface_impedance(f, air=air), rtol=1e-12
    )


@pytest.mark.parametrize("model", [MIKI, JCA, JCAL])
def test_passivity(model: PorousLayer) -> None:
    f = np.geomspace(np.nextafter(160.0, np.inf), np.nextafter(16_000.0, 0), 4097)
    if not isinstance(model, MikiModel):
        f = np.concatenate(([20, 125], f, [20_000]))
    z = model.surface_impedance(f)
    alpha = model.absorption(f)
    assert np.all(np.isfinite(z) & (z.real >= 0))
    assert np.all((alpha >= 0) & (alpha <= 1))
    reflection = (z - Air().z0) / (z + Air().z0)
    np.testing.assert_allclose(alpha, 1 - abs(reflection) ** 2, atol=1e-14)


@pytest.mark.parametrize("backing", [MIKI, JCA, JCAL])
def test_membrane_adds_only_mass_reactance(backing: PorousLayer) -> None:
    air = Air(rho0=1.18, c0=350)
    model = LimpMembrane(surface_mass=0.3, backing=backing)
    f = np.geomspace(161, 15_999, 4097)
    bare = backing.surface_impedance(f, air=air)
    z = model.surface_impedance(f, air=air)
    np.testing.assert_array_equal(z.real, bare.real)
    np.testing.assert_allclose(z.imag - bare.imag, 2 * np.pi * f * model.surface_mass)
    assert np.all(z.real >= 0)
    alpha = model.absorption(f, air=air)
    assert np.all((alpha >= 0) & (alpha <= 1))


def test_membrane_respects_backing_band() -> None:
    for endpoint in (160, 16_000):
        with pytest.raises(ValueError, match="Miki"):
            LimpMembrane(0.5, MIKI).absorption([250, endpoint])
    assert np.all(np.isfinite(LimpMembrane(0.5, JCA).surface_impedance([125, 20_000])))


@pytest.mark.parametrize("mass", [0, -1, np.nan, np.inf, True, 10**400])
def test_invalid_membrane_mass(mass: float) -> None:
    with pytest.raises(ValueError, match="surface_mass"):
        LimpMembrane(mass, MIKI)


@pytest.mark.parametrize("backing", [None, ResistiveMaterial(500), LimpMembrane(0.5, JCA)])
def test_invalid_membrane_backing(backing: object) -> None:
    with pytest.raises(ValueError, match="backing"):
        LimpMembrane(0.5, backing)


def test_miki_similarity() -> None:
    # Keeping f/sigma and f*h/c0 fixed preserves normalized impedance and absorption.
    f = np.array([4000, 250, 1000])
    air = Air(rho0=1.18, c0=350)
    scaled = MikiModel(8000, 0.16 * air.c0 / Air().c0)
    np.testing.assert_allclose(
        scaled.surface_impedance(f / 2, air=air) / air.z0, MIKI.surface_impedance(f) / Air().z0
    )
    np.testing.assert_allclose(scaled.absorption(f / 2, air=air), MIKI.absorption(f))


def test_numpy_scalar_parameters() -> None:
    # A float32 division would round the excluded lower endpoint down.
    model = MikiModel(np.float32(10_002), 0.08)
    with pytest.raises(ValueError, match="0.01"):
        model.surface_impedance([100.02])
    # Squaring the speed in int16 would overflow in the JCA bulk modulus.
    air = Air(c0=np.int16(343))
    np.testing.assert_allclose(
        JCA.surface_impedance([1000], air=air), JCA.surface_impedance([1000])
    )


@pytest.mark.parametrize("mu", [1, 0.7, 0.1, 1e-12])
def test_mass_panel_conserves_flux_and_matches_normal_velocity(mu: float) -> None:
    air = Air(rho0=1.13, c0=352)
    panel = MassLawPanel(6.6)
    f = np.array([4000, 20, 1000, 4000])
    r = panel.plane_wave_reflection(f, incidence_cosine=mu, air=air)
    # Unit incident pressure. The transmitted wave carries all missing energy.
    v = (1 - r) * mu / air.z0
    t = v * air.z0 / mu
    np.testing.assert_allclose(abs(r) ** 2 + abs(t) ** 2, 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(1 + r - t, 2j * np.pi * f * 6.6 * v, atol=1e-12, rtol=0)
    if mu == 1:
        np.testing.assert_allclose(panel.surface_impedance(f, air=air), (1 + r) / v)
        np.testing.assert_allclose(panel.absorption(f, air=air), abs(t) ** 2)


@pytest.mark.parametrize("bad", [True, 0, -1.0, np.nan, np.inf])
def test_mass_panel_inputs(bad: float) -> None:
    with pytest.raises(ValueError, match="surface_mass"):
        MassLawPanel(bad)
    with pytest.raises(ValueError, match="incidence_cosine"):
        MassLawPanel(1).plane_wave_reflection([500], incidence_cosine=bad)
    with pytest.raises(ValueError, match="flexural_rigidity"):
        ThinPlate(10, bad)
    with pytest.raises(ValueError, match="surface_mass"):
        ThinPlate(bad, 400)
    with pytest.raises(ValueError, match="bending_viscosity"):
        KelvinVoigtPlate(10, 400, bad)


@pytest.mark.parametrize("mu", [1, 0.8, 0.1, 1e-10])
def test_thin_plate_pressure_jump_and_power(mu: float) -> None:
    air = Air(c0=330, rho0=1.1)
    panel = ThinPlate(10, 400)
    f = np.array([4000, 100, 8000, 4000])
    r = panel.plane_wave_reflection(f, incidence_cosine=mu, air=air)
    t = 1 - r
    np.testing.assert_allclose(abs(r) ** 2 + abs(t) ** 2, 1, rtol=0, atol=1e-14)
    # D ∇⁴w + m' ∂²w/∂t² equals the pressure jump. w is the displacement.
    omega = 2 * np.pi * f
    parallel = omega / air.c0 * np.sqrt(1 - mu**2)
    displacement = t * mu / (air.z0 * 1j * omega)
    force = (400 * parallel**4 - 10 * omega**2) * displacement
    np.testing.assert_allclose(force, 1 + r - t, atol=1e-11, rtol=0)
    if mu == 1:
        np.testing.assert_allclose(panel.absorption(f, air=air), abs(t) ** 2)


def test_thin_plate_coincidence_tracks_sound_speed() -> None:
    panel = ThinPlate(10, 400)
    for speed in (330, 349):
        air = Air(c0=speed)
        critical = speed**2 / (2 * np.pi) * np.sqrt(10 / 400)
        assert panel.critical_frequency_hz(air=air) == pytest.approx(critical)
        # At twice the critical frequency the bending wave matches a 45° ray.
        f = np.array([1.99, 2, 2.01]) * critical
        r = panel.plane_wave_reflection(f, incidence_cosine=np.sqrt(0.5), air=air)
        assert abs(r[1]) < 1e-11 and r[0].imag > 0 > r[2].imag
    with pytest.raises(ValueError, match="air"):
        panel.critical_frequency_hz(air=1)
    for bad in (0, False, 1.1):
        with pytest.raises(ValueError, match="incidence_cosine"):
            panel.plane_wave_reflection([100], incidence_cosine=bad)


@pytest.mark.parametrize("mu", [1, 0.7, 0.1, 1e-9])
def test_kelvin_voigt_plate_power_balance(mu: float) -> None:
    air = Air(c0=339, rho0=1.12)
    plate = KelvinVoigtPlate(10, 400, 0.001)
    f = np.array([4000, 100, 8000, 4000])
    r = plate.plane_wave_reflection(f, incidence_cosine=mu, air=air)
    t = 1 - r
    omega = 2 * np.pi * f
    k = omega / air.c0 * np.sqrt(1 - mu**2)
    velocity = t * mu / air.z0
    stiffness = (400 + 1j * omega * 0.001) * k**4 - 10 * omega**2
    np.testing.assert_allclose(stiffness * velocity / (1j * omega), 1 + r - t, atol=1e-11, rtol=0)
    heat = 0.001 * k**4 * abs(velocity) ** 2 / (mu / air.z0)
    np.testing.assert_allclose(abs(r) ** 2 + abs(t) ** 2 + heat, 1, atol=1e-14, rtol=0)
    if mu == 1:
        np.testing.assert_array_equal(heat, 0)
        np.testing.assert_allclose(
            r, MassLawPanel(10).plane_wave_reflection(f, incidence_cosine=mu, air=air)
        )
    else:
        assert np.all(heat > 0)


def test_kelvin_voigt_plate_matched_at_coincidence() -> None:
    # Equal outgoing loads limit internal dissipation to 1/2 at a matched jump.
    air = Air()
    mu = np.sqrt(0.5)
    f = 2 * ThinPlate(10, 400).critical_frequency_hz()
    k = 2 * np.pi * f * mu / air.c0
    plate = KelvinVoigtPlate(10, 400, 2 * air.z0 / (mu * k**4))
    r = plate.plane_wave_reflection([f], incidence_cosine=mu)
    np.testing.assert_allclose(r, 0.5, atol=1e-12, rtol=0)
    np.testing.assert_allclose(1 - abs(r) ** 2 - abs(1 - r) ** 2, 0.5, atol=1e-14, rtol=0)


def test_resistance_and_air_properties() -> None:
    air = Air(rho0=1.2, c0=340)
    matched = ResistiveMaterial(air.z0)
    assert matched.absorption([1000], air=air)[0] == pytest.approx(1)
    near_match = ResistiveMaterial(np.nextafter(Air().z0, np.inf))
    assert near_match.absorption([1000])[0] <= 1.0
    hard = ResistiveMaterial(99 * air.z0)
    np.testing.assert_array_equal(
        hard.surface_impedance([125, 500], air=air), [hard.resistance] * 2
    )
    np.testing.assert_allclose(hard.absorption([125, 500], air=air), [0.0396, 0.0396])


def test_synthetic_trim_absorption_trends() -> None:
    # Illustrative layers in the spec's ranges, all within the Miki band.
    # The ordering is specific to these inputs and frequencies.
    f = [500, 1000, 2000]
    seat = MIKI.absorption(f)
    headliner = MikiModel(14_000, 0.020).absorption(f)
    carpet = MikiModel(9_000, 0.010).absorption(f)
    glass = ResistiveMaterial(99 * Air().z0).absorption(f)
    assert np.all(seat > headliner)
    assert np.all(headliner > carpet)
    assert np.all(carpet > glass)
    assert np.all(np.diff(headliner) > 0)
    assert np.all(np.diff(carpet) > 0)


@pytest.mark.parametrize("f", [[], [[250]], [0], [-1], [np.inf], [np.nan], [1j], [True], ["250"]])
def test_invalid_frequency_vector(f: list) -> None:
    with pytest.raises(ValueError, match="f_hz"):
        JCA.surface_impedance(f)


@pytest.mark.parametrize(
    ("model", "name", "value"),
    [
        (MIKI, "flow_resistivity", 0),
        (MIKI, "thickness", -0.1),
        (MIKI, "thickness", True),
        (MIKI, "flow_resistivity", 10**400),
        (JCA, "porosity", 0),
        (JCA, "porosity", 1.01),
        (JCA, "flow_resistivity", -1),
        (JCA, "tortuosity", 0.99),
        (JCA, "viscous_length", np.inf),
        (JCA, "thermal_length", 0),
        (JCA, "thickness", np.nan),
        (JCAL, "thermal_permeability", 0),
        (JCAL, "thermal_permeability", -1e-9),
        (JCAL, "thermal_permeability", np.inf),
        (JCAL, "thermal_permeability", True),
        (JCAL, "porosity", 1.1),
        (ResistiveMaterial(1), "resistance", -1),
        (Air(), "rho0", 0),
        (Air(), "c0", -343),
        (Air(), "viscosity", 0),
        (Air(), "gamma", 1),
        (Air(), "prandtl", np.nan),
    ],
)
def test_invalid_parameters(
    model: PorousLayer | ResistiveMaterial | Air, name: str, value: float
) -> None:
    with pytest.raises(ValueError, match=name):
        replace(model, **{name: value})
