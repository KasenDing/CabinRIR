"""Synthetic interface checks using independent forward and backward waves."""

from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    AirLayer,
    JCALModel,
    JCAModel,
    LimpMembrane,
    LimpSheet,
    MassLawPanel,
    MikiModel,
    PassiveImpedance,
    PermeableFacing,
    PorousStack,
    ResistiveMaterial,
    ResistiveSheet,
)
from cabinrir.materials.models import PorousLayer

MIKI = MikiModel(16_000, 0.018)
JCA = JCAModel(0.96, 9000, 1.1, 100e-6, 200e-6, 0.025)
JCAL = JCALModel(0.88, 32_000, 1.3, 85e-6, 165e-6, 0.012, 1.9e-9)
AIR = Air(c0=352, rho0=1.13, viscosity=1.91e-5, prandtl=0.69, gamma=1.37)


def _wave(layer: PorousLayer, f: float) -> tuple[complex, complex]:
    """Characteristic impedance and phase thickness per the equivalent-fluid equations."""
    omega = 2 * np.pi * f
    sigma = layer.flow_resistivity
    if isinstance(layer, MikiModel):
        x = 1000 * f / sigma
        z = AIR.z0 * (1 + (5.50 - 8.43j) * x**-0.632)
        k = omega / AIR.c0 * (1 + (7.81 - 11.41j) * x**-0.618)
        return z, k * layer.thickness
    phi = layer.porosity
    s = 1j * omega
    rho_inf = AIR.rho0 * layer.tortuosity / phi
    viscous = 4 * s * AIR.viscosity / AIR.rho0 * (rho_inf / (sigma * layer.viscous_length)) ** 2
    rho = rho_inf + sigma / s * np.sqrt(1 + viscous)
    # JCA is the special case of JCAL with thermal permeability phi * Lambda'² / 8.
    b = (
        layer.thermal_permeability / phi
        if isinstance(layer, JCALModel)
        else layer.thermal_length**2 / 8
    )
    d = AIR.viscosity / (AIR.rho0 * AIR.prandtl)
    thermal = 1 + d / (s * b) * np.sqrt(1 + s / d * (2 * b / layer.thermal_length) ** 2)
    bulk = AIR.rho0 * AIR.c0**2 / (phi * (AIR.gamma - (AIR.gamma - 1) / thermal))
    return np.sqrt(rho * bulk), omega * np.sqrt(rho / bulk) * layer.thickness


def _interface_solution(
    layers: tuple[PorousLayer | AirLayer, ...],
    gap: float,
    f: float,
    mu: float = 1,
    *,
    sheets: dict[int, float] | None = None,
    screens: dict[int, float] | None = None,
    termination: complex | None = None,
) -> tuple[complex, complex]:
    waves = []
    k0 = 2 * np.pi * f / AIR.c0
    for layer in layers:
        if isinstance(layer, AirLayer):
            waves.append((AIR.z0 / mu, k0 * layer.thickness * mu))
            continue
        z, phase = _wave(layer, f)
        # Snell's law gives a complex refracted angle. Match only normal velocity.
        sine = k0 * layer.thickness / phase * np.sqrt(1 - mu**2)
        cosine = np.sqrt(1 - sine**2)
        waves.append((z / cosine, phase * cosine))
    if gap:
        waves.append((AIR.z0 / mu, k0 * gap * mu))
    # Each pair of columns holds the forward and backward pressure amplitudes.
    n = 2 * len(waves)
    matrix = np.zeros((n, n), complex)
    for i, (z, phase) in enumerate(waves):
        j = 2 * i
        front = np.array([[1, 1], [1 / z, -1 / z]], complex)
        rear = front * np.exp([-1j * phase, 1j * phase])
        if j == 0:
            matrix[0, :2] = front[1]  # Unit velocity at the cabin surface.
        else:
            # Match normal velocity and apply the pressure jump before fluid i.
            jump = 2j * np.pi * f * (sheets or {}).get(i, 0) + (screens or {}).get(i, 0)
            front[0] = front[0] + jump * front[1]
            matrix[j - 1 : j + 1, j : j + 2] = -front
        if j + 2 == n:
            # A rigid wall sets v = 0. A finite load sets p - Z v = 0.
            matrix[-1, -2:] = rear[1] if termination is None else rear[0] - termination * rear[1]
        else:
            matrix[j + 1 : j + 3, j : j + 2] = rear  # Match pressure and velocity.
    solution = np.linalg.solve(matrix, np.eye(n)[0])
    return solution[:2].sum(), rear[1] @ solution[-2:]


def _matched(*args: Any, **kwargs: Any) -> complex:
    return _interface_solution(*args, **kwargs)[0]


@pytest.mark.parametrize("mu", [1.0, 0.57, 0.015])
@pytest.mark.parametrize("gap", [0.0, 0.027])
def test_lined_panel_matches_outgoing_wave(mu: float, gap: float) -> None:
    panel = MassLawPanel(6.24)
    stack = PorousStack(
        (MIKI, LimpSheet(0.08), JCA, AirLayer(0.009), JCAL, ResistiveSheet(80)),
        air_gap=gap,
        termination=panel,
    )
    f = [3400, 230, 1000, 3400]
    load = AIR.z0 / mu
    expected = []
    for hz in f:
        back = load + 2j * np.pi * hz * panel.surface_mass
        z, v = _interface_solution(
            (MIKI, JCA, AirLayer(0.009), JCAL),
            gap,
            hz,
            mu,
            sheets={1: 0.08},
            screens={4: 80} if gap else None,
            termination=back if gap else back + 80,
        )
        # Unit front velocity. Split the front pressure into incident and reflected waves.
        expected.append(((z - load) / (z + load), 2 * load * v / (z + load)))
    r = stack.plane_wave_reflection(f, incidence_cosine=mu, air=AIR)
    t = stack.plane_wave_transmission(f, incidence_cosine=mu, air=AIR)
    np.testing.assert_allclose(np.column_stack((r, t)), expected, atol=1e-13, rtol=1e-11)
    assert np.all(abs(r) ** 2 + abs(t) ** 2 < 1)
    if mu == 1:
        fitted = PassiveImpedance(branches=((6.24, AIR.z0, 0),), frequency_range_hz=(200, 4000))
        np.testing.assert_allclose(
            stack.surface_impedance(f, air=AIR),
            replace(stack, termination=fitted).surface_impedance(f, air=AIR),
        )


def test_lined_panel_transmission_limits() -> None:
    f = [500, 4000]
    panel = MassLawPanel(6.24)
    bare = PorousStack((replace(MIKI, thickness=1e-16),), termination=panel)
    x = np.pi * np.array(f) * panel.surface_mass / AIR.z0
    np.testing.assert_allclose(
        bare.diffuse_transmission(f, air=AIR), np.log1p(x**2) / x**2, rtol=1e-10
    )
    thick = PorousStack((replace(MIKI, thickness=1000),), termination=panel)
    np.testing.assert_array_equal(thick.plane_wave_transmission(f, incidence_cosine=0.4), 0)
    for load in (None, PassiveImpedance(branches=((1, 400, 0),), frequency_range_hz=(200, 4000))):
        with pytest.raises(ValueError, match="mass-law"):
            replace(bare, termination=load).diffuse_transmission(f)
    with pytest.raises(ValueError, match="incidence_cosine"):
        bare.plane_wave_transmission(f, incidence_cosine=0)
    with pytest.raises(ValueError, match="Miki"):
        bare.diffuse_transmission([16000])
    with pytest.raises(ValueError, match="air"):
        bare.plane_wave_transmission(f, incidence_cosine=1, air=None)


def test_diffuse_transmission_integrates_outgoing_power() -> None:
    stack = PorousStack((JCA,), termination=MassLawPanel(6.24))
    f = 4000
    nodes, weights = np.polynomial.legendre.leggauss(96)
    expected = 0.0
    for mu, w in zip((1 + nodes) / 2, weights):
        load = AIR.z0 / mu
        z, v = _interface_solution((JCA,), 0, f, mu, termination=load + 2j * np.pi * f * 6.24)
        expected += w * mu * abs(2 * load * v / (z + load)) ** 2
    assert stack.diffuse_transmission([f], air=AIR)[0] == pytest.approx(expected, rel=1e-9, abs=0)


@pytest.mark.parametrize("gap", [0.0, 0.017])
def test_interface_continuity_and_order(gap: float) -> None:
    f = [3400, 230, 1000, 3400]
    layers = (MIKI, JCA, JCAL)
    results = []
    for order in (layers, layers[::-1]):
        stack = PorousStack(layers=order, air_gap=gap)
        z = stack.surface_impedance(f, air=AIR)
        np.testing.assert_allclose(z, [_matched(order, gap, hz) for hz in f], rtol=1e-12)
        normal = stack.plane_wave_reflection(f, incidence_cosine=1, air=AIR)
        np.testing.assert_allclose(normal, (z - AIR.z0) / (z + AIR.z0), atol=1e-13, rtol=0)
        for mu in (0.25, 0.8):
            face = np.array([_matched(order, gap, hz, mu) for hz in f])
            load = AIR.z0 / mu
            actual = stack.plane_wave_reflection(f, incidence_cosine=mu, air=AIR)
            assert actual.shape == (len(f),) and actual.dtype == np.complex128
            np.testing.assert_allclose(actual, (face - load) / (face + load), atol=1e-12, rtol=0)
        results.append(z)
    assert not np.allclose(*results)


@pytest.mark.parametrize("gap", [0.0, AIR.c0 / (4 * 2000)])
@pytest.mark.parametrize("film", [False, True])
def test_finite_load_at_rear_plane(gap: float, film: bool) -> None:
    f = np.array([250, 1000, 2000, 4000])
    load = PassiveImpedance(branches=((0.03, 310, 2e6),), frequency_range_hz=(250, 4000))
    layers = (MIKI, JCA, LimpSheet(0.08)) if film else (MIKI, JCA)
    stack = PorousStack(layers, air_gap=gap, termination=load)
    s = 2j * np.pi * f
    rear = 310 + 0.03 * s + 2e6 / s
    if film and not gap:
        rear += 0.08 * s  # Sheet and terminal load share the same velocity.
    sheets = {2: 0.08} if film and gap else None
    expected = [
        _matched((MIKI, JCA), gap, hz, sheets=sheets, termination=z) for hz, z in zip(f, rear)
    ]
    actual = stack.surface_impedance(f, air=AIR)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    assert np.all(actual.real > 0)
    with pytest.raises(ValueError, match="impedance"):
        stack.surface_impedance([249, 1000], air=AIR)
    for mu in (1, 0.6):
        with pytest.raises(ValueError, match="termination"):
            stack.plane_wave_reflection(f, incidence_cosine=mu, air=AIR)


@pytest.mark.parametrize("mu", [1.0, 0.6, 0.04])
def test_internal_sheets_match_pressure_jumps(mu: float) -> None:
    f = np.array([500, 2570, 420, 500, 6400])
    a, b = LimpSheet(0.09), LimpSheet(0.13)
    for gap, sheets, stack in (
        (0.0, {1: a.surface_mass}, PorousStack((MIKI, a, JCA))),
        (0.05, {2: b.surface_mass}, PorousStack((MIKI, JCA, b), 0.05)),
        (0.05, {1: a.surface_mass, 2: b.surface_mass}, PorousStack((MIKI, a, JCA, b), 0.05)),
    ):
        face = np.array([_matched((MIKI, JCA), gap, hz, mu, sheets=sheets) for hz in f])
        if mu == 1:
            np.testing.assert_allclose(stack.surface_impedance(f, air=AIR), face, rtol=1e-12)
        r = stack.plane_wave_reflection(f, air=AIR, incidence_cosine=mu)
        np.testing.assert_allclose(
            r, (mu * face - AIR.z0) / (mu * face + AIR.z0), atol=1e-12, rtol=0
        )
        assert np.all(abs(r) <= 1)


@pytest.mark.parametrize("mu", [1.0, 0.6, 0.04])
def test_resistive_sheet_uses_velocity_at_its_own_interface(mu: float) -> None:
    f = [3150, 250, 1000]
    screen = ResistiveSheet(1327)
    layers = (MIKI, JCA, JCAL)
    results = []
    for i in (1, 2):
        stack = PorousStack((*layers[:i], screen, *layers[i:]))
        face = np.array([_matched(layers, 0, hz, mu, screens={i: 1327}) for hz in f])
        if mu == 1:
            np.testing.assert_allclose(stack.surface_impedance(f, air=AIR), face, rtol=1e-12)
        r = stack.plane_wave_reflection(f, air=AIR, incidence_cosine=mu)
        np.testing.assert_allclose(
            r, (face - AIR.z0 / mu) / (face + AIR.z0 / mu), atol=1e-12, rtol=0
        )
        assert np.all(abs(r) <= 1)
        results.append(r)
    assert not np.allclose(*results)


def test_screen_in_contact_with_a_finite_load_adds_resistance() -> None:
    f = [250, 1000, 4000]
    load = PassiveImpedance(branches=((0.03, 310, 2e6),), frequency_range_hz=(250, 4000))
    screened = PorousStack((MIKI, ResistiveSheet(420)), termination=load)
    equivalent = PorousStack((MIKI,), termination=replace(load, branches=((0.03, 730, 2e6),)))
    np.testing.assert_allclose(
        screened.surface_impedance(f), equivalent.surface_impedance(f), rtol=1e-12
    )


def test_internal_sheet_position_and_mass_limits() -> None:
    f = np.geomspace(200, 7000, 257)
    bare = PorousStack((MIKI, JCA))
    film = PorousStack((MIKI, LimpSheet(0.08), JCA))
    outer = LimpMembrane(0.08, bare)
    assert not np.allclose(outer.surface_impedance(f), film.surface_impedance(f))
    np.testing.assert_allclose(
        film.plane_wave_reflection(f, incidence_cosine=1e-12), -1, atol=1e-10, rtol=0
    )
    for mass, limit in [(1e-18, bare), (1e16, MIKI)]:
        stack = PorousStack((MIKI, LimpSheet(mass), JCA))
        np.testing.assert_allclose(
            stack.surface_impedance(f), limit.surface_impedance(f), rtol=1e-12
        )
    with pytest.raises(ValueError, match="Miki"):
        film.surface_impedance([160])


@pytest.mark.parametrize("mass", [0, -0.1, True, np.nan, np.inf])
def test_invalid_sheet_mass(mass: float) -> None:
    with pytest.raises(ValueError, match="surface_mass"):
        LimpSheet(mass)


@pytest.mark.parametrize("resistance", [0, -1, True, np.nan, np.inf])
def test_invalid_sheet_resistance(resistance: float) -> None:
    with pytest.raises(ValueError, match="specific_resistance"):
        ResistiveSheet(resistance)


@pytest.mark.parametrize("film", [LimpSheet(0.1), ResistiveSheet(400)])
def test_sheet_needs_a_porous_front_and_a_moving_back(film: LimpSheet | ResistiveSheet) -> None:
    for layers in (
        (film,),
        (film, MIKI),
        (MIKI, film),
        (MIKI, film, LimpSheet(0.2), JCA),
        (MIKI, film, ResistiveSheet(300), JCA),
    ):
        with pytest.raises(ValueError):
            PorousStack(layers)
    with pytest.raises(ValueError, match="backing"):
        LimpMembrane(0.1, film)


def test_facing_in_series_with_the_complete_stack() -> None:
    stack = PorousStack((JCAL, MIKI, JCA), air_gap=0.012)
    f = np.array([250, 1000, 4000])
    bare = np.array([_matched(stack.layers, stack.air_gap, hz) for hz in f])
    mass = 2j * np.pi * f * 0.2
    for model, sheet in (
        (LimpMembrane(0.2, stack), mass),
        (PermeableFacing(0.2, 400, stack), 400 * mass / (400 + mass)),
    ):
        expected = bare + sheet
        z = model.surface_impedance(f, air=AIR)
        np.testing.assert_allclose(z, expected, rtol=1e-12)
        assert np.all(z.real > 0)
        with pytest.raises(ValueError, match="Miki"):
            model.absorption([160, 1000])


@pytest.mark.parametrize("facing", [LimpMembrane(0.2, MIKI), PermeableFacing(0.2, 400, JCA)])
def test_facing_cannot_be_a_layer_or_backing(facing: object) -> None:
    with pytest.raises(ValueError, match="layers"):
        PorousStack((facing, JCA))
    with pytest.raises(ValueError, match="backing"):
        LimpMembrane(0.3, facing)
    with pytest.raises(ValueError, match="backing"):
        PermeableFacing(0.3, 350, facing)


@pytest.mark.parametrize("layer", [MIKI, JCA, JCAL])
def test_split_homogeneous_layer(layer: PorousLayer) -> None:
    half = replace(layer, thickness=layer.thickness / 2)
    f = np.geomspace(161, 15_999, 257)
    stack = PorousStack(layers=(half, half))
    np.testing.assert_allclose(stack.surface_impedance(f), layer.surface_impedance(f), rtol=1e-12)


def test_passivity() -> None:
    f = np.geomspace(161, 15_999, 4097)
    stack = PorousStack(layers=(JCAL, MIKI, JCA), air_gap=0.032)
    z, alpha = stack.surface_impedance(f), stack.absorption(f)
    assert np.all(np.isfinite(z) & (z.real >= 0))
    assert np.all((0 <= alpha) & (alpha <= 1))
    np.testing.assert_allclose(alpha, 1 - abs((z - Air().z0) / (z + Air().z0)) ** 2, atol=1e-14)
    for mu in (1e-12, 0.2, 0.7, 1):
        r = stack.plane_wave_reflection(f, incidence_cosine=mu)
        assert np.all(abs(r) <= 1 + 1e-14)
        if mu == 1e-12:
            np.testing.assert_allclose(r, -1, atol=1e-10, rtol=0)


@pytest.mark.parametrize("mu", [1.0, 0.5, 1e-6])
def test_internal_air_between_sheets(mu: float) -> None:
    gap = AirLayer(0.03)
    layers = (MIKI, gap, JCA)
    stack = PorousStack((MIKI, LimpSheet(0.08), gap, LimpSheet(0.12), JCA), air_gap=0.01)
    f = [500, 1000, 4000]
    face = np.array([_matched(layers, 0.01, hz, mu, sheets={1: 0.08, 2: 0.12}) for hz in f])
    actual = stack.plane_wave_reflection(f, incidence_cosine=mu, air=AIR)
    np.testing.assert_allclose(
        actual, (mu * face - AIR.z0) / (mu * face + AIR.z0), atol=1e-12, rtol=0
    )
    assert np.all(abs(actual) <= 1)


def test_internal_air_quarter_and_half_wave() -> None:
    f = 2000
    gap = AirLayer(AIR.c0 / (4 * f))
    stack = PorousStack((MIKI, gap, JCA))
    bare = PorousStack((MIKI, JCA))
    rear = PorousStack((MIKI, JCA), air_gap=gap.thickness)
    # A half wave repeats the load. A quarter wave transforms it at the gap's own plane.
    quarter, half = stack.surface_impedance([f, 2 * f], air=AIR)
    assert quarter == pytest.approx(_matched((MIKI, gap, JCA), 0, f), rel=1e-12)
    assert quarter != pytest.approx(rear.surface_impedance([f], air=AIR)[0])
    assert half == pytest.approx(bare.surface_impedance([2 * f], air=AIR)[0], rel=1e-12)


def test_internal_air_thickness_and_position() -> None:
    for bad in (0, -0.02, True, np.inf, np.nan):
        with pytest.raises(ValueError, match="thickness"):
            AirLayer(bad)
    gap = AirLayer(0.02)
    for layers in ((gap,), (gap, MIKI), (MIKI, gap), (MIKI, gap, gap, JCA)):
        with pytest.raises(ValueError):
            PorousStack(layers)


def test_quarter_and_half_wave_gap() -> None:
    f = 2000
    z, phase = _wave(MIKI, f)
    stack = PorousStack(layers=(MIKI,), air_gap=AIR.c0 / (4 * f))
    # Zero pressure at the rear of the porous layer at f, zero velocity at 2f.
    expected = [1j * z * np.tan(phase), MIKI.surface_impedance([2 * f], air=AIR)[0]]
    np.testing.assert_allclose(stack.surface_impedance([f, 2 * f], air=AIR), expected, rtol=1e-12)


def test_oblique_gap_pressure_and_velocity_nodes() -> None:
    mu, f = 0.5, 2000
    stack = PorousStack((MIKI,), air_gap=AIR.c0 / (4 * f * mu))
    actual = stack.plane_wave_reflection([f, 2 * f], incidence_cosine=mu, air=AIR)
    # A quarter-wave gap gives a pressure node, a half-wave gap repeats the rigid wall.
    face = np.array(
        [_matched(stack.layers, stack.air_gap, f, mu), _matched(stack.layers, 0, 2 * f, mu)]
    )
    load = AIR.z0 / mu
    np.testing.assert_allclose(actual, (face - load) / (face + load), atol=1e-12, rtol=0)


def test_vanishing_layer_recovers_oblique_rigid_wall_round_trip() -> None:
    f = np.array([500, 2000, 4000])
    stack = PorousStack((replace(MIKI, thickness=1e-15),), air_gap=0.03)
    mu = 0.4
    expected = np.exp(-4j * np.pi * f * stack.air_gap * mu / AIR.c0)
    actual = stack.plane_wave_reflection(f, incidence_cosine=mu, air=AIR)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_high_attenuation_hides_rear_layers() -> None:
    thick = replace(MIKI, thickness=100.0)
    stack = PorousStack(layers=(thick, JCA), air_gap=0.02)
    z, phase = _wave(thick, 4000)
    assert phase.imag < -710
    np.testing.assert_allclose(stack.surface_impedance([4000], air=AIR), [z], rtol=1e-12)
    actual = stack.plane_wave_reflection([4000], incidence_cosine=0.5, air=AIR)
    bare = PorousStack((thick,)).plane_wave_reflection([4000], incidence_cosine=0.5, air=AIR)
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, bare, atol=1e-12, rtol=0)


def test_intersection_of_miki_bands() -> None:
    stack = PorousStack(layers=(MikiModel(8000, 0.012), JCA, MIKI))
    stack.surface_impedance([161, 7999])
    for endpoint in (160, 8000):
        with pytest.raises(ValueError, match="Miki"):
            stack.absorption([1000, endpoint])
        with pytest.raises(ValueError, match="Miki"):
            stack.plane_wave_reflection([1000, endpoint], incidence_cosine=0.5)


@pytest.mark.parametrize("mu", [True, 0, -0.1, np.nextafter(1, 2), np.inf, np.nan, [0.5]])
def test_invalid_incidence_cosine(mu: object) -> None:
    with pytest.raises(ValueError, match="incidence_cosine"):
        PorousStack((MIKI,)).plane_wave_reflection([500], incidence_cosine=mu)


def test_plane_wave_requires_valid_frequencies_and_air() -> None:
    stack = PorousStack((JCA,))
    for bad in ([], 500, [[500]], [0], [np.nan], [1j], [500, True], np.ma.masked_all(2)):
        with pytest.raises(ValueError):
            stack.plane_wave_reflection(bad, incidence_cosine=0.5)
    with pytest.raises(ValueError):
        stack.plane_wave_reflection([500], incidence_cosine=0.5, air=None)


@pytest.mark.parametrize(
    "layers", [(), [MIKI], (MIKI, None), (ResistiveMaterial(300),), (PorousStack((JCA,)),)]
)
def test_invalid_layers(layers: object) -> None:
    with pytest.raises(ValueError):
        PorousStack(layers=layers)


@pytest.mark.parametrize(
    "gap", [-0.01, np.inf, np.nan, True, False, "0.01", pytest.param(10**400, id="overflow")]
)
def test_invalid_air_gap(gap: object) -> None:
    with pytest.raises(ValueError):
        PorousStack(layers=(MIKI,), air_gap=gap)
