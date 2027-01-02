"""Reflection and absorption limits for a fixed lining over an unknown passive load."""

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    AirLayer,
    JCALModel,
    JCAModel,
    LimpSheet,
    MikiModel,
    PorousStack,
    ResistiveFacing,
    ResistiveSheet,
)
from cabinrir.materials._backing import (
    absorption_limits,
    backing_errors,
    reflection_disk,
    shared_gap_bounds,
)

AIR = Air(c0=350, rho0=1.13, viscosity=1.92e-5, prandtl=0.69, gamma=1.37)
F = np.array([1900.0, 480.0, 1000.0])
FACE = MikiModel(16_000, 0.017)
PAD = JCALModel(0.92, 23_000, 1.1, 120e-6, 190e-6, 0.021, 1.8e-9)
SHEET = LimpSheet(0.178)


@pytest.mark.parametrize("extended", [False, True])
def test_oblique_disk_matches_reactive_terminations(extended: bool) -> None:
    layers = (FACE, AirLayer(0.02), SHEET, PAD, ResistiveSheet(350))
    for u in (0.03, 0.5, 1.0):
        center, radius = reflection_disk(layers, F, air=AIR, cosine=u, extended=extended)
        for gap in (0.006, 0.032, 0.073):
            stack = PorousStack(layers, air_gap=gap)
            if extended:
                r = stack.plane_wave_reflection(F, air=AIR, incidence_cosine=u)
            else:
                z = u * stack.surface_impedance(F, air=AIR) / AIR.z0
                r = (z - 1) / (z + 1)
            np.testing.assert_allclose(abs(r - center), radius, atol=2e-13, rtol=0)


@pytest.mark.parametrize("incidence", ["normal", "diffuse", "extended-diffuse"])
def test_absorption_limits_against_independent_rear_phase_sweep(incidence: str) -> None:
    # Sweep one half wavelength of reactive terminations at each angle.
    # A matched input can also lie inside the circle, at a dissipative load.
    f = 4000.0
    x, w = np.polynomial.legendre.leggauss(96)
    u = ((x + 1) / 2)[:, None]
    weights = w * u[:, 0]
    if incidence == "normal":
        u, weights = np.ones((1, 1)), np.ones(1)
    zc, k = FACE._waves(np.array([f]), AIR)
    q = k
    if incidence == "extended-diffuse":
        q = np.sqrt(k**2 - (2 * np.pi * f / AIR.c0) ** 2 * (1 - u**2))
    z = zc * k / (AIR.z0 * q)
    t = 1j * np.tan(q * FACE.thickness)
    phase = np.linspace(0, np.pi, 2049)
    p, v = np.cos(phase), 1j * np.sin(phase)
    front = u * (p + z * t * v) / (v + t * p / z)
    alpha = 4 * front.real / abs(1 + front) ** 2
    matched_load = (1 - u * z * t) / (u - t / z)
    peak = np.where(matched_load[:, 0].real >= 0, 1, alpha.max(axis=1))
    expected = [weights @ alpha.min(axis=1), weights @ peak]
    actual = absorption_limits((FACE,), [f], air=AIR, incidence=incidence)
    np.testing.assert_allclose(actual[0], expected, atol=3e-6, rtol=0)


def test_extended_limits_refine_near_a_reflection_disk_center_zero() -> None:
    # At 64 panels the lower limit still changes by 1.25e-8. Cross-check
    # the converged pair against a separate integral in incidence cosine.
    layers = (
        MikiModel(14989, 0.01427),
        AirLayer(0.012),
        ResistiveSheet(360),
        JCAModel(0.98, 15000, 1.2, 150e-6, 300e-6, 0.03),
    )
    limits = absorption_limits(layers, [3858.1698752691473], air=AIR, incidence="extended-diffuse")
    np.testing.assert_allclose(limits[0], [0.932078795, 0.960788493], atol=1e-8, rtol=0)


def test_reactive_loads_trace_the_boundary_in_each_layer_order() -> None:
    for layers in ((FACE, SHEET, PAD), (PAD, SHEET, FACE), (FACE, AirLayer(0.02), PAD)):
        center, radius = reflection_disk(layers, F, air=AIR)
        assert center.shape == radius.shape == F.shape
        assert np.all(radius > 0)
        # A rigid wall behind lossless air gives a purely reactive load, including infinity.
        for gap in (0.0, 0.011, 0.038, AIR.c0 / (4 * 1000)):
            z = PorousStack(layers, air_gap=gap).surface_impedance(F, air=AIR)
            r = (z - AIR.z0) / (z + AIR.z0)
            np.testing.assert_allclose(abs(r - center), radius, atol=1e-13, rtol=0)
            _, _, error = backing_errors(layers, F, r, air=AIR)
            np.testing.assert_array_equal(error, np.zeros_like(F))

        # A sheet shifts the load reactance. Lossless air rotates its reflection.
        # Both preserve the set of free passive loads, even with a very heavy sheet.
        sheet, gap = LimpSheet(1e6), AirLayer(0.03)
        for tail in ((sheet,), (gap,), (sheet, gap)):
            shifted = reflection_disk((*layers, *tail), F, air=AIR)
            np.testing.assert_allclose(shifted, (center, radius), atol=1e-13, rtol=0)


@pytest.mark.parametrize("ratio", [0.5, 1.0, 10.5])
def test_stationary_screen_over_any_passive_load(ratio: float) -> None:
    screen = (ResistiveSheet(AIR.z0 * ratio),)
    for u in (0.01, 0.5, 1.0):
        center, radius = reflection_disk(screen, F, air=AIR, cosine=u)
        np.testing.assert_allclose(center, u * ratio / (1 + u * ratio))
        np.testing.assert_allclose(radius, 1 / (1 + u * ratio))
    # A passive load can supply any missing resistance. Air alone cannot.
    zero = np.zeros_like(F, dtype=complex)
    _, passive, gap = backing_errors(screen, F, zero, air=AIR)
    mismatch = (ratio - 1) / (ratio + 1)
    np.testing.assert_allclose(passive, max(0, mismatch))
    np.testing.assert_allclose(gap, abs(mismatch))
    limits = absorption_limits(screen, F, air=AIR, incidence="normal")
    np.testing.assert_allclose(limits[:, 1], 1 - max(0, mismatch) ** 2)
    # At quarter wavelength the pressure behind the screen vanishes.
    depth = AIR.c0 / 4000
    lower, upper, _ = shared_gap_bounds(screen, [1000], (0, depth), air=AIR, reflection=zero[:1])
    assert lower - 1e-9 <= abs(mismatch) <= upper + 1e-9


@pytest.mark.parametrize("mode", ["diffuse", "extended-diffuse"])
def test_screen_diffuse_limit_splits_at_the_matching_angle(mode: str) -> None:
    # For u = cos(theta) up to 1/r the passive load can complete the match.
    # Above it, integrate 2u * 4ru/(1+ru)^2 directly.
    r = 4337 / AIR.z0
    upper = (1 + 8 * (r - 1 - 2 * np.log((1 + r) / 2) + 0.5 - 1 / (1 + r))) / r**2
    bounds = absorption_limits((ResistiveSheet(4337),), F, air=AIR, incidence=mode)
    np.testing.assert_allclose(bounds[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(bounds[:, 1], upper, atol=1e-8, rtol=0)


def test_exposed_screen_keeps_the_stack_in_cabin_order() -> None:
    screen = ResistiveSheet(630)
    layers = (FACE, AirLayer(0.01), PAD, ResistiveSheet(350))
    model = ResistiveFacing(630, PorousStack(layers, air_gap=0.02))
    z = model.surface_impedance(F, air=AIR) / AIR.z0
    center, radius = reflection_disk((screen, *layers), F, air=AIR)
    np.testing.assert_allclose(abs((z - 1) / (z + 1) - center), radius, atol=1e-13)


def test_last_fixed_screen_restricts_the_passive_load() -> None:
    layers = (FACE, ResistiveSheet(420))
    center, radius = reflection_disk(layers, F, air=AIR)
    _, bare_radius = reflection_disk((FACE,), F, air=AIR)
    assert np.all(radius < bare_radius)
    for depth in (0.01, 0.034, AIR.c0 / 4000):
        stack = PorousStack(layers, air_gap=depth)
        r = stack.plane_wave_reflection(F, air=AIR, incidence_cosine=1)
        np.testing.assert_allclose(abs(r - center), radius, atol=1e-13, rtol=0)
    # Removing the resistance at the same nonzero velocity leaves the disk.
    bare = PorousStack((FACE,), air_gap=0.01)
    target = bare.plane_wave_reflection(F, air=AIR, incidence_cosine=1)
    assert np.all(backing_errors(layers, F, target, air=AIR)[1] > 0)


def test_interior_target_needs_more_than_a_lossless_cavity() -> None:
    # Move halfway from a rigid-backed prediction toward the center.
    layers = (FACE, SHEET, PAD)
    rigid = PorousStack(layers, air_gap=0.0).surface_impedance(F, air=AIR)
    first = (rigid - AIR.z0) / (rigid + AIR.z0)
    center, radius = reflection_disk(layers, F, air=AIR)
    target = (first + center) / 2
    magnitude, pressure, gap = backing_errors(layers, F, target, air=AIR)
    np.testing.assert_array_equal(magnitude, np.zeros_like(F))
    np.testing.assert_array_equal(pressure, np.zeros_like(F))
    np.testing.assert_allclose(gap, abs(target - first), atol=1e-13, rtol=0)
    np.testing.assert_allclose(gap, radius / 2, atol=1e-13, rtol=0)


def test_phase_and_roundoff_at_the_outermost_point() -> None:
    layers = (FACE, SHEET, PAD)
    center, radius = reflection_disk(layers, F, air=AIR)
    direction = center / abs(center)
    outer = center + direction * radius
    # Reversing the outermost reflection preserves its magnitude. The nearest
    # compatible point lies across the diameter, two center lengths away.
    magnitude, pressure, gap = backing_errors(layers, F, -outer, air=AIR)
    np.testing.assert_array_equal(magnitude, np.zeros_like(F))
    np.testing.assert_allclose(pressure, 2 * abs(center), atol=1e-13, rtol=0)
    np.testing.assert_array_equal(gap, pressure)

    target = outer + direction * np.array([-0.001, 5e-13, 2e-12])
    magnitude, pressure, gap = backing_errors(layers, F, target, air=AIR)
    for error in (magnitude, pressure, gap):
        assert error[1] == 0
        assert error[2] == pytest.approx(2e-12, abs=1e-15)
    assert magnitude[0] == pressure[0] == 0
    assert gap[0] == pytest.approx(0.001)


def test_strong_attenuation_leaves_only_the_first_interface() -> None:
    # Unscaled transfer matrices overflow for this deliberately thick layer.
    layers = (MikiModel(16_000, 100.0), SHEET, PAD)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        center, radius = reflection_disk(layers, F.tolist(), air=AIR)
    z = 1 + (5.50 - 8.43j) * (1000 * F / 16_000) ** -0.632
    np.testing.assert_allclose(center, (z - 1) / (z + 1), atol=1e-13, rtol=0)
    np.testing.assert_allclose(radius, 0, atol=1e-13)


def test_reject_a_limp_front_and_require_one_finite_target_per_frequency() -> None:
    with pytest.raises(ValueError, match="porous"):
        reflection_disk((SHEET, FACE), F, air=AIR)
    with pytest.raises(ValueError, match="Miki"):
        reflection_disk((PAD, FACE), [1000, 160], air=AIR)
    for target in (np.zeros((3, 1), complex), np.array([0j, np.nan, 0j])):
        with pytest.raises(ValueError, match="reflection"):
            backing_errors((FACE,), F, target, air=AIR)


def test_incompatible_rigid_and_quarter_wave_loads() -> None:
    f = np.array([500.0, 1000.0])

    def reflection(gap: float) -> np.ndarray:
        stack = PorousStack((FACE,), air_gap=gap)
        return stack.plane_wave_reflection(f, incidence_cosine=1, air=AIR)

    # Flush at 500 Hz requires a multiple of a half wavelength. Every such
    # depth also repeats the rigid wall at 1 kHz, never a pressure node.
    target = np.array([reflection(0)[0], reflection(AIR.c0 / 4000)[1]])
    np.testing.assert_array_equal(backing_errors((FACE,), f, target, air=AIR)[2], 0)
    lower, upper, depth = shared_gap_bounds(
        (FACE,), f, (0.0, AIR.c0 / 1000), air=AIR, reflection=target
    )
    # The lower of the two crossings of the absolute errors is at 40.72522 mm.
    assert lower - 1e-9 <= 0.619843296 <= upper + 1e-9
    assert 0 <= upper - lower <= 1e-6
    assert depth == pytest.approx(0.04072522, abs=1e-7)
    assert upper == pytest.approx(max(abs(reflection(depth) - target)), abs=1e-10)


@pytest.mark.parametrize("tail", [SHEET, ResistiveSheet(420), AirLayer(0.015)])
def test_shared_gap_keeps_the_fixed_tail_across_periods(
    tail: LimpSheet | ResistiveSheet | AirLayer,
) -> None:
    f = np.array([500.0, 1000.0])
    # A fixed air layer adds to the variable space. A sheet stays in front of it.
    stack = (
        PorousStack((FACE,), air_gap=0.023 + tail.thickness)
        if isinstance(tail, AirLayer)
        else PorousStack((FACE, tail), air_gap=0.023)
    )
    target = stack.plane_wave_reflection(f, incidence_cosine=1, air=AIR)
    lower, upper, depth = shared_gap_bounds(
        (FACE, tail), f, (0.25, 0.55), air=AIR, reflection=target
    )
    assert 0 <= lower <= 1e-12 and lower <= upper <= 1e-6
    assert depth == pytest.approx(0.023 + AIR.c0 / 1000, abs=1e-7)


def test_ill_conditioned_sheet_stack_cannot_certify_a_gap_bound() -> None:
    # A half wavelength spans the gap circle. Repeated reactive layers leave
    # the circle unchanged but narrow the depth range near its minimum.
    layers = (FACE,) + (LimpSheet(1.0), AirLayer(0.005)) * 3
    target = np.array([0j])
    assert backing_errors(layers, [8000], target, air=AIR)[2][0] == pytest.approx(0.25457169)
    with pytest.raises(ValueError, match="ill-conditioned"):
        shared_gap_bounds(layers, [8000], (0, AIR.c0 / 16000), air=AIR, reflection=target)


def test_c4_cavity_needs_all_four_frequencies() -> None:
    # Lupescu et al. (2025), doi:10.3390/fib13010004, Fig. 7e, 30 mm cavity.
    # Allow ±0.02 for reading absorption. The common depth period is 343 mm.
    carpet = MikiModel(99_000, 0.00865)
    f = np.array([1500, 2000, 3000, 4000])
    alpha = np.array([0.92, 0.92, 0.87, 0.81])
    bounds = np.sqrt(1 - alpha[:, None] + [-0.02, 0.02])

    def errors(gap: float) -> np.ndarray:
        magnitude = np.sqrt(1 - PorousStack((carpet,), air_gap=gap).absorption(f))
        return abs(magnitude - np.clip(magnitude, *bounds.T))

    # Drop one row at a time. Each remaining triple has a feasible depth.
    for i, gap in enumerate((0.02468, 0.25815, 0.27927, 0.02983)):
        assert max(np.delete(errors(gap), i)) < 0.02
    lower, upper, depth = shared_gap_bounds((carpet,), f, (0.0, 0.343), air=Air(), magnitude=bounds)
    assert lower - 1e-9 <= 0.026630887 <= upper + 1e-9
    assert 0 <= upper - lower <= 1e-6
    assert depth == pytest.approx(0.02602919, abs=2e-7)
    assert upper == pytest.approx(max(errors(depth)), abs=1e-10)
