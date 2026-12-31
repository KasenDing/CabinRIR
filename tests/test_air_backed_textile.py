"""Local sheet pressure jump in front of a rigidly terminated air column."""

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import Air, MaterialSpec, PermeableFacing, ResistiveFacing, RigidAirGap

AIR = Air(rho0=1.15, c0=340)
GAP = RigidAirGap(depth=0.100)


@pytest.mark.parametrize("depth", [0, -0.1, True, np.nan, np.inf])
def test_depth_must_be_physical(depth: float) -> None:
    with pytest.raises(ValueError, match="depth"):
        RigidAirGap(depth)


@pytest.mark.parametrize("moving", [False, True])
def test_local_response_from_the_returning_wave(moving: bool) -> None:
    mass, resistance = 0.050, 202.1
    f = np.array([1900, 500, 1699.99, 1700.01, 800, 500])
    if moving:
        sheet = PermeableFacing(mass, resistance, GAP)
        jump = 1 / (1 / resistance + 1 / (2j * np.pi * f * mass))
    else:
        sheet = ResistiveFacing(resistance, GAP)
        jump = resistance
    # Unit incident pressure inside the gap and a rigid reflection at the rear.
    returned = np.exp(-4j * np.pi * f * GAP.depth / AIR.c0)
    v = (1 - returned) / AIR.z0
    p = 1 + returned + jump * v
    np.testing.assert_allclose(sheet.surface_impedance(f, air=AIR), p / v, rtol=1e-9)
    spec = MaterialSpec(model=sheet, model_source="sheet", scattering=0.36, scattering_source="s")
    for mu in (1, 0.3):
        expected = (mu * p - AIR.z0 * v) / (mu * p + AIR.z0 * v)
        gain = spec.specular_gain(f, air=AIR, incidence_cosine=mu)
        np.testing.assert_allclose(gain, 0.8 * expected, atol=1e-13)
        if mu == 1:
            alpha = sheet.absorption(f, air=AIR)
            np.testing.assert_allclose(alpha, 1 - abs(expected) ** 2, atol=1e-14)
            assert np.all((alpha > 0) & (alpha <= 1))


def test_velocity_and_pressure_nodes() -> None:
    gap = RigidAirGap(0.070)
    f = AIR.c0 / (4 * gap.depth)
    sheet = ResistiveFacing(AIR.z0, gap)
    assert sheet.absorption([f], air=AIR)[0] == 1
    poles = [2 * f, 4 * f]
    for model in (sheet, PermeableFacing(0.05, 202.1, gap)):
        with pytest.raises(ValueError, match="pole"):
            model.surface_impedance([f, *poles], air=AIR)
        np.testing.assert_array_equal(model.absorption(poles, air=AIR), 0)
        np.testing.assert_array_equal(model.diffuse_absorption(poles, air=AIR), 0)
        spec = MaterialSpec(model=model, model_source="m", scattering=0.36, scattering_source="s")
        gain = spec.specular_gain(poles, incidence_cosine=0.35, air=AIR)
        np.testing.assert_allclose(gain, 0.8, atol=1e-15)


def test_wave_fit_checks_the_entire_interval_for_poles() -> None:
    pytest.importorskip("scipy")
    from cabinrir.solvers.pffdtd_boundary import fit_boundary

    sheet = ResistiveFacing(AIR.z0, GAP)
    for band in ((200, 1700), (1700, 2000), (200, 1800), (3300, 3700)):
        with pytest.raises(ValueError, match="pole"):
            fit_boundary(
                sheet,
                air=AIR,
                time_step_s=0.999 / 16000,
                frequency_range_hz=band,
                max_reflection_error=0.025,
            )
    fit = fit_boundary(
        sheet,
        air=AIR,
        time_step_s=0.999 / 16000,
        frequency_range_hz=(300, 1200),
        max_reflection_error=0.025,
    )
    f = np.linspace(300, 1200, 1001)
    z = sheet.surface_impedance(f, air=AIR)
    assert np.max(abs(fit.reflection(f) - (z - AIR.z0) / (z + AIR.z0))) <= 0.025
