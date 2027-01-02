"""Check normalized boundary fits against the discrete branch states, without PFFDTD."""

import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import h5py
import numpy as np

from cabinrir.materials import (
    Air,
    DoublePanel,
    JCALModel,
    JCAModel,
    KelvinVoigtPlate,
    LimpMembrane,
    MassLawPanel,
    MikiModel,
    PassiveImpedance,
    PorousStack,
    ResistiveFacing,
    ResistiveMaterial,
    ThinPlate,
)
from cabinrir.solvers.pffdtd_boundary import BoundaryFit, _panel_centers, fit_boundary

AIR = Air(c0=343.2)
DT = 0.999 / 16000
MIKI = MikiModel(16000, 0.08)
JCA = JCAModel(0.98, 15000, 1.2, 150e-6, 300e-6, 0.03)
JCAL = JCALModel(0.96, 13000, 1.15, 110e-6, 220e-6, 0.04, 2.3e-9)
SETTINGS = dict(air=AIR, time_step_s=DT, frequency_range_hz=(200, 2000), max_reflection_error=0.025)


def _state_reflection(coefficients: np.ndarray, dt: float, f: np.ndarray) -> np.ndarray:
    # For a unit harmonic drive, solve the two state updates (velocity and accumulated
    # displacement) directly in z. The output is the sum of consecutive velocities.
    z = np.exp(2j * np.pi * f * dt)
    admittance = np.zeros_like(z)
    for d, e, k in coefficients:
        b = 1 / (2 * d / dt + e + k * dt / 2)
        q = b * (2 * d / dt - e - k * dt / 2)
        p = b * k * dt
        state = np.array([[q, -2 * p], [(1 + q) / 2, 1 - p]])
        if d > 0 and k > 0:
            assert np.max(np.abs(np.linalg.eigvals(state))) < 1
        rhs = np.broadcast_to([[b], [b / 2]], (f.size, 2, 1))
        v = np.linalg.solve(z[:, None, None] * np.eye(2) - state, rhs)[:, 0, 0]
        admittance += (1 + z) * v
    return (1 - admittance) / (1 + admittance)


def test_exact_resistor_and_supported_range() -> None:
    fit = fit_boundary(ResistiveMaterial(2 * AIR.z0), **SETTINGS)
    assert fit.coefficients == ((0.0, 2.0, 0.0),)
    assert fit.max_error < 1e-14
    np.testing.assert_allclose(fit.reflection([200, 1000, 2000]), 1 / 3, rtol=1e-14)
    with pytest.raises(FrozenInstanceError):
        fit.time_step_s = 0.001
    for row in ((-1e-15, 2, 0), (0, 2, -1e-15), (0, 0, 0), (0, np.inf, 0)):
        with pytest.raises(ValueError):
            replace(fit, coefficients=(row,))
    for frequencies in ([199, 1000], [2001], [np.nan], []):
        with pytest.raises(ValueError):
            fit.reflection(frequencies)


def test_radiating_panel_uses_one_local_branch_when_accurate() -> None:
    panel = MassLawPanel(10.1)
    direct = fit_boundary(panel, **SETTINGS)
    assert direct.coefficients == ((10.1 / AIR.z0, 1.0, 0.0),)
    # The local solver sees normal incidence only. Bending needs tangential motion.
    assert fit_boundary(ThinPlate(10.1, 400), **SETTINGS).coefficients == direct.coefficients
    assert (
        fit_boundary(KelvinVoigtPlate(10.1, 400, 0.001), **SETTINGS).coefficients
        == direct.coefficients
    )
    # The same time step misses the oblique local error budget near grazing.
    with pytest.raises(ValueError, match="exceeds"):
        replace(direct, all_angles=True)
    refined = fit_boundary(panel, all_angles=True, **SETTINGS)
    assert refined.max_error <= SETTINGS["max_reflection_error"]


@pytest.mark.parametrize(
    ("model", "low", "dt"),
    [
        (MIKI, 200, DT),
        (JCA, 20, DT / np.sqrt(3)),
        (JCAL, 20, DT),
        (LimpMembrane(0.765, MIKI), 200, DT),
        (MassLawPanel(6.6), 200, DT),
    ],
)
def test_layer_response_and_saved_states(
    tmp_path: Path,
    model: MikiModel | JCAModel | JCALModel | LimpMembrane | MassLawPanel,
    low: int,
    dt: float,
) -> None:
    band = (low, 2000)
    fit = fit_boundary(
        model, air=AIR, time_step_s=dt, frequency_range_hz=band, max_reflection_error=0.025
    )
    assert fit.time_step_s == dt and fit.frequency_range_hz == band
    assert 1 <= len(fit.coefficients) <= 8
    path = tmp_path / "material.h5"
    fit.save(path)
    with pytest.raises(FileExistsError):
        fit.save(path)
    with h5py.File(path, "r") as stream:
        coefficients = stream["DEF"][()]
        assert stream.attrs["time_step_s"] == dt
        np.testing.assert_array_equal(stream.attrs["frequency_range_hz"], band)
        assert stream.attrs["max_error"] == fit.max_error
        assert stream.attrs["max_reflection_error"] == 0.025
        assert json.loads(stream.attrs["air_json"])["c0"] == AIR.c0
        if isinstance(model, LimpMembrane):
            assert json.loads(stream.attrs["model_json"])["backing"]["type"] == "miki"
    np.testing.assert_array_equal(coefficients, fit.coefficients)
    assert coefficients.shape == (len(fit.coefficients), 3)
    assert np.all(np.isfinite(coefficients) & (coefficients >= 0))
    assert np.all(coefficients[:, 1] > 0)

    f = np.linspace(*band, 2017)
    z = model.surface_impedance(f, air=AIR)
    target = (z - AIR.z0) / (z + AIR.z0)
    measured = _state_reflection(coefficients, dt, f)
    np.testing.assert_allclose(fit.reflection(f), measured, rtol=0, atol=1e-10)
    error = np.max(np.abs(measured - target))
    assert 0 < fit.max_error <= 0.025 and error <= 0.025
    assert error == pytest.approx(fit.max_error, rel=0.01, abs=1e-10)
    # Passivity must also hold outside the fitted interval, up to Nyquist.
    wide = np.linspace(1, 0.5 / dt - 1, 2053)
    assert np.max(np.abs(_state_reflection(coefficients, dt, wide))) <= 1 + 1e-12


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("time_step_s", True),
        ("time_step_s", 0),
        ("time_step_s", np.nan),
        ("frequency_range_hz", (2000, 200)),
        ("frequency_range_hz", (200, 0.5 / DT)),
        ("max_reflection_error", -0.01),
        ("max_reflection_error", np.inf),
        ("max_branches", 0),
        ("max_branches", 13),
        ("max_branches", True),
    ],
)
def test_reject_invalid_design(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        fit_boundary(MIKI, **{**SETTINGS, field: value})


@pytest.mark.parametrize("sigma", [20000, 2000])
def test_miki_excludes_both_endpoints(sigma: int) -> None:
    with pytest.raises(ValueError, match="Miki"):
        fit_boundary(MikiModel(sigma, 0.08), **SETTINGS)


def test_one_branch_cannot_meet_tight_budget() -> None:
    with pytest.raises(ValueError, match="complex reflection error"):
        fit_boundary(MIKI, **dict(SETTINGS, max_branches=1, max_reflection_error=1e-10))


def test_reject_scalar_absorption_as_a_wave_boundary() -> None:
    with pytest.raises(ValueError, match="physical boundary"):
        fit_boundary(np.array([0.2, 0.3]), **SETTINGS)


def test_reject_unregistered_model_before_fitting_or_export() -> None:
    class CustomBoundary(ResistiveMaterial):
        pass

    class CustomBacking(MikiModel):
        pass

    fit = fit_boundary(ResistiveMaterial(420), **SETTINGS)
    for model in (CustomBoundary(420), LimpMembrane(0.5, CustomBacking(16000, 0.08))):
        with pytest.raises(ValueError, match="unsupported boundary model"):
            fit_boundary(model, **SETTINGS)
        with pytest.raises(ValueError, match="unsupported boundary model"):
            replace(fit, model=model)


def test_changing_clock_invalidates_material_fit() -> None:
    fit = fit_boundary(MIKI, **SETTINGS)
    with pytest.raises(ValueError, match="complex reflection error"):
        replace(fit, time_step_s=DT * 3)


def test_refine_narrow_peak_between_log_samples() -> None:
    # This thin Miki layer has a local error maximum near 3958 Hz.
    settings = dict(SETTINGS, frequency_range_hz=(263, 4000))
    fit = fit_boundary(MikiModel(26261, 0.006895963535108669), **settings)
    f = np.linspace(3900, 4000, 20001)
    z = fit.model.surface_impedance(f, air=AIR)
    peak = np.max(np.abs(fit.reflection(f) - (z - AIR.z0) / (z + AIR.z0)))
    assert peak <= fit.max_error + 1e-7
    with pytest.raises(ValueError, match="complex reflection error"):
        replace(fit, max_reflection_error=peak * 0.999)


def _sheet_reflections(panel: DoublePanel, f: np.ndarray, air: Air) -> np.ndarray:
    """Sum the round trips between independent mass sheets at normal incidence."""
    front, rear = (
        MassLawPanel(mass).plane_wave_reflection(f, incidence_cosine=1, air=air)
        for mass in (panel.front_surface_mass, panel.rear_surface_mass)
    )
    echo = rear * np.exp(-4j * np.pi * f * panel.air_gap / air.c0)
    return front + (1 - front) ** 2 * echo / (1 - front * echo)


def test_double_panel_rechecks_narrow_cavity_peak_between_log_samples() -> None:
    # A mass-like fit previously reported 0.0152 over this band. Its actual
    # error at this phase crossing was 0.4, with a half width of just 0.0033 Hz.
    panel = DoublePanel(20, 10, 0.033)
    settings = dict(air=Air(), time_step_s=1 / 48000, frequency_range_hz=(500, 8000))
    with pytest.raises(ValueError, match="complex reflection error"):
        fit_boundary(panel, **settings, max_reflection_error=0.02)
    fit = BoundaryFit(
        model=panel,
        coefficients=((20 / Air().z0, 0.0001, 0),),
        max_reflection_error=0.5,
        **settings,
    )
    f = np.linspace(5200.09, 5200.12, 30001)
    error = abs(fit.reflection(f) - _sheet_reflections(panel, f, Air())).max()
    assert error > 0.39
    assert fit.max_error == pytest.approx(error, rel=1e-5)
    with pytest.raises(ValueError, match="complex reflection error"):
        replace(fit, max_reflection_error=0.02)
    # The same rows meet a 0.5 normal budget but miss it near grazing.
    assert fit.angular_error([5200.10601011513])[0][0] > 1.9
    with pytest.raises(ValueError, match="complex reflection error"):
        replace(fit, all_angles=True)


def test_double_panel_resolves_a_matching_center_with_the_wrong_width() -> None:
    # The discrete branch agrees at the center but is about ten times too narrow.
    panel = DoublePanel(20, 10, 0.033)
    air = Air()
    dt = 1 / 48000
    center = 5200.10601011513
    omega = 2 * np.tan(np.pi * center * dt) / dt
    resistance = panel.surface_impedance([center])[0].real / air.z0
    fit = BoundaryFit(
        model=panel,
        air=air,
        time_step_s=dt,
        frequency_range_hz=(500, 8000),
        coefficients=((1000, resistance, 1000 * omega**2),),
        max_reflection_error=0.5,
    )
    f = center + np.linspace(-0.005, 0.005, 10001)
    errors = abs(fit.reflection(f) - _sheet_reflections(panel, f, air))
    assert errors[5000] < 0.001
    assert errors.max() > 0.32
    assert fit.max_error == pytest.approx(errors.max(), rel=1e-3)
    with pytest.raises(ValueError, match="complex reflection error"):
        replace(fit, max_reflection_error=0.02)


def test_double_panel_finds_each_in_band_round_trip() -> None:
    panel = DoublePanel(20, 10, 0.2)
    air = Air(rho0=1.12, c0=355)
    f = _panel_centers(panel, air, 1000, 4000)
    # Half-wave orders 2 through 4 lie in the band. Each round trip must
    # return in phase, accounting for the pressure reflections at both sheets.
    np.testing.assert_array_equal(np.floor(2 * panel.air_gap * f / air.c0), [2, 3, 4])
    trip = np.exp(-4j * np.pi * f * panel.air_gap / air.c0)
    for mass in (panel.front_surface_mass, panel.rear_surface_mass):
        trip *= MassLawPanel(mass).plane_wave_reflection(f, incidence_cosine=1, air=air)
    np.testing.assert_allclose(np.angle(trip), 0, atol=1e-13)
    assert not _panel_centers(panel, air, 1000, 1500).size
    with pytest.raises(ValueError, match="too many double-panel resonances"):
        fit_boundary(replace(panel, air_gap=1e6), **SETTINGS)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_door_wave_fit_against_independent_states(rate: int) -> None:
    panel = DoublePanel(2.835, 5.523, 0.0135)
    fit = fit_boundary(
        panel,
        air=AIR,
        time_step_s=1 / rate,
        frequency_range_hz=(125, 2000),
        max_reflection_error=0.02,
    )
    f = np.r_[np.geomspace(125, 2000, 8193), np.linspace(340, 410, 7001)]
    actual = _state_reflection(np.asarray(fit.coefficients), fit.time_step_s, f)
    error = abs(actual - _sheet_reflections(panel, f, AIR)).max()
    assert error < 0.02
    assert error == pytest.approx(fit.max_error, abs=1e-6)
    with pytest.raises(ValueError, match="complex reflection error"):
        replace(fit, max_reflection_error=error / 2)


@pytest.mark.parametrize("all_angles", [False, True])
@pytest.mark.parametrize("covered", [False, True])
def test_check_continuous_target_resonance_between_samples(all_angles: bool, covered: bool) -> None:
    # At 1700 Hz two parallel Z0 resistors give R = -1/3. Adding Z0/4 gives R = -1/7.
    # A one-branch wave fit sees almost a matched resistor on the training grid.
    mass = 30_000
    backing = PassiveImpedance(
        branches=((0, AIR.z0, 0), (mass, AIR.z0, mass * (2 * np.pi * 1700) ** 2)),
        frequency_range_hz=(200, 2000),
    )
    model = ResistiveFacing(AIR.z0 / 4, backing) if covered else backing
    settings = dict(SETTINGS, max_branches=1, all_angles=all_angles)
    with pytest.raises(ValueError, match="complex reflection error"):
        fit_boundary(model, **settings)

    # A narrower design band excludes the peak. Extending it must recheck the
    # same coefficients against the physical center, independent of the clock.
    fit = fit_boundary(model, **dict(settings, frequency_range_hz=(200, 1500)))
    wide = replace(fit, frequency_range_hz=(200, 2000), max_reflection_error=0.5)
    error = abs(wide.reflection([1700])[0] + (1 / 7 if covered else 1 / 3))
    assert error > (0.25 if covered else 0.3)
    assert wide.max_error == pytest.approx(error)


def test_stack_load_resonance_rechecked_under_a_facing() -> None:
    mass = 30_000
    load = PassiveImpedance(
        branches=((0, AIR.z0, 0), (mass, AIR.z0, mass * (2 * np.pi * 1700) ** 2)),
        frequency_range_hz=(200, 2000),
    )
    stack = PorousStack((MikiModel(16000, 0.001),), termination=load)
    model = ResistiveFacing(AIR.z0 / 4, stack)
    fit = fit_boundary(model, **dict(SETTINGS, frequency_range_hz=(200, 1500)))
    with pytest.raises(ValueError, match="complex reflection error"):
        replace(fit, frequency_range_hz=(200, 2000))
    wide = replace(fit, frequency_range_hz=(200, 2000), max_reflection_error=0.5)
    z = model.surface_impedance([1700], air=AIR)[0]
    error = abs(wide.reflection([1700])[0] - (z - AIR.z0) / (z + AIR.z0))
    assert error > fit.max_reflection_error
    assert wide.max_error >= error - 1e-12


@pytest.mark.parametrize("all_angles", [False, True])
def test_recover_a_narrow_resonance_on_the_wave_clock(all_angles: bool) -> None:
    # The 121 fitting frequencies miss this peak. Check its center and both
    # flanks by solving the discrete states rather than evaluating the DEF sum.
    center, mass = 1700.0, 50.0
    model = PassiveImpedance(
        branches=((mass, AIR.z0, mass * (2 * np.pi * center) ** 2),),
        frequency_range_hz=(200, 2000),
    )
    dt = 0.999 / (np.sqrt(3) * 20000)
    settings = dict(SETTINGS, time_step_s=dt, max_branches=1, max_reflection_error=0.01)
    fit = fit_boundary(model, **settings, all_angles=all_angles)
    assert fit.all_angles is all_angles
    assert fit.max_error <= 0.01
    rows = np.asarray(fit.coefficients)
    assert rows.shape == (1, 3)
    f = np.linspace(center - 5, center + 5, 1001)
    r = _state_reflection(rows, dt, f)
    assert abs(r[500]) < 1e-10
    z = (1 + r) / (1 - r)
    slope = (z[501].imag - z[499].imag) / (2 * np.pi * (f[501] - f[499]))
    assert slope == pytest.approx(2 * mass / AIR.z0, rel=1e-7)
    target = model.surface_impedance(f, air=AIR)
    assert np.max(abs(r - (target - AIR.z0) / (target + AIR.z0))) < 0.01
    wide = np.linspace(1, 0.5 / dt - 1, 2053)
    assert np.max(abs(_state_reflection(rows, dt, wide))) <= 1 + 1e-12

    # On a coarser clock the center still matches, but grazing incidence fails.
    with pytest.raises(ValueError, match="complex reflection error"):
        fit_boundary(model, **dict(settings, time_step_s=DT), all_angles=True)


@pytest.mark.parametrize(("center", "band"), [(1350, (200, 1350)), (1700, (1700, 2000))])
def test_direct_conversion_includes_band_edges(center: int, band: tuple[int, int]) -> None:
    # Recovering the center from stiffness/mass can round just outside the band.
    model = PassiveImpedance(
        branches=((50, AIR.z0, 50 * (2 * np.pi * center) ** 2),),
        frequency_range_hz=band,
    )
    fit = fit_boundary(
        model, **dict(SETTINGS, frequency_range_hz=band, max_branches=1, max_reflection_error=0.01)
    )
    assert abs(fit.reflection([center])[0]) < 1e-10


def test_direct_conversion_keeps_other_branches_and_checks_the_whole_surface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Force a budget miss so this also exercises rows with no in-band center.
    from cabinrir.solvers import pffdtd_boundary

    poor = np.array([[0.0, 100.0, 0.0]])
    monkeypatch.setattr(pffdtd_boundary, "fit_branches", lambda *args, **kwargs: poor)
    rows = ((0, 400, 0), (0, 2800, 1e6), (2, 3100, 0), (1, 2500, (2 * np.pi * 12000) ** 2))
    model = PassiveImpedance(branches=rows, frequency_range_hz=(200, 2000))
    fit = fit_boundary(model, **SETTINGS)
    np.testing.assert_allclose(fit.coefficients, np.asarray(rows) / AIR.z0)
    with pytest.raises(ValueError, match="complex reflection error"):
        fit_boundary(model, **dict(SETTINGS, max_reflection_error=1e-10))
    with pytest.raises(ValueError, match="complex reflection error"):
        fit_boundary(model, **SETTINGS, max_branches=3)
    with pytest.raises(ValueError, match="complex reflection error"):
        fit_boundary(ResistiveFacing(1, model), **SETTINGS)

    # The direct conversion cannot displace an already accepted search result.
    accepted = fit_boundary(model, **dict(SETTINGS, max_reflection_error=2.0))
    np.testing.assert_array_equal(accepted.coefficients, poor)


def test_incidence_peak_is_inside_the_interval_even_near_grazing() -> None:
    # Two real admittances a,b give a peak at min(sqrt(a*b), 1).
    from cabinrir.solvers.pffdtd_boundary import BoundaryFit

    for a, b in [(0.25, 1.0), (0.1, 40.0), (1e-30, 4e-30)]:
        fit = BoundaryFit(
            model=ResistiveMaterial(AIR.z0 / a),
            air=AIR,
            time_step_s=DT,
            frequency_range_hz=(200, 2000),
            max_reflection_error=2.0,
            coefficients=((0.0, 1 / b, 0.0),),
            all_angles=True,
        )
        error, u = fit.angular_error([2000, 200])
        peak = min(np.sqrt(a * b), 1.0)
        np.testing.assert_allclose(u, peak, rtol=1e-11, atol=0)
        expected = abs((peak - a) / (peak + a) - (peak - b) / (peak + b))
        np.testing.assert_allclose(error, expected, rtol=1e-12)
        assert fit.max_error == pytest.approx(expected)
        with pytest.raises(ValueError, match="complex reflection error"):
            replace(fit, max_reflection_error=expected / 2)


def test_oblique_complex_reflection_against_independent_states() -> None:
    fit = fit_boundary(JCA, **SETTINGS)
    f = np.geomspace(200, 2000, 31)
    normal = _state_reflection(np.array(fit.coefficients), DT, f)
    z = (1 + normal) / (1 - normal)
    target = JCA.surface_impedance(f, air=AIR) / AIR.z0
    error, peak = fit.angular_error(f)

    def pressure(cosine: np.ndarray | float, impedance: np.ndarray) -> np.ndarray:
        return (cosine * impedance - 1) / (cosine * impedance + 1)

    for u in (1.0, 0.5, 0.05):
        np.testing.assert_allclose(
            fit.reflection(f, incidence_cosine=u), pressure(u, z), atol=1e-12
        )
    np.testing.assert_allclose(error, abs(pressure(peak, z) - pressure(peak, target)), atol=1e-12)
    angles = np.linspace(0.0, 1.0, 20001)[:, None]
    sampled = abs(pressure(angles, z) - pressure(angles, target)).max(axis=0)
    assert np.all(error >= sampled - 1e-12)
    np.testing.assert_allclose(error, sampled, rtol=1e-6, atol=1e-12)
    for invalid in [0, 1.01, -1, False, np.nan, np.inf, [0.5]]:
        with pytest.raises(ValueError, match="incidence_cosine"):
            fit.reflection(f, incidence_cosine=invalid)
    with pytest.raises(ValueError, match="fitted band"):
        fit.angular_error([199, 1000])


def test_all_angles_retains_passing_fit_and_retries_leather(tmp_path: Path) -> None:
    from cabinrir.materials import load_material_profile

    profile = load_material_profile(
        Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
    )
    leather = profile.surfaces["seat_leather"].model
    settings = {**SETTINGS, "max_reflection_error": 0.02}
    first = fit_boundary(leather, **settings)
    assert not first.all_angles
    u = np.cos(np.radians(85))
    z = leather.surface_impedance([1800], air=AIR) * u / AIR.z0
    assert abs(first.reflection([1800], incidence_cosine=u) - (z - 1) / (z + 1))[0] > 0.02
    with pytest.raises(ValueError, match="complex reflection error"):
        replace(first, all_angles=True)

    checked = fit_boundary(leather, all_angles=True, **settings)
    assert checked.coefficients != first.coefficients
    assert checked.all_angles and checked.max_error <= 0.02
    f = np.linspace(200, 2000, 3001)
    assert checked.angular_error(f)[0].max() <= checked.max_error + 1e-7
    np.testing.assert_allclose(
        checked.reflection(f),
        _state_reflection(np.array(checked.coefficients), DT, f),
        atol=1e-12,
    )
    for label, fit in (("normal", first), ("all", checked)):
        path = tmp_path / f"{label}.h5"
        fit.save(path)
        with h5py.File(path) as file:
            assert bool(file.attrs.get("all_angles", False)) is fit.all_angles
            assert file.attrs["max_error"] == fit.max_error
            np.testing.assert_array_equal(file["DEF"][:], fit.coefficients)

    passing = fit_boundary(MIKI, **settings)
    assert fit_boundary(MIKI, **settings, all_angles=True).coefficients == passing.coefficients
    with pytest.raises(ValueError, match="complex reflection error"):
        fit_boundary(leather, **settings, all_angles=True, max_branches=1)
    with pytest.raises(ValueError, match="all_angles"):
        fit_boundary(MIKI, **settings, all_angles=1)
