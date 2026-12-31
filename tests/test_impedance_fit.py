"""Fit on alternating samples and reserve phase-sensitive checks for the other rows."""

from unittest.mock import Mock

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.calibration.impedance import _is_resistor, _unresolved_resonance, fit_impedance
from cabinrir.materials import Air, LimpMembrane, MikiModel

AIR = Air(c0=346, rho0=1.17)
F = np.geomspace(200, 7000, 241)
KW = dict(air=AIR, max_reflection_error=1e-7, max_branches=2)


def _panel(f: np.ndarray) -> np.ndarray:
    omega = 2 * np.pi * f
    first = 270 + 1j * (0.1 * omega - 1e6 / omega)
    second = 125 + 1j * (0.04 * omega - 1.7e7 / omega)
    return first * second / (first + second)


def test_recover_two_resonances_on_a_different_grid() -> None:
    fit = fit_impedance(F, _panel(F), **KW)
    assert fit.fit_error < 1e-7 and fit.validation_error < 1e-7
    assert fit.model.frequency_range_hz == (200, 7000)
    dense = np.linspace(200, 7000, 4001)
    # Changing reference air must leave the dimensional boundary intact.
    np.testing.assert_allclose(fit.model.surface_impedance(dense), _panel(dense), rtol=1e-6)
    with pytest.raises(ValueError, match="reflection error"):
        fit_impedance(F, _panel(F), air=AIR, max_branches=1, max_reflection_error=0.01)


def test_validation_checks_phase_and_cannot_change_the_model() -> None:
    # Conjugation preserves absorption at each frequency.
    z = _panel(F)
    z[31] = np.conj(z[31])
    with pytest.raises(ValueError, match="validation reflection error"):
        fit_impedance(F, z, **KW)
    first = fit_impedance(F, _panel(F), **KW)
    z[31] = _panel(F)[31] + 1e-6j
    second = fit_impedance(F, z, **KW)
    assert first.model == second.model
    assert first.fit_error == second.fit_error
    assert second.validation_error > first.validation_error


@pytest.mark.parametrize("size", [3, 6, 7])
def test_constant_resistance_and_training_endpoints(size: int) -> None:
    f = F[:size]
    z = np.full(size, 375.0 + 0j)
    fit = fit_impedance(f, z, **KW)
    assert fit.model.branches == ((0, 375, 0),)
    assert fit.model.frequency_range_hz == (f[0], f[-1])
    assert fit.fit_error == fit.validation_error == 0
    z[-1] += 90j
    with pytest.raises(ValueError, match="reflection error"):
        fit_impedance(f, z, **KW)


def test_resistor_roundoff_does_not_hide_errors() -> None:
    f = F[:7]
    z = np.full(len(f), 375.0 + 0j)
    z[2] += 1e-13j
    z[3] += 1j  # Withheld. It must not trigger a more complex training model.
    fit = fit_impedance(f, z, air=AIR, max_reflection_error=0.01)
    assert fit.model.branches == ((0, 375, 0),)
    assert 0 < fit.fit_error < 1e-15
    assert fit.validation_error > 0.001
    z[3] = 375
    with pytest.raises(ValueError, match="fit reflection error"):
        fit_impedance(f, z, air=AIR, max_reflection_error=1e-18)


def test_resistor_check_needs_agreement_in_both_impedance_and_reflection() -> None:
    # Roundoff in a highly reflective load can exceed eight epsilons in Z.
    f = F[:7]
    resistance = 100 * AIR.z0
    z = np.full(len(f), resistance, dtype=complex)
    z[2] += 5e-13j * resistance
    fit = fit_impedance(f, z, **KW)
    assert fit.model.branches == ((0, resistance, 0),)
    assert 0 < fit.fit_error < 1.5e-14
    with pytest.raises(ValueError, match="fit reflection error"):
        fit_impedance(f, z, air=AIR, max_reflection_error=1e-16)

    # The same relative change in a matched load is resolved in reflection.
    assert not _is_resistor(z / 100, AIR.z0, AIR.z0)
    # Conversely, both reflections can round to +1 for distinct resistances.
    assert not _is_resistor(np.array([1e25, 2e25], dtype=complex), AIR.z0, 1e25)


def test_layer_held_out_residuals_match_independent_calculation() -> None:
    f = F[:-1]
    z = MikiModel(16_000, 0.08).surface_impedance(f, air=AIR)
    fit = fit_impedance(f, z, air=AIR, max_reflection_error=0.01)
    prediction = fit.model.surface_impedance(f)
    difference = np.abs(2 * AIR.z0 * (prediction - z) / ((z + AIR.z0) * (prediction + AIR.z0)))
    assert fit.validation_error == pytest.approx(max(difference[1:-1:2]), abs=1e-14)
    assert fit.fit_error == pytest.approx(max(max(difference[::2]), difference[-1]), abs=1e-14)


def test_grazing_error_on_a_withheld_resistor() -> None:
    # Normalized admittances 0.01 and 0.04 give their largest difference
    # at the geometric mean u = 0.02, where R is +1/3 versus -1/3.
    f = [200, 700, 2000]
    z = AIR.z0 * np.array([100, 25, 100], dtype=complex)
    normal = fit_impedance(f, z, air=AIR, max_reflection_error=0.1)
    assert not normal.all_angles and normal.validation_error < 0.06
    with pytest.raises(ValueError, match=r"validation reflection error .*700 Hz.*cos.*0\.02"):
        fit_impedance(f, z, air=AIR, max_reflection_error=0.1, all_angles=True)
    checked = fit_impedance(f, z, air=AIR, max_reflection_error=0.7, all_angles=True)
    assert checked.all_angles and checked.model == normal.model
    assert checked.fit_error == 0 and checked.validation_error == pytest.approx(2 / 3)


def test_angular_retry_uses_training_rows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from cabinrir.calibration import impedance

    # A heavily loaded backing magnifies the normal fit's error near grazing.
    air = Air()
    z = LimpMembrane(0.765, MikiModel(16000, 0.08)).surface_impedance(F, air=air)
    normal = fit_impedance(F, z, air=air, max_reflection_error=0.004)
    assert normal.validation_error < 0.001
    settings = dict(air=air, all_angles=True)
    loose = fit_impedance(F, z, **settings, max_reflection_error=0.01)
    assert loose.model == normal.model and loose.fit_error > 0.004

    solve = Mock(wraps=impedance.fit_branches)
    monkeypatch.setattr(impedance, "fit_branches", solve)
    checked = fit_impedance(F, z, **settings, max_reflection_error=0.004)
    assert checked.model != normal.model
    assert max(checked.fit_error, checked.validation_error) <= 0.004
    assert solve.call_count == 2
    assert [call.kwargs["angular"] for call in solve.call_args_list] == [False, True]
    for call in solve.call_args_list:
        np.testing.assert_array_equal(call.args[0].imag, 2 * np.pi * F[::2])
        np.testing.assert_array_equal(call.args[1], air.z0 / z[::2])
    # Corrupt a withheld frequency of a passing training fit. No second attempt.
    solve.reset_mock()
    z[17] = z[17].conjugate()
    with pytest.raises(ValueError, match="validation reflection error"):
        fit_impedance(F, z, **settings, max_reflection_error=0.01)
    solve.assert_called_once()


def test_unresolved_branch_can_matter_only_near_grazing() -> None:
    grid = np.array([5.0, 20.0])
    # At 10 rad/s removal changes normalized admittance from 0.04 to 0.01.
    rows = np.array([[100.0, 100 / 3, 10000.0], [0.0, 100.0, 0.0]])
    assert _unresolved_resonance(grid, rows, 0.1) is None
    center = 10 / (2 * np.pi)
    assert _unresolved_resonance(grid, rows, 0.1, all_angles=True) == pytest.approx(center)
    assert _unresolved_resonance(grid, rows, 0.7, all_angles=True) is None
    # Removing the only branch leaves a rigid wall, with limiting error 2.
    assert _unresolved_resonance(grid, rows[:1], 1.9, all_angles=True) == pytest.approx(center)
    assert _unresolved_resonance(grid, rows[:1], 2, all_angles=True) is None


def test_resonance_support_and_total_reflection_change() -> None:
    # At sqrt(80) rad/s the two parallel branches give reflection -0.2.
    # Removing the resonant branch leaves a perfect match.
    rows = np.array([[1.0, 2.0, 80.0], [0.0, 1.0, 0.0]])
    grid = np.array([7.0, 11.0])
    assert _unresolved_resonance(grid, rows, 0.19) == pytest.approx(np.sqrt(80) / (2 * np.pi))
    assert _unresolved_resonance(grid, rows, 0.2) is None
    assert _unresolved_resonance(grid + 10, rows, 0.01) is None
    # X = -2 and +2 at the inclusive half-power limits. A center at the
    # edge of the measurement band still needs a second training sample.
    center = np.sqrt(80)
    for pair in ([8, 10], [8, center], [center, 10], [np.nextafter(8, 7), np.nextafter(10, 11)]):
        assert _unresolved_resonance(np.array(pair), rows, 0.01) is None
    for points in (
        [7, 8, 11],
        [7, 10, 11],
        [7, 8, 8.5, 11],
        [7, 9, 10, 11],
        [7, center],
        [center, 11],
        [7, np.nextafter(center, 7)],
        [np.nextafter(center, 11), 11],
    ):
        assert _unresolved_resonance(np.array(points), rows, 0.01) == pytest.approx(
            center / (2 * np.pi)
        )


@pytest.mark.parametrize("edge,far", [(8.0, 7.0), (8.5, 7.0), (9.5, 11.0), (10.0, 11.0)])
def test_resonance_tail_uses_complex_change_at_the_edge(edge: float, far: float) -> None:
    # The first branch's half-power band is [8, 10] rad/s. Only the near
    # endpoint is inside. Compute the reflection change from parallel impedances.
    rows = np.array([[1.0, 2.0, 80.0], [0.1, 1.0, 0.0]])
    grid = np.sort([edge, far])
    peak = 2 + 1j * (edge - 80 / edge)
    other = 1 + 0.1j * edge
    both = peak * other / (peak + other)
    change = abs((both - 1) / (both + 1) - (other - 1) / (other + 1))
    assert _unresolved_resonance(grid, rows, change - 1e-10) == pytest.approx(edge / (2 * np.pi))
    assert _unresolved_resonance(grid, rows, change + 1e-10) is None


def test_resonance_tails_with_no_overlap_or_enough_samples() -> None:
    rows = np.array([[1.0, 2.0, 80.0]])
    for grid in ([7, 7.99], [10.01, 11], [7, 8, 8.5], [9.5, 10, 11]):
        assert _unresolved_resonance(np.array(grid), rows, 0.001) is None


def test_one_sample_at_resonance_cannot_resolve_width() -> None:
    air = Air()
    omega = 2 * np.pi * np.array([200, 850, 1500, 2150, 2800])
    center = omega[2]
    # The two panels agree at the peak and nearly agree at all four other
    # sweep frequencies. A separate point 10 Hz away distinguishes them.
    responses = []
    for mass in (3, 6):
        stiffness = mass * center**2
        rows = np.array([[mass, 125, stiffness]]) / air.z0
        assert _unresolved_resonance(omega[::2], rows, 0.02) == pytest.approx(1500)
        w = np.append(omega, 2 * np.pi * 1510)
        z = 125 + 1j * (mass * w - stiffness / w)
        responses.append((z - air.z0) / (z + air.z0))
    difference = abs(responses[0] - responses[1])
    assert difference[2] < 1e-12 and max(difference[:-1]) < 0.02
    assert difference[-1] > 0.5


@pytest.mark.parametrize("center,width,reported", [(200, 1, 200), (90, 160, 100)])
def test_retry_uses_only_training_grid(
    monkeypatch: pytest.MonkeyPatch, center: int, width: int, reported: int
) -> None:
    f = np.arange(100.0, 1000.0, 100.0)
    z = AIR.z0 * (1 + 2j * np.pi * f * 0.0001)
    pair = np.array([[0.0002, 2.0, 0.0]] * 2)
    # The held-out 200 Hz sample is either the peak or the only other sample
    # on a tail reaching 200.4 Hz. Neither can justify keeping the branch.
    narrow = 0.01 * np.array([[1.0, 2 * np.pi * width, (2 * np.pi * center) ** 2]])
    calls = []

    def solve(
        s: np.ndarray, y: np.ndarray, centers: np.ndarray, limit: int, *, angular: bool
    ) -> np.ndarray:
        assert not angular
        calls.append(limit)
        np.testing.assert_array_equal(s.imag, 2 * np.pi * f[::2])
        return {3: np.vstack((pair, narrow)), 2: pair, 1: narrow}[limit]

    monkeypatch.setattr("cabinrir.calibration.impedance.fit_branches", solve)
    result = fit_impedance(f, z, air=AIR, max_reflection_error=0.01)
    assert calls == [3, 2] and len(result.model.branches) == 2
    calls.clear()
    z[1] = z[1].conjugate()
    with pytest.raises(ValueError, match="validation reflection error"):
        fit_impedance(f, z, air=AIR, max_reflection_error=0.01)
    assert calls == [3, 2]  # No further search on a validation failure.
    with pytest.raises(ValueError, match=f"unresolved resonance at {reported} Hz"):
        fit_impedance(f, z, air=AIR, max_reflection_error=0.01, max_branches=1)


def test_angular_check_preserves_supported_lower_order_fit() -> None:
    f = np.linspace(200, 7000, 19)
    z = MikiModel(16_000, 0.035).surface_impedance(f)
    normal = fit_impedance(f, z, air=Air(), max_reflection_error=0.02)
    # Switching objectives before resolving the normal fit's spurious peak
    # discarded a passing five-branch model and missed the upper endpoint.
    checked = fit_impedance(f, z, air=Air(), max_reflection_error=0.02, all_angles=True)
    assert checked.model == normal.model


def test_sparse_occupant_sweep_avoids_spurious_peak() -> None:
    layer = MikiModel(12_000, 0.025)
    f = np.linspace(200, 7000, 19)
    air = Air()
    fit = fit_impedance(f, layer.surface_impedance(f), air=air, max_reflection_error=0.01)
    # Independent 1 Hz check. The original fit passed both sampled error checks
    # but differed by 0.36 near 1858 Hz. No specific optimizer coefficients required.
    dense = np.arange(200, 7001)
    z = layer.surface_impedance(dense)
    pred = fit.model.surface_impedance(dense)
    error = (pred - air.z0) / (pred + air.z0) - (z - air.z0) / (z + air.z0)
    assert np.abs(error).max() < 0.01


@pytest.mark.parametrize(
    "mass,depth,sparse_budget", [(0.765, 0.08, 0.02), (1.2, 0.06, 0.01), (1.2, 0.08, 0.01)]
)
@pytest.mark.parametrize("sparse", [True, False])
def test_leather_seat_resonance_near_lower_edge(
    sparse: bool, mass: float, depth: float, sparse_budget: float
) -> None:
    seat = LimpMembrane(mass, MikiModel(16_000, depth))
    f = np.linspace(200, 7000, 19) if sparse else F
    budget = sparse_budget if sparse else 0.002
    air = Air()
    try:
        fit = fit_impedance(f, seat.surface_impedance(f), air=air, max_reflection_error=budget)
    except ValueError as exc:
        # Sparse sweeps may require a repeat with more samples near the resonance.
        assert sparse and "unresolved resonance at" in str(exc)
        return
    # The 60 mm case used to pass both sampled checks but miss by 0.226 at
    # 222 Hz. The influential branch was centered just below 200 Hz.
    dense = np.arange(200, 7001)
    z = seat.surface_impedance(dense)
    pred = fit.model.surface_impedance(dense)
    error = (pred - air.z0) / (pred + air.z0) - (z - air.z0) / (z + air.z0)
    assert np.abs(error).max() < budget


@pytest.mark.parametrize(
    "f,z",
    [
        ([1, 2], [1j, 1j]),
        ([1, 1, 2], [1 + 1j] * 3),
        ([1, 3, 2], [1 + 1j] * 3),
        ([True, 2, 3], [1 + 1j] * 3),
        ([1, 2, 3], [0.2, 0.3, 0.4]),
        ([1, 2, 3], [1 + 1j, True, 1 + 1j]),
        ([1, 2, 3], [1 + 1j, 1j, 1 + 1j]),
        ([1, 2, 3], [1 + 1j, -1 + 1j, 1 + 1j]),
        ([1, 2, 3], [1 + 1j, np.inf * 1j, 1 + 1j]),
        (F, _panel(F[:-1])),
        (F, np.ma.asarray(_panel(F))),
        (F, _panel(F)[:, None]),
    ],
)
def test_bad_sweeps(f: object, z: object) -> None:
    with pytest.raises(ValueError):
        fit_impedance(f, z, **KW)


@pytest.mark.parametrize(
    "invalid",
    [
        {"air": None},
        {"max_reflection_error": 0},
        {"max_reflection_error": np.nan},
        {"max_branches": True},
        {"max_branches": 0},
        {"max_branches": 13},
        {"all_angles": 1},
    ],
)
def test_invalid_settings(invalid: dict) -> None:
    with pytest.raises(ValueError):
        fit_impedance(F, _panel(F), **{**KW, **invalid})
