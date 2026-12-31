"""Fit on alternating samples and reserve phase-sensitive checks for the other rows."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.calibration.impedance import _unresolved_resonance, fit_impedance
from cabinrir.materials import Air, MikiModel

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


def test_layer_held_out_residuals_match_independent_calculation() -> None:
    f = F[:-1]
    z = MikiModel(16_000, 0.08).surface_impedance(f, air=AIR)
    fit = fit_impedance(f, z, air=AIR, max_reflection_error=0.01)
    prediction = fit.model.surface_impedance(f)
    difference = np.abs(2 * AIR.z0 * (prediction - z) / ((z + AIR.z0) * (prediction + AIR.z0)))
    assert fit.validation_error == pytest.approx(max(difference[1:-1:2]), abs=1e-14)
    assert fit.fit_error == pytest.approx(max(max(difference[::2]), difference[-1]), abs=1e-14)


def test_resonance_support_and_total_reflection_change() -> None:
    # At sqrt(80) rad/s the two parallel branches give reflection -0.2.
    # Removing the resonant branch leaves a perfect match.
    rows = np.array([[1.0, 2.0, 80.0], [0.0, 1.0, 0.0]])
    grid = np.array([7.0, 11.0])
    assert _unresolved_resonance(grid, rows, 0.19) == pytest.approx(np.sqrt(80) / (2 * np.pi))
    assert _unresolved_resonance(grid, rows, 0.2) is None
    assert _unresolved_resonance(grid + 10, rows, 0.01) is None
    for edge in (8, 10):  # X = -2 and +2 at the two inclusive half-power limits.
        assert _unresolved_resonance(np.array([7, edge, 11]), rows, 0.01) is None


def test_retry_uses_only_training_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    f = np.arange(100.0, 1000.0, 100.0)
    z = AIR.z0 * (1 + 2j * np.pi * f * 0.0001)
    pair = np.array([[0.0002, 2.0, 0.0]] * 2)
    # A held-out frequency exactly at the narrow peak cannot justify keeping it.
    narrow = np.array([[1.0, 0.1, (2 * np.pi * f[1]) ** 2]])
    calls = []

    def solve(s: np.ndarray, y: np.ndarray, centers: np.ndarray, limit: int) -> np.ndarray:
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
    with pytest.raises(ValueError, match="unresolved resonance at 200 Hz"):
        fit_impedance(f, z, air=AIR, max_reflection_error=0.01, max_branches=1)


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
    ],
)
def test_invalid_settings(invalid: dict) -> None:
    with pytest.raises(ValueError):
        fit_impedance(F, _panel(F), **{**KW, **invalid})
