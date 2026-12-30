"""Fit on alternating samples and reserve phase-sensitive checks for the other rows."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.calibration.impedance import fit_impedance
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
