"""Independent checks of the weighted echo canceller using short synthetic signals."""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("scipy")
import numpy as np

pytestmark = pytest.mark.solvers_cpu

SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/_echo_filter.py"))
tap_weights = SCRIPT["tap_weights"]
adapt = SCRIPT["adapt"]
erle_db = SCRIPT["erle_db"]


def test_gaussian_power_profile_with_zero_extension_and_one_silent_path() -> None:
    impulses = np.zeros((3, 17))
    impulses[0, [0, 16]] = [2, -1]
    impulses[1, 16] = -3e-200  # Squaring before scaling would make this path silent.
    # Every offset is within four standard deviations. No reflected edge samples.
    t = np.arange(57)
    left = np.exp(-0.5 * (t / 16) ** 2)
    right = np.exp(-0.5 * ((t - 16) / 16) ** 2)
    weights = tap_weights(impulses, len(t))
    for row, power in zip(weights[:2], (4 * left + right, right), strict=True):
        np.testing.assert_allclose(row, 0.5 + 0.5 * len(t) * power / power.sum())
    np.testing.assert_array_equal(weights[2], np.ones(len(t)))
    np.testing.assert_allclose(weights.mean(axis=1), np.ones(3))


def test_two_causal_updates_from_rest_on_each_call() -> None:
    # Units of 1e-4 make the regularizer one in the scaled normalizer.
    pilot = 1e-4 * np.array([1, -2])
    echoes = 1e-4 * np.array([[2, 6], [6, 3]])
    weights = np.array([[1, 2], [2, 1]])
    # First coefficients (0.5, 0), (2, 0). With history (-2, 1), both
    # errors are 7 and the two weighted denominators are 7 and 10.
    for _ in range(2):
        result = adapt(pilot, echoes, weights)
        np.testing.assert_allclose(result, [[-0.5, 1], [0.6, 0.35]], atol=1e-14)


def test_full_echo_and_residual_include_the_last_tap() -> None:
    # Echoes (1, 1, -2), (0, 1, 2). Residuals (0, -1, -2), (-1, -1, 2).
    plant = np.array([[1, -1], [0, 1]])
    coefficients = np.array([[1, 0], [1, 0]])
    result = erle_db(np.array([1, 2]), plant, coefficients)
    np.testing.assert_allclose(result, 10 * np.log10([6 / 5, 5 / 6]))


def test_undefined_energy_ratio_on_one_path_fails_the_comparison() -> None:
    plant = np.eye(2)
    for bad in (np.array([[0, 0], [1, 0]]), np.array([[1, 0], [1, 0]])):
        with pytest.raises(ValueError):
            erle_db(np.ones(3), bad, plant)


@pytest.mark.parametrize("taps, length", [(2, 1), (2, 2.0), (1, True)])
def test_invalid_tap_count(taps: int, length: object) -> None:
    with pytest.raises(ValueError):
        tap_weights(np.ones((1, taps)), length)


def test_bad_paths_and_nonpositive_weights() -> None:
    x, echoes, taps = np.ones(3), np.ones((2, 3)), np.ones((2, 2))
    for bad in (taps[0], taps * np.nan, taps.astype(complex)):
        with pytest.raises(ValueError):
            tap_weights(bad, 2)
    for bad in (taps[:1], taps * np.inf, taps * 0, -taps):
        with pytest.raises(ValueError):
            adapt(x, echoes, bad)
    for bad in (echoes[:, :2], echoes[0], echoes * np.nan):
        with pytest.raises(ValueError):
            adapt(x, bad, taps)
    for bad in (x[:, None], x * np.inf):
        with pytest.raises(ValueError):
            adapt(bad, echoes, taps)
        with pytest.raises(ValueError):
            erle_db(bad, taps, -taps)
    for bad in (taps[:1], taps * np.nan):
        with pytest.raises(ValueError):
            erle_db(x, taps, -bad)
