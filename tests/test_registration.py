"""Synthetic survey anchors and independent holdout points, with no CAD backend."""

from dataclasses import FrozenInstanceError

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.geometry.registration import fit_registration

SURVEY = np.array([[0, 0, 0], [1.2, 0, 0], [0, 0.8, 0], [0, 0, 0.5], [0.2, 0.4, 0.1]])
# Proper rotation from the quaternion (1, 2, 3, 4) / sqrt(30).
ROTATION = np.array([[-10, 2, 11], [10, -5, 10], [5, 14, 2]]) / 15
SHIFT = (0.84, -0.25, 0.57)
CABIN = SURVEY @ ROTATION.T + SHIFT


def test_non_axial_rotation_and_independent_points() -> None:
    fit = fit_registration(SURVEY, CABIN, max_error_m=1e-12)
    assert fit.coplanar is False and max(fit.residuals_m) < 1e-14
    np.testing.assert_allclose(fit.rotation, ROTATION, atol=1e-14)
    np.testing.assert_allclose(fit.translation_m, SHIFT, atol=1e-14)
    assert isinstance(fit.rotation[0], tuple) and isinstance(fit.residuals_m, tuple)
    with pytest.raises(FrozenInstanceError):
        fit.coplanar = True

    points = np.array([[0.15, -0.30, 0.45], [0.45, 0.15, -0.15]])
    expected = np.array([[0.19, 0.50, -0.17], [-0.39, 0.15, 0.27]]) + SHIFT
    actual = fit.apply(points[[1, 0, 1]])
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected[[1, 0, 1]], rtol=0, atol=1e-14)
    assert np.linalg.norm(actual[1] - actual[0]) == pytest.approx(
        np.linalg.norm(points[0] - points[1])
    )


def test_three_coplanar_anchors_cannot_rule_out_mirroring() -> None:
    plane = SURVEY[:3]
    fit = fit_registration(plane, plane * [-1, 1, 1], max_error_m=1e-12)
    assert fit.coplanar is True
    # The proper rotation matching the reflected triangle flips the unseen normal.
    np.testing.assert_allclose(fit.apply([[0, 0, 1]]), [[0, 0, -1]], atol=1e-14)


def test_noisy_anchor_limit_is_per_point_and_inclusive() -> None:
    anchors = np.vstack((np.eye(3), -np.eye(3), np.zeros(3)))
    noisy = anchors.copy()
    noisy[-1, 0] += 0.007
    fit = fit_registration(anchors, noisy, max_error_m=0.01)
    np.testing.assert_allclose(fit.translation_m, [0.001, 0, 0], atol=1e-14)
    assert fit.residuals_m == pytest.approx([0.001] * 6 + [0.006])
    fit_registration(anchors, noisy, max_error_m=max(fit.residuals_m))
    with pytest.raises(ValueError, match="max_error_m"):
        fit_registration(anchors, noisy, max_error_m=0.005)


def test_reject_reflection_unit_error_and_bad_pairing() -> None:
    for bad in (CABIN * [-1, 1, 1], CABIN * 1000, CABIN[[1, 0, 2, 3, 4]]):
        with pytest.raises(ValueError, match="exceeds"):
            fit_registration(SURVEY, bad, max_error_m=0.001)
    # Even with a loose limit, mirrored regular tetrahedra have no unique solution.
    tetra = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    with pytest.raises(ValueError, match="unique"):
        fit_registration(tetra, tetra * [-1, 1, 1], max_error_m=10)
    # Each projection is a square, but only one shared coordinate is constrained.
    with pytest.raises(ValueError, match="unique"):
        fit_registration(tetra * [1, 1, 0], tetra * [1, 0, 1], max_error_m=10)


def test_invalid_anchors_and_channel_positions() -> None:
    fit = fit_registration(SURVEY, CABIN, max_error_m=1e-12)
    for bad in (
        [],
        [0, 0, 0],
        [[1, True, 3]],
        [[1, np.nan, 0]],
        [[0, 1j, 0]],
        np.ma.array(SURVEY, mask=True),
    ):
        with pytest.raises(ValueError, match="points_m"):
            fit.apply(bad)
        with pytest.raises(ValueError, match="survey_m"):
            fit_registration(bad, CABIN, max_error_m=1)
    for bad in (SURVEY[:-1], SURVEY[[0, 1, 2, 3, 3]], np.arange(15).reshape(5, 3)):
        for a, b in ((bad, CABIN), (CABIN, bad)):
            with pytest.raises(ValueError):
                fit_registration(a, b, max_error_m=100)
    with pytest.raises(ValueError, match="three"):
        fit_registration(SURVEY[:2], CABIN[:2], max_error_m=1)
    with pytest.raises(ValueError, match="finite"):
        fit.apply([[1.5e308, -1.5e308, 1.5e308]])
    with pytest.raises(ValueError, match="finite"):
        fit_registration(SURVEY * 1e200, CABIN * 1e200, max_error_m=1e200)


@pytest.mark.parametrize("limit", [True, "1", 1j, 0, -1, np.inf, np.nan, [0.1]])
def test_invalid_error_budget(limit: object) -> None:
    with pytest.raises(ValueError, match="max_error_m"):
        fit_registration(SURVEY, CABIN, max_error_m=limit)
