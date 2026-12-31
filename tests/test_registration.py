"""Synthetic survey anchors and independent holdout points, with no CAD backend."""

from dataclasses import FrozenInstanceError

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.geometry import DeviceSpec
from cabinrir.geometry.registration import fit_registration, registration_displacement_bounds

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


def _rotate(rows: np.ndarray, angles: tuple[float, ...]) -> np.ndarray:
    """Apply Rodrigues' formula about the three fixed axes in turn."""
    for axis, angle in zip(np.eye(3), np.radians(angles), strict=True):
        parallel = np.outer(rows @ axis, axis)
        rows = parallel + np.cos(angle) * (rows - parallel) + np.sin(angle) * np.cross(axis, rows)
    return rows


def test_displacement_bound_attained_by_rotation_and_translation() -> None:
    anchors = np.array([[x, y, 0] for x in (-0.5, 0.5) for y in (-0.06, 0.06)])
    point = np.array([[0, 0, 0.08]])
    angles = (60, 0, 0)
    # A 60° turn moves each anchor 60 mm, perpendicular to the point's
    # 80 mm motion. Translate another 45 mm along the point's displacement.
    delta = _rotate(point, angles) - point
    shift = 0.045 * delta / np.linalg.norm(delta)
    moves = _rotate(anchors, angles) + shift - anchors
    np.testing.assert_allclose(np.linalg.norm(moves, axis=1), 0.075, rtol=1e-14)
    actual = np.linalg.norm(delta + shift, axis=1)
    np.testing.assert_allclose(actual, [0.125], rtol=1e-14)
    bound = registration_displacement_bounds(anchors, point, max_anchor_shift_m=0.075)
    np.testing.assert_allclose(bound, actual, rtol=1e-14)


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_displacement_bounds_follow_units_and_point_order(scale: float) -> None:
    # Each corner lies 50 mm from the long axis. A 120 mm lever arm gives
    # an amplification of 13/5. The centroid can only translate.
    corners = np.array(
        [[x, y, z] for x in (-0.2, 0.2) for y in (-0.04, 0.04) for z in (-0.03, 0.03)]
    )
    points = np.array([[0, 0, 0.12], [0, 0, 0], [0, 0, 0.12]])
    anchors = scale * (corners @ ROTATION.T + SHIFT)
    devices = scale * (points @ ROTATION.T + SHIFT)
    bounds = registration_displacement_bounds(anchors, devices, max_anchor_shift_m=scale * 0.005)
    assert bounds.shape == (3,) and bounds.dtype == np.float64
    np.testing.assert_allclose(bounds / scale, [0.013, 0.005, 0.013], rtol=1e-13)

    # Even a half-turn can add at most twice the distance to the centroid.
    large = registration_displacement_bounds(anchors, devices, max_anchor_shift_m=scale * 0.2)
    np.testing.assert_allclose(large / scale, [0.44, 0.2, 0.44], rtol=1e-13)


def test_registered_pose_maps_local_offsets_in_channel_order() -> None:
    fit = fit_registration(SURVEY, CABIN, max_error_m=1e-12)
    position = np.array([0.15, -0.30, 0.45])
    angles = (24, -35, 68)
    offsets = np.array([[-0.06, 0.01, 0.02], [0, 0, 0], [0.06, 0, 0]])
    pose = fit.apply_pose(position, angles)
    assert isinstance(pose, DeviceSpec)
    expected = fit.apply(position + _rotate(offsets, angles))
    actual = pose.position_m + _rotate(offsets, pose.orientation_deg)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("pitch", [-90, -89.9999999, 89.9999999, 90])
def test_registered_pose_near_vertical_axis(pitch: float) -> None:
    angles = (35, 21, -80)
    local = _rotate(np.eye(3), angles)
    target = _rotate(np.eye(3), (45, pitch, 100))
    fit = fit_registration(local, target, max_error_m=1e-12)
    pose = fit.apply_pose([0, 0, 0], angles)
    # At vertical pitch the Euler angles are nonunique. Compare all three axes.
    np.testing.assert_allclose(_rotate(np.eye(3), pose.orientation_deg), target, rtol=0, atol=1e-14)


def test_registered_pose_validates_single_vectors_and_angle_ranges() -> None:
    fit = fit_registration(SURVEY, CABIN, max_error_m=1e-12)
    zero = [0, 0, 0]
    for bad in ([zero], [1, 2], [0, True, 1], [0, 1j, 0], [0, np.nan, 0], np.ma.array(zero)):
        with pytest.raises(ValueError, match="position_m"):
            fit.apply_pose(bad, zero)
        with pytest.raises(ValueError, match="orientation_deg"):
            fit.apply_pose(zero, bad)
    for invalid in ((181, 0, 0), (0, -91, 0), (0, 0, -181)):
        with pytest.raises(ValueError, match="orientation_deg"):
            fit.apply_pose(zero, invalid)
    with pytest.raises(ValueError, match="finite"):
        fit.apply_pose([1.5e308, -1.5e308, 1.5e308], zero)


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


def test_displacement_bounds_require_valid_landmarks_even_at_zero_shift() -> None:
    fixed = registration_displacement_bounds(SURVEY[:3], CABIN, max_anchor_shift_m=0)
    np.testing.assert_array_equal(fixed, np.zeros(len(CABIN)))
    for anchors, message in [
        (SURVEY[:2], "three"),
        (SURVEY[[0, 1, 2, 2]], "distinct"),
        (np.arange(9).reshape(3, 3), "noncollinear"),
        (np.ma.array(SURVEY), "anchors_m"),
    ]:
        with pytest.raises(ValueError, match=message):
            registration_displacement_bounds(anchors, CABIN, max_anchor_shift_m=0)
    for bad in ([], [[0, 1, True]], [[0, np.inf, 1]], [[0, 1j, 0]]):
        with pytest.raises(ValueError, match="points_m"):
            registration_displacement_bounds(SURVEY, bad, max_anchor_shift_m=0.002)
    for limit in (True, "1", 1j, -1, np.inf, np.nan, [0.1]):
        with pytest.raises(ValueError, match="max_anchor_shift_m"):
            registration_displacement_bounds(SURVEY, CABIN, max_anchor_shift_m=limit)
    with pytest.raises(ValueError, match="finite"):
        registration_displacement_bounds(SURVEY, [[1e308, 0, 0]], max_anchor_shift_m=1e308)
