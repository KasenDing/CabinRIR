"""Rigid registration of paired survey and cabin landmarks in meters."""

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, sin

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._arrays import finite_numbers, xyz_rows
from .spec import DeviceSpec

_Point = tuple[float, float, float]
_Array = NDArray[np.float64]


def _finite(values: _Array) -> _Array:
    if not np.isfinite(values).all():
        raise ValueError("registration calculations must remain finite")
    return values


def _triple(values: ArrayLike, name: str) -> _Point:
    vector = finite_numbers(values, name)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have three components")
    return tuple(vector.tolist())


def _angles(rotation: _Array) -> _Point:
    """Recover roll, pitch and yaw from Rz @ Ry @ Rx, including vertical +X."""
    x, y, z = rotation[:, 0]
    horizontal = hypot(x, y)
    if horizontal <= 16 * np.finfo(float).eps:
        # At a pole yaw is arbitrary. Let roll carry the remaining rotation.
        horizontal = yaw = 0.0
    else:
        yaw = atan2(y, x)
    pitch = atan2(-z, horizontal)
    # Undo yaw. Row two of Ry @ Rx is (0, cos(roll), -sin(roll)) even
    # when the usual third-row terms are scaled by a tiny cos(pitch).
    _, c, minus_s = [-sin(yaw), cos(yaw), 0] @ rotation
    return degrees(atan2(-minus_s, c)), degrees(pitch), degrees(yaw)


@dataclass(frozen=True)
class Registration:
    """Map survey columns to cabin columns by rotation @ point + translation_m."""

    rotation: tuple[_Point, _Point, _Point]
    translation_m: _Point
    residuals_m: tuple[float, ...]
    coplanar: bool

    def apply(self, points_m: ArrayLike) -> _Array:
        """Transform XYZ rows in meters, retaining input order and repeated points."""
        with np.errstate(over="ignore", invalid="ignore"):
            points = xyz_rows(points_m, "points_m")
            return _finite(points @ np.transpose(self.rotation) + self.translation_m)

    def apply_pose(self, position_m: ArrayLike, orientation_deg: ArrayLike) -> DeviceSpec:
        """Register a survey origin and local-to-survey roll, pitch and yaw in degrees.

        The returned cabin pose still needs the usual placement and clearance checks.
        """
        pose = DeviceSpec(
            position_m=_triple(position_m, "position_m"),
            orientation_deg=_triple(orientation_deg, "orientation_deg"),
        )
        angles = np.radians(pose.orientation_deg)
        cx, cy, cz = np.cos(angles)
        sx, sy, sz = np.sin(angles)
        rotation = (
            np.asarray(self.rotation)
            @ [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]
            @ [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
            @ [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
        )
        return DeviceSpec(
            position_m=tuple(self.apply([pose.position_m])[0].tolist()),
            orientation_deg=_angles(rotation),
        )


def _center(points: _Array, name: str) -> tuple[_Array, _Array, bool]:
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError(f"{name} anchors must be distinct")
    # Work relative to one landmark so a large survey origin does not inflate the rank.
    offsets = _finite(points - points[0])
    rank = np.linalg.matrix_rank(offsets)
    if rank < 2:
        raise ValueError(f"{name} anchors must be noncollinear")
    mean = _finite(offsets.mean(axis=0))
    return offsets - mean, points[0] + mean, bool(rank == 2)


def registration_displacement_bounds(
    anchors_m: ArrayLike, points_m: ArrayLike, *, max_anchor_shift_m: float
) -> _Array:
    """Bound how far each point can move between two proper rigid placements.

    Supply XYZ rows in the same survey frame. Every anchor must move by at
    most max_anchor_shift_m between placements. For two fits to the same
    targets, the sum of their maximum residuals is a valid limit. This
    accounts only for uncertainty in the shared transform.
    """
    if (
        not np.isscalar(max_anchor_shift_m)
        or np.asarray(max_anchor_shift_m).dtype.kind not in "iuf"
        or not 0 <= float(max_anchor_shift_m) < np.inf
    ):
        raise ValueError("max_anchor_shift_m must be a nonnegative finite distance in meters")
    shift = float(max_anchor_shift_m)
    anchors = xyz_rows(anchors_m, "anchors_m")
    points = xyz_rows(points_m, "points_m")
    if len(anchors) < 3:
        raise ValueError("expected at least three anchors")
    with np.errstate(over="ignore", invalid="ignore"):
        # Keep the centroid relative to one landmark even when computing the lever arms.
        try:
            x, center, _ = _center(_finite(anchors - anchors[0]), "anchors_m")
            s = _finite(np.linalg.svd(x, compute_uv=False))
        except np.linalg.LinAlgError as exc:
            raise ValueError("could not resolve the anchor geometry") from exc
        radius = _finite(np.hypot.reduce(points - anchors[0] - center, axis=1))
        # The RMS distance to any rotation axis through the centroid is
        # at least the RMS distance to the best fitting line.
        spread = hypot(s[1], s[2]) / np.sqrt(len(anchors))
        if not 0 < spread < np.inf:
            raise ValueError("could not resolve the anchor spread")
        if shift == 0:
            return np.zeros_like(radius)
        # Centroid motion and rotation add in quadrature over the anchors.
        # Apply Cauchy-Schwarz at the device and cap rotation by a half-turn.
        bound = shift * np.hypot(1, radius / spread)
        return _finite(np.minimum(bound, shift + 2 * radius))


def fit_registration(
    survey_m: ArrayLike, cabin_m: ArrayLike, *, max_error_m: float
) -> Registration:
    """Fit an equally weighted proper rigid transform to corresponding XYZ rows.

    Minimize summed squared errors, then check each anchor against max_error_m.
    If either set is coplanar, the anchors alone cannot verify handedness.
    """
    if (
        not np.isscalar(max_error_m)
        or np.asarray(max_error_m).dtype.kind not in "iuf"
        or not 0 < float(max_error_m) < np.inf
    ):
        raise ValueError("max_error_m must be a positive finite distance in meters")
    with np.errstate(over="ignore", invalid="ignore"):
        survey = xyz_rows(survey_m, "survey_m")
        cabin = xyz_rows(cabin_m, "cabin_m")
        if len(survey) != len(cabin) or len(survey) < 3:
            raise ValueError("expected at least three paired survey and cabin anchors")
        try:
            x, origin, flat_x = _center(survey, "survey_m")
            y, target, flat_y = _center(cabin, "cabin_m")
            u, s, vt = np.linalg.svd(_finite(x.T @ y))
        except np.linalg.LinAlgError as exc:
            raise ValueError("could not resolve the anchor geometry") from exc
        # Relative rank threshold for the 3-by-3 matrix. A reflection with
        # tied smallest singular values has no unique axis to correct.
        tol = 3 * np.finfo(float).eps * _finite(s)[0]
        improper = np.linalg.det(u @ vt) < 0
        if s[1] <= tol or (improper and s[1] - s[2] <= tol):
            raise ValueError("anchor pairing cannot determine a unique rotation")
        # Kabsch correction on the least constrained axis rules out a reflection.
        if improper:
            u[:, -1] *= -1
        rotation = vt.T @ u.T
        translation = target - rotation @ origin
        residuals = _finite(np.hypot.reduce(survey @ rotation.T + translation - cabin, axis=1))
    worst = int(residuals.argmax())
    if residuals[worst] > max_error_m:
        raise ValueError(
            f"anchor {worst} error {residuals[worst]:g} m exceeds max_error_m {max_error_m:g} m"
        )
    return Registration(
        tuple(tuple(row) for row in rotation.tolist()),
        tuple(translation.tolist()),
        tuple(residuals.tolist()),
        flat_x or flat_y,
    )
