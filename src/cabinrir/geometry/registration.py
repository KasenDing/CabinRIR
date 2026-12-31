"""Rigid registration of paired survey and cabin landmarks in meters."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._arrays import xyz_rows

_Point = tuple[float, float, float]
_Array = NDArray[np.float64]


def _finite(values: _Array) -> _Array:
    if not np.isfinite(values).all():
        raise ValueError("registration calculations must remain finite")
    return values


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
