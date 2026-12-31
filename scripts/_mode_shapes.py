"""Pressure fields of the rigid Cartesian MPV, restricted to regular air for sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu

CORNERS = np.indices((2, 2, 2)).reshape(3, 8).T


@dataclass
class ModeFields:
    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    values: np.ndarray  # [x, y, z, mode], NaN on exterior and boundary nodes

    def sample(self, points: np.ndarray) -> np.ndarray:
        """Trilinear values, leaving a missing row for any unsupported cube."""
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or points.dtype.kind not in "fiu"
            or not np.isfinite(points).all()
        ):
            raise ValueError("expected finite XYZ points")
        # Like the pinned Cartesian interpolator, use the first node at or above each point.
        lower = np.column_stack(
            [np.searchsorted(axis, x) - 1 for axis, x in zip(self.axes, points.T, strict=True)]
        )
        if np.any(lower < 0) or np.any(lower + 1 >= self.values.shape[:3]):
            raise ValueError("point outside the interpolation grid")
        offsets = np.column_stack(
            [(x - a[i]) / (a[i + 1] - a[i]) for a, x, i in zip(self.axes, points.T, lower.T)]
        )
        index = lower[:, None, :] + CORNERS
        cube = self.values[tuple(index.transpose(2, 0, 1))]
        weights = np.where(CORNERS, offsets[:, None, :], 1 - offsets[:, None, :]).prod(axis=2)
        # A missing corner invalidates the entire stencil, even when its weight is zero.
        supported = np.isfinite(cube).all(axis=(1, 2))
        result = np.full((len(points), self.values.shape[-1]), np.nan)
        result[supported] = np.einsum("ij,ijk->ik", weights[supported], cube[supported])
        return result


def common_samples(pairs: list[ModeFields]) -> tuple[np.ndarray, np.ndarray]:
    """Use the same physical cube centers of the first (coarsest) grid for all fields."""
    if not pairs:
        raise ValueError("expected mode pairs on Cartesian grids")
    coarse = pairs[0]
    lower = np.argwhere(np.isfinite(coarse.values[:-1, :-1, :-1, 0]))
    points = np.column_stack([(a[i] + a[i + 1]) / 2 for a, i in zip(coarse.axes, lower.T)])
    fields = np.stack([pair.sample(points) for pair in pairs])
    shared = np.isfinite(fields).all(axis=(0, 2))
    if shared.sum() < 2:
        raise ValueError("too few common air points")
    return points[shared], fields[:, shared, :]


def modal_assurance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Squared column correlations for real pressure shapes on common air points."""
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("expected two matrices on the same air samples")
    for fields in (x, y):
        if (
            not 1 <= fields.shape[1] <= len(fields)
            or fields.dtype.kind not in "fiu"
            or not np.isfinite(fields).all()
            or np.linalg.matrix_rank(fields) != fields.shape[1]
        ):
            raise ValueError("expected independent finite mode shapes on common air points")
    cross = (x / np.linalg.norm(x, axis=0)).T @ (y / np.linalg.norm(y, axis=0))
    return cross**2


def overlap(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the 2 × 2 MAC matrix and the cosines of the two principal angles."""
    if x.ndim != 2 or x.shape != y.shape or x.shape[1] != 2:
        raise ValueError("expected matching two-mode samples")
    mac = modal_assurance(x, y)
    qx, qy = np.linalg.qr(x)[0], np.linalg.qr(y)[0]
    return mac, np.linalg.svd(qx.T @ qy, compute_uv=False)


def participation(pair: ModeFields, grid: Any, scene: Any, points: np.ndarray) -> np.ndarray:
    """Check the point projections against both roles of the pinned CPU interpolator."""
    values = pair.sample(points)
    if values.shape != (2, 2) or not np.isfinite(values).all():
        raise ValueError("each endpoint requires eight regular interior nodes")
    flat = pair.values.reshape(-1, 2)
    for s, r in ((0, 1), (1, 0)):
        com = cpu.prepare_points(grid, scene, points[s], points[[r]], fcc=False)
        source = com.in_alpha @ flat[com.in_ixyz]
        receiver = com.out_alpha[0] @ flat[com.out_ixyz[0]]
        if not np.allclose([source, receiver], values[[s, r]], rtol=0, atol=1e-11):
            raise ValueError("source and receiver modal projections disagree")
    return values
