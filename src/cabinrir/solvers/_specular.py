"""Direct and reflected image paths on inward-facing cabin triangles."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import trimesh

_DISTANCE_M = 1e-9
_NORMAL_TOL = 1e-9
_MIN_COSINE = 1e-8


@dataclass(frozen=True)
class Reflection:
    """A distinct reflection point on an exposed cabin surface."""

    point_m: tuple[float, float, float]
    tag: str
    incidence_cosine: float


def _planes(mesh: trimesh.Trimesh) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Five half-spaces per triangle. A point p touches if planes @ p - offsets >= -tol."""
    triangles = np.asarray(mesh.triangles)
    edges = np.roll(triangles, -1, axis=1) - triangles
    # Derive normals from winding. Cached Trimesh normals may predate a mesh inversion.
    normals = np.cross(edges[:, :1], edges[:, 1:2])
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    sides = np.cross(normals, edges)
    sides /= np.linalg.norm(sides, axis=2, keepdims=True)
    # Both sides of the supporting plane, followed by the three inward edge normals.
    planes = np.concatenate((normals, -normals, sides), axis=1)
    offsets = np.einsum("ijk,ijk->ij", planes, triangles[:, (0, 0, 0, 1, 2)])
    return planes, offsets


def _clear(
    a: NDArray[np.float64], b: NDArray[np.float64], ignore: NDArray[np.bool_] | None = None
) -> bool:
    """Clip a segment against each triangle using signed half-space distances at its ends."""
    possible = ((a >= -_DISTANCE_M) | (b >= -_DISTANCE_M)).all(axis=1)
    if ignore is not None:
        possible[ignore] = False
    if not possible.any():
        return True
    a, b = a[possible], b[possible]

    def trim(start: NDArray[np.float64], end: NDArray[np.float64]) -> NDArray[np.float64]:
        # If start is outside, end must be inside this half-space, so the slope is positive.
        fraction = np.zeros_like(start)
        np.divide(-_DISTANCE_M - start, end - start, out=fraction, where=start < -_DISTANCE_M)
        return fraction.max(axis=1)

    # Any remaining interval, even a single point or a coplanar contact, blocks the ray.
    return bool(np.all(trim(a, b) + trim(b, a) > 1.0))


def _contact(
    face: int,
    hit: NDArray[np.float64],
    normals: NDArray[np.float64],
    tags: Sequence[str],
) -> NDArray[np.bool_] | None:
    """Count same-material seams once and omit creases or material transitions."""
    touching = (hit >= -_DISTANCE_M).all(axis=1)
    neighbors = np.flatnonzero(touching)
    if not touching[face] or face != neighbors[0]:
        return None
    if any(tags[j] != tags[face] for j in neighbors):
        return None
    if np.any(np.linalg.norm(normals[touching] - normals[face], axis=1) > _NORMAL_TOL):
        return None
    return touching


def trace(
    mesh: trimesh.Trimesh,
    tags: Sequence[str],
    source: NDArray[np.float64],
    receiver: NDArray[np.float64],
    *,
    direct_only: bool = False,
) -> tuple[bool, tuple[Reflection, ...]]:
    """Trace distinct in-air points on a verified shell, returning paths in face order."""
    planes, offsets = _planes(mesh)
    start = planes @ source - offsets
    end = planes @ receiver - offsets
    if direct_only:
        return _clear(start, end), ()
    # Both endpoints must be on the inward side of the reflecting plane.
    faces = np.flatnonzero((start[:, 0] > _DISTANCE_M) & (end[:, 0] > _DISTANCE_M))
    s, r = start[faces, 0], end[faces, 0]
    normals = planes[:, 0]
    # Intersect the image ray with each plane, symmetrically in source and receiver.
    points = (
        r[:, None] * (source - s[:, None] * normals[faces])
        + s[:, None] * (receiver - r[:, None] * normals[faces])
    ) / (s + r)[:, None]
    cosine = (s + r) / np.sqrt(np.sum((source - receiver) ** 2) + 4 * s * r)
    margins = np.einsum("ijk,ik->ij", planes[faces], points) - offsets[faces]
    candidates = (margins >= -_DISTANCE_M).all(axis=1) & (cosine > _MIN_COSINE)

    reflections = []
    for k in np.flatnonzero(candidates):
        face = faces[k]
        hit = planes @ points[k] - offsets
        touching = _contact(face, hit, normals, tags)
        if touching is None:
            continue
        if _clear(start, hit, touching) and _clear(end, hit, touching):
            x, y, z = points[k]
            reflections.append(
                Reflection((float(x), float(y), float(z)), tags[face], min(1.0, float(cosine[k])))
            )
    return _clear(start, end), tuple(reflections)


def trace_pairs(
    mesh: trimesh.Trimesh,
    tags: Sequence[str],
    source: NDArray[np.float64],
    receiver: NDArray[np.float64],
) -> tuple[tuple[Reflection, Reflection], ...]:
    """Unfold the first and last legs onto one segment between the two images."""
    planes, offsets = _planes(mesh)
    normals = planes[:, 0]
    start = planes @ source - offsets
    end = planes @ receiver - offsets
    last = np.flatnonzero(end[:, 0] > _DISTANCE_M)
    depth = end[last, 0]
    images = receiver - 2 * depth[:, None] * normals[last]
    paths = []
    # One first face at a time bounds the working arrays by the triangle count.
    for i in np.flatnonzero(start[:, 0] > _DISTANCE_M):
        height = start[i, 0]
        image = source - 2 * height * normals[i]
        ray = images - image
        length = np.linalg.norm(ray, axis=1)
        enter = ray @ normals[i]
        leave = -np.einsum("ij,ij->i", ray, normals[last])
        # The ray must cross both mirrors in order, away from grazing incidence.
        valid = (enter > np.maximum(height, _MIN_COSINE * length)) & (
            leave > np.maximum(depth, _MIN_COSINE * length)
        )
        k = np.flatnonzero(valid)
        u = height / enter[k]
        v = depth[k] / leave[k]
        p = image + u[:, None] * ray[k]
        q = images[k] - v[:, None] * ray[k]
        first_hit = p @ planes[i].T - offsets[i]
        second_hit = np.einsum("ijk,ik->ij", planes[last[k]], q) - offsets[last[k]]
        candidates = (
            ((1 - (u + v)) * length[k] > _DISTANCE_M)
            & (first_hit >= -_DISTANCE_M).all(axis=1)
            & (second_hit >= -_DISTANCE_M).all(axis=1)
        )
        for m in np.flatnonzero(candidates):
            index = k[m]
            j = last[index]
            a = planes @ p[m] - offsets
            b = planes @ q[m] - offsets
            left = _contact(i, a, normals, tags)
            right = _contact(j, b, normals, tags)
            if left is None or right is None:
                continue
            if _clear(start, a, left) and _clear(a, b, left | right) and _clear(b, end, right):
                paths.append(
                    (
                        Reflection(
                            tuple(p[m].tolist()),
                            tags[i],
                            min(1.0, float(enter[index] / length[index])),
                        ),
                        Reflection(
                            tuple(q[m].tolist()),
                            tags[j],
                            min(1.0, float(leave[index] / length[index])),
                        ),
                    )
                )
    return tuple(paths)
