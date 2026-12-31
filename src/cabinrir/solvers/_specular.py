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


def _outer_images(
    mesh: trimesh.Trimesh,
    planes: NDArray[np.float64],
    offsets: NDArray[np.float64],
    point: NDArray[np.float64],
    margins: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Find possible outer faces for each middle triangle, looking from one endpoint."""
    normals = planes[:, 0]
    height = margins[:, 0]
    images = point - 2 * height[:, None] * normals
    # Both the real endpoint and its image must face their respective mirrors.
    possible = (height > _DISTANCE_M) & (normals @ images.T - offsets[:, :1] > _DISTANCE_M)
    # Project the outer triangle's three edge tests from the image through the mirror.
    # For a prospective middle hit q at depth d, the outer hit is (h*q + d*image)/(h+d).
    # Each numerator is affine in q. Exclude a triangle only if all its vertices
    # fail the same test. Work on the vertices once, independently of the other endpoint.
    faces = np.asarray(mesh.faces)
    vertices = np.asarray(mesh.vertices)
    outer = np.flatnonzero(height > _DISTANCE_M)
    depth = normals[outer] @ vertices.T - offsets[outer, :1]

    def any_vertex(inside: NDArray[np.bool_]) -> NDArray[np.bool_]:
        return (inside[:, faces[:, 0]] | inside[:, faces[:, 1]] | inside[:, faces[:, 2]]).T

    # A real hit beyond the outer mirror must be on its inward side.
    possible[:, outer] &= any_vertex(depth >= -_DISTANCE_M)
    for side in range(2, 5):
        edge = planes[outer, side]
        offset = offsets[outer, side] - _DISTANCE_M
        at_image = np.einsum("ij,ij->i", edge, images[outer]) - offset
        test = (edge @ vertices.T - offset[:, None]) * height[outer, None]
        test += at_image[:, None] * depth
        possible[:, outer] &= any_vertex(test >= 0)
    return images, possible


def _outer_hits(
    planes: NDArray[np.float64],
    offsets: NDArray[np.float64],
    faces: NDArray[np.intp],
    images: NDArray[np.float64],
    height: NDArray[np.float64],
    middle: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Intersect each image-to-middle segment with its actual outer triangle."""
    ray = middle - images[faces]
    length = np.linalg.norm(ray, axis=1)
    enter = np.einsum("ij,ij->i", ray, planes[faces, 0])
    valid = enter > np.maximum(height[faces], _MIN_COSINE * length)
    u = np.divide(height[faces], enter, out=np.zeros_like(enter), where=valid)
    hits = images[faces] + u[:, None] * ray
    margins = np.einsum("ijk,ik->ij", planes[faces], hits) - offsets[faces]
    valid &= ((1 - u) * length > _DISTANCE_M) & (margins >= -_DISTANCE_M).all(axis=1)
    cosine = np.divide(enter, length, out=np.zeros_like(enter), where=valid)
    return hits, cosine, valid


def trace_triples(
    mesh: trimesh.Trimesh,
    tags: Sequence[str],
    source: NDArray[np.float64],
    receiver: NDArray[np.float64],
) -> tuple[tuple[Reflection, Reflection, Reflection], ...]:
    """Unfold both outer legs, then solve one reflection between the two images."""
    planes, offsets = _planes(mesh)
    normals = planes[:, 0]
    start = planes @ source - offsets
    end = planes @ receiver - offsets
    left, first = _outer_images(mesh, planes, offsets, source, start)
    right, last = _outer_images(mesh, planes, offsets, receiver, end)
    paths = []
    for j in np.flatnonzero(first.any(axis=1) & last.any(axis=1)):
        # The first and last mirrors may be the same. Never allocate a cube of triples.
        i, k = np.flatnonzero(first[j]), np.flatnonzero(last[j])
        i, k = np.repeat(i, len(k)), np.tile(k, len(i))
        s = left[i] @ normals[j] - offsets[j, 0]
        r = right[k] @ normals[j] - offsets[j, 0]
        middle = (r[:, None] * left[i] + s[:, None] * right[k]) / (s + r)[:, None]
        middle -= (2 * s * r / (s + r))[:, None] * normals[j]
        cosine = (s + r) / np.sqrt(np.sum((left[i] - right[k]) ** 2, axis=1) + 4 * s * r)
        valid = (cosine > _MIN_COSINE) & (middle @ planes[j].T - offsets[j] >= -_DISTANCE_M).all(
            axis=1
        )
        if not valid.any():
            continue
        i, k, middle, cosine = i[valid], k[valid], middle[valid], cosine[valid]
        a, ca, va = _outer_hits(planes, offsets, i, left, start[:, 0], middle)
        b, cb, vb = _outer_hits(planes, offsets, k, right, end[:, 0], middle)
        for m in np.flatnonzero(va & vb):
            points = (a[m], middle[m], b[m])
            faces = (i[m], j, k[m])
            x, y, z = (planes @ p - offsets for p in points)
            u = _contact(i[m], x, normals, tags)
            v = _contact(j, y, normals, tags)
            w = _contact(k[m], z, normals, tags)
            if u is None or v is None or w is None:
                continue
            if (
                _clear(start, x, u)
                and _clear(x, y, u | v)
                and _clear(y, z, v | w)
                and _clear(z, end, w)
            ):
                paths.append(
                    tuple(
                        Reflection(tuple(p.tolist()), tags[face], min(1.0, float(c)))
                        for p, face, c in zip(points, faces, (ca[m], cosine[m], cb[m]), strict=True)
                    )
                )
    return tuple(paths)
