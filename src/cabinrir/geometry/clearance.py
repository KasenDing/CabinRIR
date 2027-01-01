"""Nearest and overhead distances to the verified cabin air boundary."""

from dataclasses import dataclass

import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray

from .._arrays import xyz_rows
from .shell import CabinShell, Point
from .spec import CabinSpec
from .verify import verify_shell


@dataclass(frozen=True)
class PointGap:
    """Signed gap in meters, one closest surface point and its material tag."""

    gap_m: float
    closest_m: Point
    tag: str


@dataclass(frozen=True)
class OverheadGap:
    """Vertical distance in meters and the surface tags at the first contact."""

    gap_m: float
    tags: tuple[str, ...]


def _recheck_shell(shell: CabinShell, spec: CabinSpec, c0: float) -> None:
    if not isinstance(shell, CabinShell) or not isinstance(spec, CabinSpec):
        raise ValueError("expected a CabinShell and CabinSpec")
    mesh, tags = shell.mesh, shell.tags
    report = verify_shell(
        mesh,
        tags,
        spec,
        c0=c0,
        seats="seat_fabric" in tags or "seat_leather" in tags,
        occupants="occupant" in tags,
    )
    if report != shell.report:
        raise ValueError("mesh or material areas have changed since shell verification")
    # A rigid translation can preserve every scalar in the verification report.
    env = spec.envelope
    half = env.cabin_width_shoulder / 2
    bounds = [[0, -half, 0], [env.cabin_length, half, env.cabin_height]]
    if not np.allclose(mesh.bounds, bounds, atol=1e-9, rtol=0):
        raise ValueError("mesh bounds disagree with the cabin frame")


def _signed_gap(mesh: trimesh.Trimesh, point: NDArray[np.float64], gap: float) -> float:
    """Classify a point against the complete nonconvex air boundary."""
    if gap <= 1e-9:  # Exclude faces, edges and vertices before computing solid angles.
        return 0.0
    lower, upper = mesh.bounds
    if not np.all((lower < point) & (point < upper)):
        return -gap
    vectors = mesh.triangles - point
    unit = vectors / np.linalg.norm(vectors, axis=2, keepdims=True)
    a, b, c = unit.transpose(1, 0, 2)
    # Signed solid angles sum to -4π inside a closed, inward-wound cavity.
    numerator = np.sum(a * np.cross(b, c), axis=1)
    denominator = 1 + np.sum(a * b + b * c + c * a, axis=1)
    angle = 2 * np.arctan2(numerator, denominator).sum()
    return gap if np.isclose(angle, -4 * np.pi) else -gap


def _closest(mesh: trimesh.Trimesh, point: NDArray[np.float64]) -> tuple[float, Point, int]:
    # One query at a time bounds temporary storage by the mesh size.
    with np.errstate(over="ignore", invalid="ignore"):
        xyz, gaps, faces = trimesh.proximity.closest_point_naive(mesh, point[None, :])
    if not np.isfinite(gaps[0]):
        raise ValueError("expected a finite point-to-mesh distance")
    gap = _signed_gap(mesh, point, float(gaps[0]))
    return gap, tuple(xyz[0].tolist()), int(faces[0])


def inspect_points(
    shell: CabinShell, *, spec: CabinSpec, positions: ArrayLike, c0: float = 343.0
) -> tuple[PointGap, ...]:
    """Inspect nonempty XYZ rows in meters, preserving order and repetitions.

    The signed gap is positive in air, zero within 1e-9 m of the boundary
    and negative outside the air, including within seats and occupants.
    Equidistant surfaces can have different tags. Report one nearest face.
    """
    _recheck_shell(shell, spec, c0)
    results = []
    for point in xyz_rows(positions, "positions"):
        gap, closest, face = _closest(shell.mesh, point)
        results.append(PointGap(gap, closest, shell.tags[face]))
    return tuple(results)


def inspect_overhead(
    shell: CabinShell, *, spec: CabinSpec, positions: ArrayLike, c0: float = 343.0
) -> tuple[OverheadGap | None, ...]:
    """Follow +Z from each XYZ row to the first boundary, in input order.

    A point outside the air or within 1 nm of a surface returns None. At an
    edge or vertex include all tags within 1 nm of the contact, in sorted order.
    """
    points = xyz_rows(positions, "positions")
    nearest = inspect_points(shell, spec=spec, positions=points, c0=c0)
    triangles = shell.mesh.triangles
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    # A vertical face can only be reached along its edge from inside the air.
    # Intersect the other faces first, then include vertical neighbors at ties.
    usable = np.abs(normals[:, 2]) > 1e-12 * np.linalg.norm(normals, axis=1)
    faces = triangles[usable]
    # For a vertex a and normal n, the vertical gap to the plane is
    # dot(a - point, n) / n.z. Only keep contacts within the triangle.
    scaled_normals = normals[usable] / normals[usable, 2, None]
    results: list[OverheadGap | None] = []
    for point, gap in zip(points, nearest, strict=True):
        if gap.gap_m <= 0:
            results.append(None)
            continue
        distances = np.einsum("ij,ij->i", faces[:, 0] - point, scaled_normals)
        hits = np.tile(point, (len(faces), 1))
        hits[:, 2] += distances
        weights = trimesh.triangles.points_to_barycentric(faces, hits)
        above = (distances > 0) & (weights >= -1e-12).all(axis=1)
        if not above.any():
            raise ValueError("could not resolve the surface above an interior point")
        height = float(distances[above].min())
        contact = np.broadcast_to(point + [0, 0, height], (len(triangles), 3))
        closest = trimesh.triangles.closest_point(triangles, contact)
        touched = np.flatnonzero(np.linalg.norm(closest - contact, axis=1) <= 1e-9)
        tags = tuple(sorted({shell.tags[i] for i in touched}))
        if not tags:
            raise ValueError("could not resolve the overhead contact tags")
        results.append(OverheadGap(height, tags))
    return tuple(results)
