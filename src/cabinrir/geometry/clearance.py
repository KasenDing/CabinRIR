"""Signed distances from candidate points to the verified cabin air boundary."""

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
