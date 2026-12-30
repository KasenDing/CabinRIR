"""Shared verification of a generated cabin and point pairs before tracing."""

import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray

from ..geometry import CabinSpec
from ..geometry.shell import CabinShell
from ..geometry.verify import verify_shell
from ._arrays import xyz_rows


def _inside(mesh: trimesh.Trimesh, point: NDArray[np.float64]) -> bool:
    """Check a point in the nonconvex air volume without an optional spatial index."""
    lower, upper = mesh.bounds
    if not np.all((lower < point) & (point < upper)):
        return False
    _, gap, _ = trimesh.proximity.closest_point_naive(mesh, point[None, :])
    if gap[0] <= 1e-9:  # Exclude points on faces and edges before computing solid angles.
        return False
    vectors = mesh.triangles - point
    unit = vectors / np.linalg.norm(vectors, axis=2, keepdims=True)
    a, b, c = unit.transpose(1, 0, 2)
    # Signed solid angles sum to -4π inside a closed, inward-wound cavity.
    numerator = np.sum(a * np.cross(b, c), axis=1)
    denominator = 1 + np.sum(a * b + b * c + c * a, axis=1)
    angle = 2 * np.arctan2(numerator, denominator).sum()
    return bool(np.isclose(angle, -4 * np.pi))


def verify_points(
    shell: CabinShell,
    spec: CabinSpec,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    c0: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Recheck the tagged air volume and return distinct sets of in-air points."""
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

    sources = xyz_rows(source_positions, "source_positions")
    receivers = xyz_rows(receiver_positions, "receiver_positions")
    for name, points in (("source", sources), ("receiver", receivers)):
        for index, point in enumerate(points):
            if not _inside(mesh, point):
                raise ValueError(f"{name} {index} must lie strictly inside the cabin air volume")
    if set(map(tuple, sources)).intersection(map(tuple, receivers)):
        raise ValueError("source and receiver positions must not coincide")

    return sources, receivers
