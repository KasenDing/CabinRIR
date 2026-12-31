"""Direct sound under bounded changes to source and receiver positions."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._arrays import finite_numbers
from ._specular import _DISTANCE_M, _clear, _planes

if TYPE_CHECKING:
    from ..geometry import CabinSpec
    from ..geometry.shell import CabinShell


@dataclass(frozen=True, eq=False)
class DirectVisibility:
    """Nominal line of sight and a sufficient stability check, both [source, receiver]."""

    visible: NDArray[np.bool_]
    stable: NDArray[np.bool_]


def _radii(values: ArrayLike, count: int, name: str) -> NDArray[np.float64]:
    radii = finite_numbers(values, name)
    if radii.shape != (count,) or (radii < 0).any():
        raise ValueError(f"{name} must give one nonnegative radius in meters per point")
    return radii


def _stable(
    a: NDArray[np.float64], b: NDArray[np.float64], ra: float, rb: float, visible: bool
) -> bool:
    """Check a segment from its signed endpoint distances to the triangle half-spaces."""
    if ra == rb == 0:
        return True
    # Unit normals bound each change by the radius. Keep an extra tolerance
    # for rounding near the nominal contact threshold when points move.
    start, end = a + ra + _DISTANCE_M, b + rb + _DISTANCE_M
    if visible:
        return _clear(start, end)
    # A clear expanded segment already covers the endpoint balls. For a
    # blocked segment, check that neither ball can touch the mesh.
    if not _clear(start, start) or not _clear(end, end):
        return False

    # A triangle can force a crossing if the endpoint balls straddle its plane.
    da, db = a[:, 0], b[:, 0]
    u, v = np.abs(da), np.abs(db)
    faces = (np.signbit(da) != np.signbit(db)) & (u > ra + _DISTANCE_M) & (v > rb + _DISTANCE_M)
    if not faces.any():
        return False
    u, v = u[faces, None], v[faces, None]
    left = a[faces, 2:] - ra - _DISTANCE_M
    right = b[faces, 2:] - rb - _DISTANCE_M

    # Possible crossing fractions range from (u-ra)/(u-ra+v+rb) to
    # (u+ra)/(u+ra+v-rb). Each lower edge margin is affine in the fraction.
    # Evaluate both extremes after multiplying by the positive denominators.
    first = (v + rb) * left + (u - ra) * right
    last = (v - rb) * left + (u + ra) * right
    return bool(((first > 0) & (last > 0)).all(axis=1).any())


def direct_visibility(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    source_radii_m: ArrayLike,
    receiver_radii_m: ArrayLike,
    c0: float = 343.0,
) -> DirectVisibility:
    """Check direct visibility for independent endpoint balls in a fixed cabin.

    Give one nonnegative displacement radius per XYZ row. A true stable entry
    means both points stay distinct and in air, and their direct visibility
    cannot change within the given radii. False is inconclusive.
    """
    from ._cavity import verify_points

    sources, receivers = verify_points(shell, spec, source_positions, receiver_positions, c0)
    rs = _radii(source_radii_m, len(sources), "source_radii_m")
    rr = _radii(receiver_radii_m, len(receivers), "receiver_radii_m")
    planes, offsets = _planes(shell.mesh)
    visible = np.empty((len(sources), len(receivers)), dtype=bool)
    stable = np.zeros_like(visible)
    for i, source in enumerate(sources):
        a = planes @ source - offsets
        for j, receiver in enumerate(receivers):
            b = planes @ receiver - offsets
            visible[i, j] = _clear(a, b)
            reach = float(rs[i]) + float(rr[j])
            if reach > 0 and dist(source, receiver) <= reach + _DISTANCE_M:
                continue
            stable[i, j] = _stable(a, b, rs[i], rr[j], visible[i, j])
    visible.flags.writeable = stable.flags.writeable = False
    return DirectVisibility(visible, stable)
