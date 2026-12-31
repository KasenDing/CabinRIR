"""Closed shoebox and an independent check of the isolated floor return."""

from itertools import product
from typing import Any

import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu

A = 1.3728  # half-width and ceiling height in meters


def room_data(*, resistive: bool = False) -> dict[str, Any]:
    """Build an inward rigid box with an optional one-sided resistive floor."""
    rigid = {
        "pts": [list(p) for p in product((-A, A), (-A, A), (0.0, A))],
        "tris": [
            [0, 3, 1],
            [0, 1, 4],
            [2, 3, 0],
            [0, 4, 2],
            [3, 7, 1],
            [4, 1, 5],
            [1, 7, 5],
            [2, 7, 3],
            [2, 4, 6],
            [6, 7, 2],
            [4, 5, 6],
            [6, 5, 7],
        ],
        "color": [190, 190, 190],
        "sides": [0] * 12,
    }
    materials = {"_RIGID": rigid}
    if resistive:
        # The vertex list alternates floor and ceiling. Give the floor local indices.
        bottom = [tri for tri in rigid["tris"] if all(i % 2 == 0 for i in tri)]
        rigid["tris"] = [tri for tri in rigid["tris"] if tri not in bottom]
        rigid["sides"] = [0] * len(rigid["tris"])
        materials["floor"] = {
            "pts": rigid["pts"][::2],
            "tris": [[i // 2 for i in tri] for tri in bottom],
            "color": [160, 120, 80],
            "sides": [2] * len(bottom),
        }
    return {
        "mats_hash": materials,
        "sources": [{"xyz": [0, 0, 0.12]}],
        "receivers": [{"xyz": [0, 0, 0.21]}, {"xyz": [0.16, 0, 0.13]}],
    }


def check_floor(
    grid: Any,
    scene: Any,
    com: Any,
    steps: int,
    fcc: bool,
    *,
    resistive: bool = False,
    midpoint_m: float = 0.0,
) -> int:
    """Verify every link that can affect a monitor, returning the first Z index above zero."""
    # Match the CPU stencil column order independently of the voxelizer.
    x, y, z = np.eye(3, dtype=int)
    pairs = (x + y, y + z, x + z, x - y, y - z, x - z) if fcc else (x, y, z)
    directions = np.array([v for pair in pairs for v in (pair, -pair)])
    if not np.array_equal(scene.VV, directions):
        raise ValueError("unexpected stencil directions")
    if scene.mat_bn.shape != scene.bn_ixyz.shape or scene.saf_bn.shape != scene.bn_ixyz.shape:
        raise ValueError("expected one material and area factor per boundary node")
    if not resistive and np.any(scene.mat_bn != -1):
        raise ValueError("expected only rigid boundary nodes")
    shape = tuple(grid.Nxyz)
    cpu.check_links(shape, scene.bn_ixyz, scene.adj_bn, directions)

    # In each axis a path through i must satisfy |i-s| + |i-r| <= steps.
    # Round outward and include all interpolation corners, even those with zero weight.
    if com.in_ixyz.shape != (8,) or com.out_ixyz.shape != (4, 8) or steps <= 0:
        raise ValueError("expected one source, two receivers and two mirror probes")
    source = np.array(np.unravel_index(com.in_ixyz, shape))
    probes = np.array(np.unravel_index(com.out_ixyz.ravel(), shape))
    lo = (source.min(axis=1) + probes.min(axis=1) - steps) // 2
    hi = (source.max(axis=1) + probes.max(axis=1) + steps + 1) // 2
    # Include a one-link halo for neighbors used in a boundary update.
    for lower, upper, axis in zip(lo, hi, (grid.xv, grid.yv, grid.zv), strict=True):
        if lower < 3 or upper >= len(axis) - 3 or not -A < axis[lower - 1] < axis[upper + 1] < A:
            raise ValueError("a non-floor boundary could affect the record")

    if midpoint_m and (resistive or fcc):
        raise ValueError("shifted midpoint requires a rigid Cartesian floor")
    if not abs(midpoint_m) < grid.h / 2:
        raise ValueError("expected the physical floor strictly between two layers")
    k = int(np.searchsorted(grid.zv, 0.0))
    if (
        not lo[2] < k <= hi[2]
        or not grid.zv[k - 1] < 0 < grid.zv[k]
        or not np.allclose(
            grid.zv[k - 1 : k + 1],
            [midpoint_m - grid.h / 2, midpoint_m + grid.h / 2],
            atol=1e-12,
            rtol=0,
        )
    ):
        raise ValueError("expected the specified half-cell midpoint inside the checked region")
    front, shadow = np.split(probes[2], 2)
    if min(source[2].min(), front.min()) < k or shadow.max() >= k:
        raise ValueError("unexpected side of the floor for a point stencil")
    xyz = np.column_stack(np.unravel_index(scene.bn_ixyz, shape))
    inside = ((lo <= xyz) & (xyz <= hi)).all(axis=1)
    nodes = xyz[inside]
    # Across the two layers, FCC has one even-parity node per XY column.
    expected = np.prod(hi[:2] - lo[:2] + 1) * (1 if fcc else 2)
    layer = nodes[:, 2, None]
    if (
        len(nodes) != expected
        or (fcc and np.any(nodes.sum(axis=1) % 2))
        or not np.all((layer == k - 1) | (layer == k))
    ):
        raise ValueError("incomplete or unexpected floor nodes")
    same_side = (layer >= k) == (layer + directions[:, 2] >= k)
    if not np.array_equal(scene.adj_bn[inside], same_side):
        raise ValueError("only floor-crossing links must be blocked")
    if resistive:
        if not np.all((scene.mat_bn == -1) | ((scene.mat_bn == 0) & (xyz[:, 2] == k))):
            raise ValueError("only the upper floor layer can have material 0")
        if not np.all(scene.mat_bn[inside] == np.where(nodes[:, 2] == k, 0, -1)):
            raise ValueError("incorrect floor material")
    # Each crossing projects onto the floor normal. FCC has four diagonal crossings.
    factor = 4 / np.sqrt(2) if fcc else 1.0
    if not np.allclose(scene.saf_bn[inside], factor, atol=1e-12, rtol=0):
        raise ValueError("incorrect floor area factor")
    return k
