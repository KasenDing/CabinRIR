"""Physical area of exposed triangles inside a closed cabin-frame box."""

from math import fsum

import numpy as np
from numpy.typing import NDArray

from .clearance import _recheck_shell
from .shell import CabinShell, Point
from .spec import CabinSpec


def _clipped_area(triangle: NDArray[np.float64], lower: Point, upper: Point) -> float:
    """Clip a convex polygon against each plane, retaining the original 3D slope."""
    polygon = list(triangle)
    for axis in range(3):
        for bound, sign in ((lower[axis], 1), (upper[axis], -1)):
            kept = []
            previous = polygon[-1]
            for current in polygon:
                a = sign * (previous[axis] - bound)
                b = sign * (current[axis] - bound)
                # Endpoints on the plane already enter as original vertices.
                if a < 0 < b or b < 0 < a:
                    cut = previous + (a / (a - b)) * (current - previous)
                    cut[axis] = bound
                    kept.append(cut)
                if b >= 0:
                    kept.append(current)
                previous = current
            if len(kept) < 3:
                return 0.0
            polygon = kept
    # A triangle fan about the first vertex stays in the original face.
    edges = np.asarray(polygon[1:]) - polygon[0]
    return 0.5 * float(np.linalg.norm(np.cross(edges[:-1], edges[1:]).sum(axis=0)))


def patch_area_m2(
    shell: CabinShell, spec: CabinSpec, tag: str, lower: Point, upper: Point, c0: float
) -> float:
    """Use the validated patch bounds and recheck the geometric surface tags."""
    _recheck_shell(shell, spec, c0)
    exposed = shell.report.area_by_tag_m2.get(tag, 0.0)
    if not exposed:
        return 0.0
    faces = np.asarray(shell.tags) == tag
    triangles = shell.mesh.triangles[faces]
    inside = ((triangles >= lower) & (triangles <= upper)).all(axis=(1, 2))
    if inside.all():
        return exposed
    overlap = ((triangles.max(axis=1) >= lower) & (triangles.min(axis=1) <= upper)).all(axis=1)
    whole = fsum(shell.mesh.area_faces[faces][inside])
    partial = fsum(_clipped_area(t, lower, upper) for t in triangles[overlap & ~inside])
    # The verification report can sum the same faces in a different order.
    return min(exposed, whole + partial)
