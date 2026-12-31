"""Finite Cartesian wave records for rigid planes parallel to a coordinate axis."""

from __future__ import annotations

import numpy as np

COURANT = 0.999 / np.sqrt(3)


def _moments(a: np.ndarray, b: np.ndarray, distance: np.ndarray | None, steps: int) -> np.ndarray:
    """Project T_k(I + L/4) between two bilinear stencils on the cross-section."""
    # A walk of length k through node i needs |i-a| + |i-b| <= k per axis.
    # Include both corners on each side and one extra cell beyond the longest walk.
    lo = (np.floor(a).astype(int) + np.floor(b).astype(int) - steps) // 2 - 1
    shape = (steps + 5, steps + 5)
    field = np.zeros(shape)
    offsets = np.indices((2, 2)).reshape(2, -1).T

    def stencil(p: np.ndarray) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
        corners = np.floor(p).astype(int) + offsets
        return tuple((corners - lo).T), np.prod(1 - abs(p - corners), axis=1)

    src, sw = stencil(a)
    recv, rw = stencil(b)
    field[src] = sw
    if distance is not None:
        # The first two coefficients give the normal, the third the signed
        # distance of the grid origin from the plane, in cells.
        i, j = np.ogrid[: shape[0], : shape[1]]
        d = (i + lo[0]) * distance[0] + (j + lo[1]) * distance[1] + distance[2]
        if np.min(abs(d)) < 1e-9 or np.any(d[src] < 0) or np.any(d[recv] < 0):
            raise ValueError("ambiguous plane or interpolation corners outside the air")
        blocked = [np.nonzero(np.diff(d > 0, axis=axis)) for axis in (0, 1)]

    previous = np.zeros_like(field)
    result = np.empty(steps)
    for k in range(steps):
        result[k] = rw @ field[recv]
        # A blocked link contributes zero flux in both directions.
        x, y = np.diff(field, axis=0), np.diff(field, axis=1)
        if distance is not None:
            x[blocked[0]] = 0
            y[blocked[1]] = 0
        lap = np.zeros_like(field)
        lap[:-1] += x
        lap[1:] -= x
        lap[:, :-1] += y
        lap[:, 1:] -= y
        updated = 2 * field + 0.5 * lap - previous
        if k == 0:
            updated *= 0.5  # T_1(B) = B
        previous, field = field, updated
    return result


def _axial_weights(s: float, r: float, q: np.ndarray) -> np.ndarray:
    """Average cos(q times corner separation) for the invariant axis."""
    a, b = np.floor([s, r])
    x = 1 + (s - a) * np.expm1(1j * q)
    y = 1 + (r - b) * np.expm1(1j * q)
    return (np.exp(1j * (b - a) * q) * y * x.conj()).real / len(q)


def _propagate(drive: np.ndarray, h: float, q: np.ndarray, axial: np.ndarray) -> np.ndarray:
    """Sample the wave polynomial before each update and verify modal work."""
    steps = len(drive)
    theta = np.pi * (np.arange(steps) + 0.5) / steps
    coefficient = 2 + COURANT**2 * (4 * np.cos(theta[:, None]) + 2 * np.cos(q) - 6)
    u = np.zeros_like(coefficient)
    previous = np.zeros_like(u)
    work = np.zeros_like(u)
    traces = np.empty((steps, steps))
    for k, sample in enumerate(drive):
        traces[k] = np.einsum("ij,j->i", u, axial)
        load = COURANT**2 * sample / h
        updated = coefficient * u - previous + load
        if load:
            work += (updated - previous) * load
        previous, u = u, updated
    energy = u**2 + previous**2 - coefficient * u * previous
    if not (work.max() > 0 and abs(energy - work).max() < 1e-9 * work.max()):
        raise ValueError("modal energy imbalance")

    # Interpolate the degree < steps polynomial at the Chebyshev roots.
    basis = 2 / steps * np.cos(theta[:, None] * np.arange(steps))
    basis[:, 0] *= 0.5
    return traces @ basis


def _section(
    source: np.ndarray,
    receiver: np.ndarray,
    origin: np.ndarray,
    h: float,
    drive: np.ndarray,
    axis: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce one invariant axis, returning transverse positions and the wave polynomial."""
    if (
        any(v.shape != (3,) or not np.isfinite(v).all() for v in (source, receiver, origin))
        or not np.isfinite(h)
        or h <= 0
        or drive.ndim != 1
        or not drive.size
        or not np.isfinite(drive).all()
    ):
        raise ValueError("invalid Cartesian wave experiment")
    cross = np.arange(3) != axis
    s, r = (source - origin) / h, (receiver - origin) / h
    span = np.abs(np.floor(r) - np.floor(s)).astype(int) + 1
    steps = len(drive)
    if span.max() >= steps:
        raise ValueError("record too short for the corner separation")
    # Each temporal step contributes at most one extra axial Fourier order.
    count = (steps + span[axis]) // 2 + 1
    q = np.pi * (np.arange(count) + 0.5) / count
    mapping = _propagate(drive, h, q, _axial_weights(s[axis], r[axis], q))
    return s[cross], r[cross], mapping


def free_record(
    source: np.ndarray, receiver: np.ndarray, origin: np.ndarray, h: float, drive: np.ndarray
) -> np.ndarray:
    """Sample an unbounded path. The axial direction is arbitrary in free air."""
    a, b, mapping = _section(source, receiver, origin, h, drive, 0)
    return mapping @ _moments(a, b, None, len(drive))


def records(
    source: np.ndarray,
    receiver: np.ndarray,
    origin: np.ndarray,
    h: float,
    point: np.ndarray,
    normal: np.ndarray,
    drive: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unbounded air and rigid records on the same Cartesian lattice."""
    if (
        point.shape != (3,)
        or not np.isfinite(point).all()
        or normal.shape != (3,)
        or not np.isclose(normal @ normal, 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("expected a plane point and a unit normal")
    axis = int(np.argmin(abs(normal)))
    if abs(normal[axis]) > 1e-14:
        raise ValueError("plane must be parallel to a coordinate axis")
    cross = np.arange(3) != axis
    a, b, mapping = _section(source, receiver, origin, h, drive, axis)
    plane = np.r_[normal[cross], (origin - point)[cross] @ normal[cross] / h]
    air = _moments(a, b, None, len(drive))
    rigid = _moments(a, b, plane, len(drive))
    return mapping @ air, mapping @ rigid
