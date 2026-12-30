"""Independent FCC half-space calculation for the rigid-floor experiment."""

from __future__ import annotations

import numpy as np


def reflected(
    shape: tuple[int, int, int],
    floor_index: int,
    source_ids: np.ndarray,
    source_weights: np.ndarray,
    receiver_ids: np.ndarray,
    receiver_weights: np.ndarray,
    drive: np.ndarray,
    h: float,
    courant: float,
) -> np.ndarray:
    """Return wall minus air at the two front probes, using checked trilinear stencils."""
    ids = np.vstack((source_ids, receiver_ids))
    xyz = np.array(np.unravel_index(ids, shape))
    depth = xyz[2] - floor_index  # level zero is half a cell above the floor
    if np.any(depth < 0):
        raise ValueError("expected source and probes above the floor")

    # Each update travels at most one index per axis. Keep all periodic images and
    # the return from either artificial depth limit outside the recorded samples.
    dx, dy = xyz[:2, 1:, :, None] - xyz[:2, :1, None, :]
    span = max(np.abs(dx).max(), np.abs(dy).max())
    period = 2 * ((len(drive) + span) // 2 + 1)
    layers = depth.max() + len(drive) // 2 + 1
    q = 2 * np.pi * np.arange(period // 2 + 1) / period
    quadrature = np.full(len(q), 2 / period)
    quadrature[[0, -1]] /= 2

    # The propagator is even in each transverse wavenumber. The trilinear
    # weights factor by axis, so average the cosine of each corner separation.
    pairs = receiver_weights[:, :, None] * source_weights

    def projection(delta: np.ndarray) -> np.ndarray:
        return quadrature * np.einsum("rij,rijk->rk", pairs, np.cos(delta[..., None] * q))

    probes = projection(dx)[:, :, None] * projection(dy)[:, None, :]
    z = np.column_stack((depth.min(axis=1), depth.max(axis=1)))
    weights = np.vstack((source_weights, receiver_weights))
    wz = np.sum(weights[:, None, :] * (depth[:, None, :] == z[:, :, None]), axis=2)

    c = np.cos(q)
    cross = courant**2 * (c[:, None] + c) / 2
    center = 2 + courant**2 * (c[:, None] * c - 3)
    injection = courant**2 / (2 * h) * wz[0, :, None, None]

    def propagate(below: int) -> np.ndarray:
        field = np.zeros((below + layers, len(q), len(q)))
        previous = np.zeros_like(field)
        samples = np.empty((len(receiver_ids), len(drive)))
        for n, x in enumerate(drive):
            samples[:, n] = np.einsum("rzxy,rz,rxy->r", field[below + z[1:]], wz[1:], probes)
            updated = center * field - previous
            updated[1:] += cross * field[:-1]
            updated[:-1] += cross * field[1:]
            if below == 0:
                # Four missing downward links reduce the FCC degree from 12 to 8.
                updated[0] += courant**2 * field[0]
            updated[below + z[0]] += x * injection
            previous, field = field, updated
        return samples

    return propagate(0) - propagate(layers)
