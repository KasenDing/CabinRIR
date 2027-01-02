"""Causal monopole reflection at a plane of constant, real normal admittance."""

from __future__ import annotations

import numpy as np
from archive import check_free_field as free

from cabinrir.solvers import _pffdtd_cpu as cpu

ADMITTANCE = 0.5  # rho0 c0 / Z, a synthetic dimensionless constant


def image_response(
    t: np.ndarray,
    horizontal_m: float,
    height_sum_m: float,
    admittance: float,
    *,
    order: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the half-space reflection and its plane-wave term on the drive clock."""
    a, h, beta = horizontal_m, height_sum_m, admittance
    if not np.isfinite([a, h, beta]).all() or a < 0 or h <= 0 or beta < 0:
        raise ValueError("expected nonnegative offset and admittance and positive height sum")
    r = np.hypot(a, h)
    mu = h / r
    scale = 1 / (4 * np.pi * free.gaussian(t).sum())
    arrival = t - r / cpu.C0
    plane = scale / r * (mu - beta) / (mu + beta) * free.gaussian(arrival)

    # Integrate over emission time. The finite-distance correction continues
    # after the last sample of the plane wave. See docs/specs/wave_grid.md.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = 0.5 * np.clip(arrival, 0, free.SUPPORT_S)
    emitted = half[:, None] * (1 + nodes)
    shifted = cpu.C0 * (t[:, None] - emitted) + beta * h
    # Before arrival the integral has zero length and the kernel is unused.
    shifted = np.maximum(shifted, r + beta * h)
    kernel = shifted / (shifted**2 - (1 - beta**2) * a**2) ** 1.5
    correction = 2 * beta * cpu.C0 * scale * half * ((free.gaussian(emitted) * kernel) @ weights)
    return plane + correction, plane


def errors(
    t: np.ndarray, source: np.ndarray, receivers: np.ndarray, observed: np.ndarray
) -> np.ndarray:
    """Compare complex pressures in units of the unobstructed image pressure."""
    offset = np.linalg.norm(receivers[:, :2] - source[:2], axis=1)
    height = receivers[:, 2] + source[2]
    distances = np.hypot(offset, height)
    reference, plane = np.stack(
        [image_response(t, a, h, ADMITTANCE) for a, h in zip(offset, height, strict=True)],
        axis=1,
    )
    drive = free.pulse(t)
    wave, tail = free.transfer(t, drive, observed - reference, distances)
    ray, _ = free.transfer(t, drive, plane - reference, distances)
    result = np.column_stack([np.max(abs(wave), axis=1), np.max(abs(ray), axis=1), tail])
    if not np.isfinite(result).all():
        raise ValueError("nonfinite resistive comparison")
    return result
