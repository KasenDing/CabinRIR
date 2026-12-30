"""Complete cell-centered Neumann expansion for a bipolar point drive in a rigid box."""

from __future__ import annotations

import numpy as np


def _axis(n: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return squared spatial symbols and products of the two point projections."""
    # Coordinates measured in cells from the low wall. Node j lies at j + 1/2.
    if not np.all((0.5 <= points) & (points <= n - 0.5)):
        raise ValueError("both interpolation stencils must lie in the box")
    x = points - 0.5
    j = np.minimum(np.floor(x).astype(int), n - 2)
    w = x - j
    k = np.pi * np.arange(n)[:, None] / n
    phi = (1 - w) * np.cos(k * (j + 0.5)) + w * np.cos(k * (j + 1.5))
    product = phi.prod(axis=1) * (2 / n)
    product[0] *= 0.5  # The constant cosine has twice the squared norm.
    return np.sin(k[:, 0] / 2) ** 2, product


def bipolar_response(
    cells: np.ndarray,
    points_cells: np.ndarray,
    h: float,
    courant: float,
    samples: int,
    cutoff_rad: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Predict full and truncated traces. Cutoff is in radians per native sample."""
    if cells.shape != (3,) or cells.dtype.kind not in "iu" or np.any(cells < 2):
        raise ValueError("expected three cell counts of at least two")
    if points_cells.shape != (2, 3) or points_cells.dtype.kind not in "fiu":
        raise ValueError("expected two real XYZ points in cell units")
    if not (0 < h < np.inf and 0 < courant <= 1 / np.sqrt(3) and 0 < cutoff_rad <= np.pi):
        raise ValueError("invalid spacing, Cartesian Courant number or cutoff")
    if type(samples) is not int or samples < 3:
        raise ValueError("need at least three samples for the bipolar drive")

    terms = [_axis(n, x) for n, x in zip(cells, points_cells.T, strict=True)]
    symbols, products = zip(*terms, strict=True)
    symbol = sum(np.ix_(*symbols))
    theta = 2 * np.arcsin(courant * np.sqrt(symbol.ravel()))
    x, y, z = np.ix_(*products)
    # Two opposite updates one tick apart. At theta=0 the result is a step.
    amplitude = (courant**2 / h) * (x * y * z).ravel() / np.cos(theta / 2)
    keep = theta <= cutoff_rad
    traces = np.zeros((samples, 2))
    weights = np.column_stack([amplitude, amplitude * keep])
    # Evaluate in blocks to avoid a samples × volume allocation.
    for first in range(1, samples, 32):
        n = np.arange(first, min(first + 32, samples))
        traces[n] = np.cos(np.outer(n - 0.5, theta)) @ weights
    return traces[:, 0], traces[:, 1], int(keep.sum())


def relative_error(reference: np.ndarray, actual: np.ndarray) -> float:
    """Compare a whole window without alignment or normalization of either signal."""
    if reference.ndim != 1 or actual.shape != reference.shape:
        raise ValueError("expected matching records")
    scale = np.linalg.norm(reference)
    if not 0 < scale < np.inf or not np.isfinite(actual).all():
        raise ValueError("expected finite samples and a nonzero reference")
    return float(np.linalg.norm(actual - reference) / scale)


def check_trace(prediction: np.ndarray, measured: np.ndarray) -> float:
    error = relative_error(prediction, measured)
    if error > 1e-10:
        raise ValueError("microphone trace disagrees with the discrete modal sum")
    return error


def window_error(full: np.ndarray, truncated: np.ndarray, dt: float, duration_s: float) -> float:
    """Complex pressure difference on a fixed 40–400 Hz grid, both endpoints included."""
    if not 0 < dt < 1 / 800 or not dt < duration_s <= full.size * dt:
        raise ValueError("insufficient time or frequency coverage")
    if full.ndim != 1 or truncated.shape != full.shape:
        raise ValueError("expected matching records")
    time = np.arange(full.size) * dt
    select = time < duration_s
    kernel = np.exp(-2j * np.pi * np.outer(time[select], np.arange(40, 401, 10)))
    return relative_error(full[select] @ kernel, truncated[select] @ kernel)
