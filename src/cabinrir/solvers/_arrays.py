"""Shared numerical inputs for solvers without importing a simulation backend."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def finite_numbers(data: ArrayLike, name: str) -> NDArray[np.float64]:
    values = np.asarray(data)
    # Mixed Python lists silently promote booleans to 0 or 1.
    if not isinstance(data, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(data, dtype=object).flat
    ):
        raise ValueError(f"{name} must contain numbers, not booleans")
    if np.ma.isMaskedArray(data) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return values.astype(np.float64, copy=False)


def xyz_rows(data: ArrayLike, name: str) -> NDArray[np.float64]:
    points = finite_numbers(data, name)
    if points.ndim != 2 or points.shape[1] != 3 or not points.size:
        raise ValueError(f"{name} must be a nonempty array of XYZ triples in meters")
    return points
