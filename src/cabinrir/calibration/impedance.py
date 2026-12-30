"""Calibrate a passive, continuous surface from a normal-incidence impedance sweep."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..materials import Air, PassiveImpedance
from ..materials._fit import fit_branches
from ..materials.library import _frequency_grid
from ..materials.models import _positive


@dataclass(frozen=True)
class ImpedanceFit:
    """Surface model and maximum absolute errors in complex pressure reflection."""

    model: PassiveImpedance
    fit_error: float
    validation_error: float


def fit_impedance(
    frequencies_hz: ArrayLike,
    impedance: ArrayLike,
    *,
    air: Air,
    max_reflection_error: float,
    max_branches: int = 8,
) -> ImpedanceFit:
    """Fit a single continuous sweep of specific impedance (Pa·s/m, exp(+jωt)).

    Supply increasing frequencies and pressure divided by velocity into the material.
    Reserve odd interior indices for validation. Both endpoints enter the fit.
    The caller must establish the usable measurement band and mounting conditions.
    """
    if not isinstance(air, Air):
        raise ValueError("air must be an Air instance")
    z0 = _positive("air.z0", air.z0)
    budget = _positive("max_reflection_error", max_reflection_error)
    if type(max_branches) is not int or not 1 <= max_branches <= 12:
        raise ValueError("max_branches must be an integer from 1 to 12")
    f = _frequency_grid(frequencies_hz)
    if len(f) < 3 or not np.all(np.diff(f) > 0):
        raise ValueError("expected at least three strictly increasing frequencies")
    if not isinstance(impedance, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(impedance, dtype=object).flat
    ):
        raise ValueError("impedance must exclude booleans")
    values = np.asarray(impedance)
    if np.ma.isMaskedArray(impedance) or values.dtype.kind != "c" or values.shape != f.shape:
        raise ValueError("expected one complex impedance per frequency")
    z = values.astype(np.complex128, copy=False)
    if not np.all(np.isfinite(z) & (z.real > 0)):
        raise ValueError("impedance must be finite with positive resistance")

    train = np.ones(len(f), dtype=bool)
    train[1:-1:2] = False
    band = (float(f[0]), float(f[-1]))
    samples = z[train]
    if samples[0].imag == 0 and np.all(samples == samples[0]):
        rows = ((0.0, float(samples[0].real), 0.0),)
    else:
        # Each complex observation supplies two real constraints for three unknowns per branch.
        limit = min(max_branches, 2 * len(samples) // 3)
        centers = 2 * np.pi * np.geomspace(f[0] / 4, 3 * f[-1], 40)
        normalized = fit_branches(2j * np.pi * f[train], z0 / samples, centers, limit)
        rows = tuple(tuple(row) for row in (normalized * z0).tolist())
    model = PassiveImpedance(branches=rows, frequency_range_hz=band)
    prediction = model.surface_impedance(f)
    errors = np.abs((prediction - z0) / (prediction + z0) - (z - z0) / (z + z0))
    if not np.all(errors <= budget):
        i = int(np.argmax(errors))
        subset = "fit" if train[i] else "validation"
        raise ValueError(
            f"{subset} reflection error {errors[i]:g} at {f[i]:g} Hz exceeds {budget:g}"
        )
    return ImpedanceFit(model, float(errors[train].max()), float(errors[~train].max()))
