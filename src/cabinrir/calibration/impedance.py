"""Calibrate a passive, continuous surface from a normal-incidence impedance sweep."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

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


def _unresolved_resonance(
    omega: NDArray[np.float64], normalized: NDArray[np.float64], budget: float
) -> float | None:
    """Return the first influential in-band peak missed by the training grid, in Hz."""
    m, r, k = normalized.T
    for i, (mass, resistance, stiffness) in enumerate(normalized):
        if mass == 0 or stiffness == 0:
            continue
        inertial, elastic = mass * omega, stiffness / omega
        reactance = inertial - elastic
        rounding = 4 * np.finfo(float).eps * (inertial + elastic)
        # X increases through zero at the center. Include peaks on either band edge.
        if reactance[0] > rounding[0] or reactance[-1] < -rounding[-1]:
            continue
        # A sample at the peak alone says nothing about the width. Require two
        # distinct training frequencies bracketing zero within |X| <= R.
        inside = np.flatnonzero(np.abs(reactance) <= resistance + rounding)
        if (
            inside.size >= 2
            and reactance[inside[0]] <= rounding[inside[0]]
            and reactance[inside[-1]] >= -rounding[inside[-1]]
        ):
            continue

        center = np.sqrt(stiffness / mass)
        # At resonance this branch adds 1/R to the other normalized admittances.
        # Difference of (1-Y)/(1+Y) with and without it, avoiding cancellation.
        y = 1 / (r + 1j * (center * m - k / center))
        y[i] = 0
        other = 1 + y.sum()
        if 2 / (abs(other) * abs(1 + resistance * other)) > budget:
            return float(center / (2 * np.pi))
    return None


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
    Retry with fewer branches if the training grid misses either side of an influential peak.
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
        omega = 2 * np.pi * f[train]
        while True:
            normalized = fit_branches(1j * omega, z0 / samples, centers, limit)
            missed = _unresolved_resonance(omega, normalized, budget)
            if missed is None:
                break
            # NNLS can leave fewer active branches than the requested limit.
            limit = len(normalized) - 1
            if limit == 0:
                raise ValueError(
                    f"unresolved resonance at {missed:g} Hz: need two training frequencies "
                    "bracketing the peak in the half-power band. "
                    f"Reflection change exceeds {budget:g}. "
                    "Supply a denser sweep near this frequency."
                )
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
