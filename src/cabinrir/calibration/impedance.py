"""Calibrate a passive, continuous surface from a normal-incidence impedance sweep."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..materials import Air, PassiveImpedance
from ..materials._fit import fit_branches
from ..materials._reflection import angular_peak, reflection_errors
from ..materials.library import _frequency_grid
from ..materials.models import _positive


@dataclass(frozen=True)
class ImpedanceFit:
    """Peak absolute complex reflection errors over the selected incidence range."""

    model: PassiveImpedance
    fit_error: float
    validation_error: float
    all_angles: bool = False


def _unresolved_resonance(
    omega: NDArray[np.float64],
    normalized: NDArray[np.float64],
    budget: float,
    *,
    all_angles: bool = False,
) -> float | None:
    """Return the in-band peak of the first unresolved influential branch, in Hz."""
    m, r, k = normalized.T
    for i, (mass, resistance, stiffness) in enumerate(normalized):
        if mass == 0 or stiffness == 0:
            continue
        inertial, elastic = mass * omega, stiffness / omega
        reactance = inertial - elastic
        rounding = 4 * np.finfo(float).eps * (inertial + elastic)
        inside = np.flatnonzero(np.abs(reactance) <= resistance + rounding)
        # X increases through zero. For a center outside the sweep the largest
        # in-band admittance is at the nearer edge, always a training point.
        if reactance[0] > rounding[0] or reactance[-1] < -rounding[-1]:
            if inside.size != 1:  # No overlap, or at least two samples on the tail.
                continue
            edge = inside[0]
            peak = omega[edge]
            branch = resistance + 1j * reactance[edge]
        elif (
            inside.size >= 2
            and reactance[inside[0]] <= rounding[inside[0]]
            and reactance[inside[-1]] >= -rounding[inside[-1]]
        ):
            continue
        else:
            peak = np.sqrt(stiffness / mass)
            branch = resistance

        # Compare reflection with and without this branch at the same frequency.
        y = 1 / (r + 1j * (peak * m - k / peak))
        y[i] = 0
        remaining = y.sum()
        if not all_angles:
            # Algebraic difference at normal incidence avoids cancellation.
            other = 1 + remaining
            change = 2 / (abs(other) * abs(1 + branch * other))
        elif remaining == 0:
            # Without the last branch the wall is rigid. At grazing, the
            # reflection tends to -1 with the branch and stays +1 without it.
            change = 2.0
        else:
            without = np.array([remaining])
            errors, _ = angular_peak(without, without + 1 / branch)
            change = errors[0]
        if change > budget:
            return float(peak / (2 * np.pi))
    return None


def _is_resistor(samples: NDArray[np.complex128], z0: float, resistance: float) -> bool:
    """Distinguish arithmetic noise on a resistance from a resolved frequency response."""
    eps = np.finfo(float).eps
    deviation = np.abs(samples - resistance)
    if np.all(deviation <= 8 * eps * resistance):
        return True
    # A lossless air path rotates R, but its removal can amplify roundoff
    # in Z near a rigid or soft termination. Check the unit-scale reflection
    # too. Require half the significant digits of Z to agree even if R
    # rounds to ±1, where reflection alone cannot resolve resistance.
    if np.any(deviation > np.sqrt(eps) * resistance):
        return False
    reflection = (samples - z0) / (samples + z0)
    target = (resistance - z0) / (resistance + z0)
    return bool(np.all(np.abs(reflection - target) <= 64 * eps))


def _fit_training(
    f: NDArray[np.float64],
    samples: NDArray[np.complex128],
    z0: float,
    budget: float,
    max_branches: int,
    *,
    all_angles: bool,
) -> PassiveImpedance:
    """Select a supported candidate without access to withheld rows or repeats."""
    band = (float(f[0]), float(f[-1]))
    # Keep the original observations for both error checks after model selection.
    resistance = float(samples[0].real)
    if _is_resistor(samples, z0, resistance):
        return PassiveImpedance(branches=((0.0, resistance, 0.0),), frequency_range_hz=band)

    # Two real constraints per observation, three unknowns per branch.
    capacity = min(max_branches, 2 * len(samples) // 3)
    centers = 2 * np.pi * np.geomspace(f[0] / 4, 3 * f[-1], 40)
    omega = 2 * np.pi * f
    objectives = (False, True) if all_angles else (False,)
    for angular in objectives:
        # Finish the normal resonance checks, including any order reduction,
        # before deciding whether a different objective is needed.
        limit = capacity
        while True:
            normalized = fit_branches(1j * omega, z0 / samples, centers, limit, angular=angular)
            missed = _unresolved_resonance(omega, normalized, budget, all_angles=angular)
            if missed is None or len(normalized) == 1:
                break
            # NNLS can leave fewer active branches than the requested limit.
            limit = len(normalized) - 1
        if missed is not None:
            if all_angles and not angular:
                continue
            raise ValueError(
                f"unresolved resonance at {missed:g} Hz: need two training frequencies "
                "in the half-power interval, bracketing the center if in band. "
                f"Reflection change exceeds {budget:g}. "
                "Supply a denser sweep near this frequency."
            )
        rows = tuple(tuple(row) for row in (normalized * z0).tolist())
        model = PassiveImpedance(branches=rows, frequency_range_hz=band)
        if all_angles and not angular:
            if _unresolved_resonance(omega, normalized, budget, all_angles=True) is not None:
                continue
            errors, _ = reflection_errors(samples, model.surface_impedance(f), z0, all_angles=True)
            if np.any(errors > budget):
                continue
        break
    return model


def fit_impedance(
    frequencies_hz: ArrayLike,
    impedance: ArrayLike,
    *,
    air: Air,
    max_reflection_error: float,
    max_branches: int = 8,
    all_angles: bool = False,
) -> ImpedanceFit:
    """Fit a single continuous sweep of specific impedance (Pa·s/m, exp(+jωt)).

    Supply increasing frequencies and pressure divided by velocity into the material.
    Reserve odd interior indices for validation. Both endpoints enter the fit.
    Retry with fewer branches if the training grid misses an influential peak or its tail.
    Set all_angles to check every incidence cosine assuming local reaction.
    Only training rows can trigger an angular refit. The input is still normal incidence.
    The caller must establish the usable measurement band and mounting conditions.
    """
    if not isinstance(air, Air):
        raise ValueError("air must be an Air instance")
    z0 = _positive("air.z0", air.z0)
    budget = _positive("max_reflection_error", max_reflection_error)
    if type(max_branches) is not int or not 1 <= max_branches <= 12:
        raise ValueError("max_branches must be an integer from 1 to 12")
    if type(all_angles) is not bool:
        raise ValueError("all_angles must be a boolean")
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
    model = _fit_training(f[train], z[train], z0, budget, max_branches, all_angles=all_angles)
    prediction = model.surface_impedance(f)
    errors, cosines = reflection_errors(z, prediction, z0, all_angles=all_angles)
    if not np.all(errors <= budget):
        i = int(np.argmax(errors))
        subset = "fit" if train[i] else "validation"
        angle = f", cos(theta)={cosines[i]:.9g} under local reaction" if all_angles else ""
        raise ValueError(
            f"{subset} reflection error {errors[i]:g} at {f[i]:g} Hz{angle} exceeds {budget:g}"
        )
    return ImpedanceFit(model, float(errors[train].max()), float(errors[~train].max()), all_angles)
