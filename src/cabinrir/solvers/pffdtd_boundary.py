"""Fit a passive PFFDTD boundary at the solver's actual time step."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from math import atan2, ceil, floor, isfinite, pi
from numbers import Real
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from ..materials import (
    Air,
    DoublePanel,
    MassLawPanel,
    MaterialProfile,
    PassiveImpedance,
    PorousStack,
    ResistiveMaterial,
    RigidAirGap,
)
from ..materials._fit import fit_branches
from ..materials._reflection import angular_peak
from ..materials.library import Boundary, Facing, _model_dict, _model_kind
from ..materials.models import _positive
from ._arrays import finite_numbers

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
_FIT_INTERVALS = 120


def _check_inputs(
    model: Boundary, air: Air, dt: float, band: tuple[float, float], tolerance: float
) -> None:
    if not isinstance(model, Boundary) or not isinstance(air, Air):
        raise ValueError("expected a physical boundary model and Air")
    _model_kind(model)
    if not isinstance(band, tuple) or len(band) != 2:
        raise ValueError("frequency_range_hz must be a (low, high) tuple")
    for value in (dt, *band, tolerance):
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not 0 < value <= np.finfo(float).max
        ):
            raise ValueError("time step, frequencies and error budget must be finite and positive")
    if band[0] >= band[1] or float(band[1]) * float(dt) >= 0.5:
        raise ValueError("expected increasing frequencies strictly below Nyquist")
    if isinstance(model, Facing) and isinstance(model.backing, RigidAirGap):
        # The fit needs finite impedance and nonzero admittance over the full
        # interval, including velocity nodes between the sampled frequencies.
        low, high = model.backing._half_waves(np.asarray(band, dtype=float), air)
        if np.ceil(low) <= high:
            raise ValueError("wave fit band contains a rigid air gap impedance pole")


def _frequency(f: RealArray, dt: float) -> ComplexArray:
    # The trapezoidal boundary recurrence uses s = (2/T) (z-1)/(z+1).
    return (2j / dt) * np.tan(np.pi * f * dt)


def _centers(model: PassiveImpedance) -> RealArray:
    """Physical resonance in Hz per branch, zero for a nonresonant row."""
    mass, _, stiffness = np.asarray(model.branches).T
    ratio = np.divide(stiffness, mass, out=np.zeros_like(mass), where=mass > 0)
    return np.sqrt(ratio) / (2 * np.pi)


def _panel_centers(panel: DoublePanel, air: Air, low: float, high: float) -> RealArray:
    """Find round-trip phase crossings in the physical band, before clock warping."""

    def turns(f: float) -> float:
        # A sheet reflects with phase atan(Z0 / (pi f m)). Subtract both
        # phases from the round-trip travel phase. The result increases with f.
        front = atan2(air.z0, pi * f * panel.front_surface_mass)
        rear = atan2(air.z0, pi * f * panel.rear_surface_mass)
        return 2 * panel.air_gap * f / air.c0 - (front + rear) / (2 * pi)

    start, stop = turns(low), turns(high)
    # Bound the extra candidate matrix for an arbitrarily large input gap.
    if not isfinite(stop) or floor(stop) - ceil(start) + 1 > _FIT_INTERVALS:
        raise ValueError("too many double-panel resonances for the wave fit grid")
    return np.array(
        [
            brentq(lambda f: turns(f) - order, low, high)
            for order in range(ceil(start), floor(stop) + 1)
        ]
    )


def _panel_checks(panel: DoublePanel, air: Air, low: float, high: float) -> RealArray:
    """Probe the shoulders even if a fitted branch matches the center exactly."""
    f = _panel_centers(panel, air, low, high)
    a = np.arctan2(air.z0, np.pi * f * panel.front_surface_mass)
    b = np.arctan2(air.z0, np.pi * f * panel.rear_surface_mass)
    # The loop magnitude is cos(a) cos(b). Compute its deficit without
    # subtracting nearly equal numbers, then linearize the round-trip phase.
    deficit = np.sin((a + b) / 2) ** 2 + np.sin((a - b) / 2) ** 2
    slope = 4 * np.pi * panel.air_gap / air.c0 + (np.sin(2 * a) + np.sin(2 * b)) / (2 * f)
    width = deficit / slope
    offsets = np.array([-4, -1, -0.25, 0, 0.25, 1, 4])
    return (f[:, None] + width[:, None] * offsets).ravel()


def _direct_rows(
    model: PassiveImpedance, air: Air, dt: float, low: float, high: float
) -> RealArray:
    # Match the reactance zero and its slope at each in-band center (ADR-0020).
    # Other rows keep their normalized values, including pure resistors.
    rows = np.asarray(model.branches) / air.z0
    centers = _centers(model)
    # A center recovered from K/M can round just outside a closed band edge.
    in_band = np.clip(centers, low, high)
    active = np.isclose(centers, in_band, rtol=4 * np.finfo(float).eps, atol=0)
    cycles = in_band[active] * dt
    rows[active, 0] *= np.cos(np.pi * cycles) ** 2
    rows[active, 2] *= np.sinc(cycles) ** 2
    return rows


class _BudgetExceeded(ValueError):
    """Only a missed error budget can trigger another candidate."""


@dataclass(frozen=True, kw_only=True)
class BoundaryFit:
    """Normalized DEF branches with the maximum sampled complex reflection error."""

    model: Boundary
    air: Air
    time_step_s: float
    frequency_range_hz: tuple[float, float]
    max_reflection_error: float
    coefficients: tuple[tuple[float, float, float], ...]
    all_angles: bool = False
    max_error: float = field(init=False)

    def __post_init__(self) -> None:
        _check_inputs(
            self.model,
            self.air,
            self.time_step_s,
            self.frequency_range_hz,
            self.max_reflection_error,
        )
        if type(self.all_angles) is not bool:
            raise ValueError("all_angles must be a boolean")
        rows = finite_numbers(self.coefficients, "coefficients")
        if rows.ndim != 2 or rows.shape[1] != 3 or not 1 <= len(rows) <= 12:
            raise ValueError("expected 1 to 12 DEF triples")
        if np.any(rows < 0) or np.any(rows[:, 1] <= 0):
            raise ValueError("passive branches require D, F >= 0 and E > 0")
        object.__setattr__(self, "coefficients", tuple(tuple(row) for row in rows.tolist()))

        # Sixteen intervals per fitting interval, plus each interior branch resonance.
        low, high = self.frequency_range_hz
        d, _, k = rows[rows[:, 0] > 0].T
        resonances = np.arctan(self.time_step_s * np.sqrt(k / d) / 2) / (np.pi * self.time_step_s)
        load = self.model.backing if isinstance(self.model, Facing) else self.model
        if isinstance(load, PorousStack):
            load = load.termination
        if isinstance(load, PassiveImpedance):
            # Only the DEF recurrence warps frequency. The target can have
            # narrow physical resonances absent from every fitted branch.
            resonances = np.r_[resonances, _centers(load)]
        elif isinstance(load, DoublePanel):
            resonances = np.r_[resonances, _panel_checks(load, self.air, low, high)]
        f = np.r_[
            np.geomspace(low, high, 16 * _FIT_INTERVALS + 1),
            resonances[(resonances > low) & (resonances < high)],
        ]
        f = np.unique(f)
        errors = self._errors(f)
        # A narrow maximum can fall between log samples. Refine both sides of
        # each local peak, including the first and last intervals at band edges.
        peaks = np.flatnonzero((errors[1:-1] > errors[:-2]) & (errors[1:-1] >= errors[2:])) + 1
        left = f[np.r_[0, peaks - 1, -2]]
        right = f[np.r_[1, peaks + 1, -1]]
        fine = np.linspace(left, right, 65).ravel()
        error = float(np.maximum(errors.max(), self._errors(fine).max()))
        if not isfinite(error) or error > self.max_reflection_error:
            raise _BudgetExceeded(
                f"complex reflection error {error:g} exceeds {self.max_reflection_error:g}"
            )
        object.__setattr__(self, "max_error", error)

    def _errors(self, f: RealArray) -> RealArray:
        if self.all_angles:
            return self.angular_error(f)[0]
        target = self.model.surface_impedance(f, air=self.air) / self.air.z0
        return np.abs(self.reflection(f) - (target - 1) / (target + 1))

    def _frequencies(self, f_hz: ArrayLike) -> RealArray:
        f = finite_numbers(f_hz, "f_hz")
        low, high = self.frequency_range_hz
        if f.ndim != 1 or not f.size or not np.all((f >= low) & (f <= high)):
            raise ValueError("expected a nonempty vector of frequencies inside the fitted band")
        return f

    def _admittance(self, f: RealArray) -> ComplexArray:
        s = _frequency(f, self.time_step_s)[:, None]
        d, e, k = np.asarray(self.coefficients).T
        return np.sum(1 / (d * s + e + k / s), axis=1)

    def reflection(self, f_hz: ArrayLike, *, incidence_cosine: float = 1.0) -> ComplexArray:
        """Local plane-wave reflection at one incidence cosine, normal by default."""
        u = _positive("incidence_cosine", incidence_cosine)
        if u > 1:
            raise ValueError("incidence_cosine must be at most 1")
        y = self._admittance(self._frequencies(f_hz))
        return (u - y) / (u + y)

    def angular_error(self, f_hz: ArrayLike) -> tuple[RealArray, RealArray]:
        """Return maximum local |ΔR| and its incidence cosine per frequency."""
        f = self._frequencies(f_hz)
        target = self.air.z0 / self.model.surface_impedance(f, air=self.air)
        return angular_peak(target, self._admittance(f))

    def save(self, path: str | Path) -> None:
        """Write a new upstream material file. The upstream packager reads DEF only."""
        import h5py

        with h5py.File(path, "x") as out:
            out["DEF"] = np.asarray(self.coefficients, dtype=np.float64)
            out.attrs["time_step_s"] = self.time_step_s
            out.attrs["frequency_range_hz"] = self.frequency_range_hz
            out.attrs["max_reflection_error"] = self.max_reflection_error
            out.attrs["max_error"] = self.max_error
            if self.all_angles:
                out.attrs["all_angles"] = True
            out.attrs["model_json"] = json.dumps(_model_dict(self.model), allow_nan=False)
            out.attrs["air_json"] = json.dumps(asdict(self.air), allow_nan=False)


def fit_boundary(
    model: Boundary,
    *,
    air: Air,
    time_step_s: float,
    frequency_range_hz: tuple[float, float],
    max_reflection_error: float,
    max_branches: int = 8,
    all_angles: bool = False,
) -> BoundaryFit:
    """Fit one physical boundary. Check absolute complex reflection error on a refined grid."""
    _check_inputs(model, air, time_step_s, frequency_range_hz, max_reflection_error)
    if type(all_angles) is not bool:
        raise ValueError("all_angles must be a boolean")
    if type(max_branches) is not int or not 1 <= max_branches <= 12:
        raise ValueError("max_branches must be an integer from 1 to 12")
    low, high = map(float, frequency_range_hz)
    time_step_s = float(time_step_s)

    def checked(rows: RealArray) -> BoundaryFit:
        return BoundaryFit(
            model=model,
            air=air,
            time_step_s=time_step_s,
            frequency_range_hz=(low, high),
            max_reflection_error=float(max_reflection_error),
            coefficients=tuple(tuple(row) for row in rows.tolist()),
            all_angles=all_angles,
        )

    if isinstance(model, ResistiveMaterial):
        return checked(np.array([[0.0, model.resistance / air.z0, 0.0]]))
    if isinstance(model, MassLawPanel):
        # One branch gives the continuous local impedance exactly. If time
        # discretization exceeds the error budget, try the usual fit below.
        try:
            return checked(np.array([[model.surface_mass / air.z0, 1.0, 0.0]]))
        except _BudgetExceeded:
            pass

    f = np.geomspace(low, high, _FIT_INTERVALS + 1)
    centers = np.geomspace(low / 4, max(high, min(3 * high, 0.45 / time_step_s)), 40)
    if isinstance(model, DoublePanel):
        physical = _panel_centers(model, air, low, high)
        f = np.union1d(f, physical)
        centers = np.union1d(centers, physical)
    y = air.z0 / model.surface_impedance(f, air=air)
    s = _frequency(f, time_step_s)
    omega = _frequency(centers, time_step_s).imag
    objectives = (False, True) if all_angles else (False,)
    for angular in objectives:
        rows = fit_branches(s, y, omega, max_branches, angular=angular)
        try:
            return checked(rows)
        except _BudgetExceeded as exc:
            missed = exc

    if isinstance(model, PassiveImpedance) and len(model.branches) <= max_branches:
        return checked(_direct_rows(model, air, time_step_s, low, high))
    raise missed


def fit_profile(
    profile: MaterialProfile,
    tags: Iterable[str],
    *,
    air: Air,
    time_step_s: float,
    frequency_range_hz: tuple[float, float],
    max_reflection_error: float,
    max_branches: int = 8,
    all_angles: bool = False,
) -> dict[str, BoundaryFit]:
    """Fit only exposed surfaces in RoomGeo order. Require a common valid band."""
    if not isinstance(profile, MaterialProfile):
        raise ValueError("expected a MaterialProfile")
    fits = {}
    problems = []
    for tag in profile.exposed_tags(tags):
        # A continuous interval covers the entire fit when it contains both endpoints.
        # This solver uses impedance alone, without the ray scattering fraction.
        try:
            profile.check_source_bands(tag, frequency_range_hz, include_scattering=False)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        try:
            fits[tag] = fit_boundary(
                profile.surfaces[tag].model,
                air=air,
                time_step_s=time_step_s,
                frequency_range_hz=frequency_range_hz,
                max_reflection_error=max_reflection_error,
                max_branches=max_branches,
                all_angles=all_angles,
            )
        except ValueError as exc:
            problems.append(f"{tag}: {exc}")
    if problems:
        raise ValueError("Cannot fit exposed materials\n" + "\n".join(problems))
    return fits
