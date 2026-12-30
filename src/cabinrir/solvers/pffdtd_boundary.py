"""Fit a passive PFFDTD boundary at the solver's actual time step."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares, nnls

from ..materials import Air, MaterialProfile, ResistiveMaterial
from ..materials.library import Boundary, _model_dict
from ._arrays import finite_numbers

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def _check_inputs(
    model: Boundary, air: Air, dt: float, band: tuple[float, float], tolerance: float
) -> None:
    if not isinstance(model, Boundary) or not isinstance(air, Air):
        raise ValueError("expected a physical boundary model and Air")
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


def _frequency(f: RealArray, dt: float) -> ComplexArray:
    # The trapezoidal boundary recurrence uses s = (2/T) (z-1)/(z+1).
    return (2j / dt) * np.tan(np.pi * f * dt)


def _reflect(y: ComplexArray) -> ComplexArray:
    return (1 - y) / (1 + y)


@dataclass(frozen=True, kw_only=True)
class BoundaryFit:
    """Normalized DEF branches with the maximum sampled complex reflection error."""

    model: Boundary
    air: Air
    time_step_s: float
    frequency_range_hz: tuple[float, float]
    max_reflection_error: float
    coefficients: tuple[tuple[float, float, float], ...]
    max_error: float = field(init=False)

    def __post_init__(self) -> None:
        _check_inputs(
            self.model,
            self.air,
            self.time_step_s,
            self.frequency_range_hz,
            self.max_reflection_error,
        )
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
        f = np.r_[
            np.geomspace(low, high, 1921), resonances[(resonances > low) & (resonances < high)]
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
            raise ValueError(
                f"complex reflection error {error:g} exceeds {self.max_reflection_error:g}"
            )
        object.__setattr__(self, "max_error", error)

    def _errors(self, f: RealArray) -> RealArray:
        target = self.model.surface_impedance(f, air=self.air) / self.air.z0
        return np.abs(self.reflection(f) - (target - 1) / (target + 1))

    def reflection(self, f_hz: ArrayLike) -> ComplexArray:
        """Discrete normal-incidence reflection on the verified frequency interval."""
        f = finite_numbers(f_hz, "f_hz")
        low, high = self.frequency_range_hz
        if f.ndim != 1 or not f.size or not np.all((f >= low) & (f <= high)):
            raise ValueError("expected a nonempty vector of frequencies inside the fitted band")
        s = _frequency(f, self.time_step_s)[:, None]
        d, e, k = np.asarray(self.coefficients).T
        return _reflect(np.sum(1 / (d * s + e + k / s), axis=1))

    def save(self, path: str | Path) -> None:
        """Write a new upstream material file. The upstream packager reads DEF only."""
        import h5py

        with h5py.File(path, "x") as out:
            out["DEF"] = np.asarray(self.coefficients, dtype=np.float64)
            out.attrs["time_step_s"] = self.time_step_s
            out.attrs["frequency_range_hz"] = self.frequency_range_hz
            out.attrs["max_reflection_error"] = self.max_reflection_error
            out.attrs["max_error"] = self.max_error
            out.attrs["model_json"] = json.dumps(_model_dict(self.model), allow_nan=False)
            out.attrs["air_json"] = json.dumps(asdict(self.air), allow_nan=False)


def _stack(values: ComplexArray) -> RealArray:
    return np.concatenate((values.real, values.imag))


def _initial(
    s: ComplexArray, target: ComplexArray, dt: float, low: float, high: float, limit: int
) -> RealArray:
    """Greedily choose damped resonances and refit nonnegative admittance weights."""
    centers = np.geomspace(low / 4, max(high, min(3 * high, 0.45 / dt)), 40)
    omega, quality = np.meshgrid(_frequency(centers, dt).imag, [0.1, 0.25, 0.5, 1, 2, 4, 8])
    d = (quality / omega).ravel()
    k = (quality * omega).ravel()
    basis = 1 / (s[:, None] * d + 1 + k / s[:, None])
    # Weight the admittance residual by the magnitude of dR/dY, up to a constant.
    sensitivity = 1 / np.abs(1 + target) ** 2
    matrix = _stack(basis * sensitivity[:, None])
    rhs = _stack(target * sensitivity)
    scale = np.linalg.norm(matrix, axis=0)
    matrix /= scale
    residual = rhs
    selected = []
    for _ in range(limit):
        index = int(np.argmax(matrix.T @ residual))
        if index in selected:
            break
        selected.append(index)
        weights, norm = nnls(matrix[:, selected], rhs)
        if norm < 1e-6:
            break
        residual = rhs - matrix[:, selected] @ weights
    gains = weights / scale[selected]
    active = gains > 1e-14
    if not np.any(active):
        raise ValueError("no active passive branches for this target")
    return np.array([gains[active], d[selected][active], k[selected][active]])


def _fit(s: ComplexArray, y: ComplexArray, initial: RealArray) -> RealArray:
    """Refine positive gain, mass and stiffness against complex reflection."""
    target = _reflect(y)
    s = s[:, None]

    def objective(x: RealArray, jacobian: bool = False) -> RealArray:
        gain, d, k = np.exp(x.reshape(3, -1))
        branch = 1 / (s * d + 1 + k / s)
        total = branch @ gain
        if not jacobian:
            return _stack(_reflect(total) - target)
        # Differentiate each branch with respect to the three log parameters.
        dy = np.hstack([branch * gain, -(branch**2) * gain * s * d, -(branch**2) * gain * k / s])
        return _stack(dy * (-2 / (1 + total) ** 2)[:, None])

    # Bounded work. Acceptance depends on the dense check, not optimizer termination.
    result = least_squares(
        objective,
        np.clip(np.log(initial).ravel(), -30, 30),
        jac=lambda x: objective(x, True),
        bounds=(-30, 30),
        max_nfev=120,
    )
    gain, d, k = np.exp(result.x.reshape(3, -1))
    return np.column_stack((d, np.ones_like(gain), k)) / gain[:, None]


def fit_boundary(
    model: Boundary,
    *,
    air: Air,
    time_step_s: float,
    frequency_range_hz: tuple[float, float],
    max_reflection_error: float,
    max_branches: int = 8,
) -> BoundaryFit:
    """Fit one physical boundary. Check absolute complex reflection error on a refined grid."""
    _check_inputs(model, air, time_step_s, frequency_range_hz, max_reflection_error)
    if type(max_branches) is not int or not 1 <= max_branches <= 12:
        raise ValueError("max_branches must be an integer from 1 to 12")
    low, high = map(float, frequency_range_hz)
    time_step_s = float(time_step_s)
    if isinstance(model, ResistiveMaterial):
        rows = [[0.0, model.resistance / air.z0, 0.0]]
    else:
        f = np.geomspace(low, high, 121)
        y = air.z0 / model.surface_impedance(f, air=air)
        s = _frequency(f, time_step_s)
        initial = _initial(s, y, time_step_s, low, high, max_branches)
        rows = _fit(s, y, initial).tolist()
    return BoundaryFit(
        model=model,
        air=air,
        time_step_s=time_step_s,
        frequency_range_hz=(low, high),
        max_reflection_error=float(max_reflection_error),
        coefficients=tuple(tuple(row) for row in rows),
    )


def fit_profile(
    profile: MaterialProfile,
    tags: Iterable[str],
    *,
    air: Air,
    time_step_s: float,
    frequency_range_hz: tuple[float, float],
    max_reflection_error: float,
    max_branches: int = 8,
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
            )
        except ValueError as exc:
            problems.append(f"{tag}: {exc}")
    if problems:
        raise ValueError("Cannot fit exposed materials\n" + "\n".join(problems))
    return fits
