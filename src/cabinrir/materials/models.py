"""Passive acoustic boundaries in SI units, with exp(+j omega t) time dependence."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, fields
from functools import cache
from math import isfinite
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _positive(name: str, value: float, *, allow_zero: bool = False) -> float:
    """Promote NumPy scalars before computing frequency bounds or squaring c0."""
    sign = "nonnegative" if allow_zero else "positive"
    error = f"{name} must be a finite {sign} number"
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(error)
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(error)
    return value


def _incidence_cosine(value: float) -> float:
    cosine = _positive("incidence_cosine", value)
    if cosine > 1:
        raise ValueError("incidence_cosine must be at most 1")
    return cosine


def _frequency_band(value: ArrayLike) -> tuple[float, float]:
    band = np.asarray(value, dtype=object)
    if np.ma.isMaskedArray(value) or band.shape != (2,):
        raise ValueError("frequency_range_hz must contain two endpoints")
    low, high = (_positive("frequency_range_hz", x) for x in band)
    if low >= high:
        raise ValueError("frequency_range_hz endpoints must be increasing")
    return low, high


@dataclass(frozen=True)
class _PositiveParameters:
    def __post_init__(self) -> None:
        for field in fields(self):
            value = _positive(field.name, getattr(self, field.name))
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True, kw_only=True)
class Air(_PositiveParameters):
    """Ambient air in SI units, with illustrative room-temperature values."""

    rho0: float = 1.204  # density, kg/m³
    c0: float = 343.0  # sound speed, m/s
    viscosity: float = 1.81e-5  # dynamic viscosity, Pa·s
    prandtl: float = 0.71
    gamma: float = 1.4  # heat capacity ratio

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.gamma <= 1:
            raise ValueError("gamma must exceed 1")

    @property
    def z0(self) -> float:
        """Characteristic impedance of air in Pa·s/m."""
        return self.rho0 * self.c0


@cache
def _diffuse_rule(
    order: int = 64, panels: int = 1
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Integrate 2u (1 - |R|²) du, u = cos(theta). Use u = t² to resolve
    # the narrow grazing-angle peak of a nearly rigid boundary.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    t = ((nodes + 1) / 2 + np.arange(panels)[:, None]) / panels
    return (t**2).ravel(), (2 * weights * t**3 / panels).ravel()


def _integrate_diffuse(
    f: NDArray[np.float64],
    evaluate: Callable[[NDArray[np.float64], float], NDArray[np.float64]],
    *,
    columns: int,
    max_panels: int = 64,
    transmission: bool = False,
) -> NDArray[np.float64]:
    """Integrate the requested power fractions or bounds per frequency."""
    # Two coarse rules can miss the same narrow sheet or cavity resonance.
    # Require two consecutive refinements to agree in every column.
    result = np.full((len(f), columns), np.inf)
    pending = np.arange(len(f))
    stable = np.zeros(len(f), dtype=bool)
    panels = 1
    while panels <= max_panels:
        grid = f[pending]
        estimate = np.zeros((len(grid), columns))
        for cosine, weight in zip(*_diffuse_rule(order=32, panels=panels), strict=True):
            estimate += weight * evaluate(grid, cosine)
        # A small transmitted fraction can still give a large error in decibels.
        tolerance = 1e-8 * np.abs(estimate) if transmission else 1e-8
        close = np.all(np.abs(estimate - result[pending]) <= tolerance, axis=1)
        settled = stable[pending] & close
        result[pending] = estimate
        stable[pending] = close
        pending = pending[~settled]
        if not pending.size:
            return result
        panels *= 2
    quantity = "transmission" if transmission else "absorption"
    raise ValueError(f"diffuse {quantity} did not converge at {f[pending[0]]} Hz")


def _frequencies(f_hz: ArrayLike) -> NDArray[np.float64]:
    # NumPy would promote True to 1 Hz in a mixed sequence.
    if isinstance(f_hz, (list, tuple)) and any(isinstance(f, (bool, np.bool_)) for f in f_hz):
        raise ValueError("f_hz must contain real frequencies, excluding booleans")
    if np.ma.isMaskedArray(f_hz):
        raise ValueError("f_hz must contain unmasked frequencies")
    f = np.asarray(f_hz)
    if f.ndim != 1 or not f.size or f.dtype.kind not in "iuf":
        raise ValueError("f_hz must be a nonempty vector of real frequencies in Hz")
    f = f.astype(np.float64, copy=False)
    if not np.all(np.isfinite(f) & (f > 0)):
        raise ValueError("f_hz must contain only finite positive frequencies in Hz")
    return f


def _passive(impedance: NDArray[np.complex128]) -> NDArray[np.complex128]:
    if not np.all(np.isfinite(impedance) & (impedance.real >= 0)):
        raise ValueError("surface impedance must be finite and passive")
    return impedance


def _local_absorption(
    p: NDArray[np.complex128], v: float | NDArray[np.float64]
) -> NDArray[np.float64]:
    """Use pressure projected by cos(theta)/Z0 and real normal velocity."""
    # |p+v|² = 4 v Re(p) + |p-v|². Keep α bounded near a perfect
    # match and avoid dividing by v at a velocity node.
    absorbed = 4 * p.real * v
    return absorbed / (absorbed + np.abs(p - v) ** 2)


class _Boundary(_PositiveParameters, ABC):
    @abstractmethod
    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        """Evaluate the model at validated frequencies."""

    def surface_impedance(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.complex128]:
        """Return pressure divided by particle velocity into the material (Pa·s/m)."""
        return _passive(self._impedance(_frequencies(f_hz), air))

    def _local_state(
        self, f_hz: ArrayLike, air: Air
    ) -> tuple[NDArray[np.complex128], float | NDArray[np.float64]]:
        """Pressure and normal velocity at the face, with a common arbitrary scale."""
        return self.surface_impedance(f_hz, air=air), 1.0

    def absorption(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.float64]:
        """Normal-incidence fraction lost from the cabin, including any transmission."""
        p, v = self._local_state(f_hz, air)
        return _local_absorption(p / air.z0, v)

    def diffuse_absorption(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.float64]:
        """Local-reaction energy loss averaged over isotropic incident intensity."""
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        p, v = self._local_state(f_hz, air)
        p = p / _positive("air.z0", air.z0)
        cosine, weights = _diffuse_rule()
        projected = p[:, None] * cosine
        velocity = np.asarray(v)[..., None]
        return _local_absorption(projected, velocity) @ weights


class _EquivalentFluid(_Boundary):
    thickness: float

    @abstractmethod
    def _waves(
        self, f: NDArray[np.float64], air: Air
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Return characteristic impedance and wavenumber for forward propagation."""

    def _normal_waves(
        self, f: NDArray[np.float64], air: Air, cosine: float
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Return p/v_normal and the normal wavenumber at a given incidence cosine."""
        zc, k = self._waves(f, air)
        if cosine == 1:
            return zc, k
        tangent = (2 * np.pi * f / air.c0) * np.sqrt((1 - cosine) * (1 + cosine))
        # Forward waves exp(-j q x) must decay into the stack.
        q = np.sqrt((k - tangent) * (k + tangent))
        q = np.where(q.imag > 0, -q, q)
        return zc * (k / q), q

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        zc, k = self._waves(f, air)
        return -1j * zc / np.tan(k * self.thickness)


@dataclass(frozen=True)
class MikiModel(_EquivalentFluid):
    """Miki (1990) equivalent fluid on a rigid backing. Requires 0.01 < f / sigma < 1."""

    flow_resistivity: float  # Pa·s/m²
    thickness: float  # m

    @property
    def open_band_hz(self) -> tuple[float, float]:
        """Strict frequency limits for this resistivity in SI units."""
        return self.flow_resistivity / 100, self.flow_resistivity

    def _waves(
        self, f: NDArray[np.float64], air: Air
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        # Dividing f by sigma first can round the first interior frequency to 0.01.
        low, high = self.open_band_hz
        if not np.all((low < f) & (f < high)):
            raise ValueError("Miki requires 0.01 < f_hz / flow_resistivity < 1 in SI units")
        x = 1000 * (f / self.flow_resistivity)
        zc = air.z0 * (1 + (5.50 - 8.43j) * x**-0.632)
        k = 2 * np.pi * f / air.c0 * (1 + (7.81 - 11.41j) * x**-0.618)
        return zc, k


@dataclass(frozen=True)
class _JohnsonLayer(_EquivalentFluid):
    """Rigid-frame layer with Johnson dynamic density and a rigid backing."""

    porosity: float
    flow_resistivity: float  # Pa·s/m²
    tortuosity: float
    viscous_length: float  # m
    thermal_length: float  # m
    thickness: float  # m

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.porosity > 1:
            raise ValueError("porosity must not exceed 1")
        if self.tortuosity < 1:
            raise ValueError("tortuosity must be at least 1")

    @abstractmethod
    def _thermal_tortuosity(self, omega: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        """Return the frequency-dependent correction for thermal losses."""

    def _waves(
        self, f: NDArray[np.float64], air: Air
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        omega = 2 * np.pi * f
        sigma = self.flow_resistivity
        # Density and bulk modulus both refer to the total cross section.
        rho_inf = air.rho0 * self.tortuosity / self.porosity
        viscous = (
            4j * omega * air.viscosity / air.rho0 * (rho_inf / (sigma * self.viscous_length)) ** 2
        )
        rho = rho_inf + sigma / (1j * omega) * np.sqrt(1 + viscous)

        correction = self._thermal_tortuosity(omega, air)
        bulk = air.rho0 * air.c0**2 / self.porosity / (air.gamma - (air.gamma - 1) / correction)

        zc = np.sqrt(rho * bulk)
        k = omega * np.sqrt(rho / bulk)
        return zc, k


@dataclass(frozen=True)
class JCAModel(_JohnsonLayer):
    """Johnson–Champoux–Allard equivalent fluid on a rigid backing."""

    def _thermal_tortuosity(self, omega: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        thermal = (
            1j * omega * air.rho0 * air.prandtl * self.thermal_length**2 / (16 * air.viscosity)
        )
        return 1 + np.sqrt(1 + thermal) / (2 * thermal)


@dataclass(frozen=True)
class JCALModel(_JohnsonLayer):
    """Johnson–Champoux–Allard–Lafarge layer with static thermal permeability in m²."""

    thermal_permeability: float

    def _thermal_tortuosity(self, omega: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        scale = self.thermal_permeability / self.porosity
        s_over_diffusivity = 1j * omega * air.rho0 * air.prandtl / air.viscosity
        return 1 + np.sqrt(1 + s_over_diffusivity * (2 * scale / self.thermal_length) ** 2) / (
            scale * s_over_diffusivity
        )


PorousLayer = JCALModel | JCAModel | MikiModel


@dataclass(frozen=True)
class LimpSheet(_PositiveParameters):
    """Impervious internal film with no stiffness, tension or losses."""

    surface_mass: float  # kg/m²

    def _normalized_jump(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        return 2j * np.pi * f * (self.surface_mass / air.z0)


@dataclass(frozen=True)
class ResistiveSheet(_PositiveParameters):
    """Stationary thin screen inside a stack, with flow through its pores."""

    specific_resistance: float  # Pa·s/m

    def _normalized_jump(self, f: NDArray[np.float64], air: Air) -> float:
        return self.specific_resistance / air.z0


@dataclass(frozen=True)
class AirLayer(_PositiveParameters):
    """Lossless air between elements of a stack, using the surrounding air properties."""

    thickness: float  # m

    def _transfer(
        self, f: NDArray[np.float64], air: Air, cosine: float
    ) -> tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128]]:
        # The normal wavenumber is k0 cos(theta) exactly, even near grazing.
        phase = (2 * np.pi * f / air.c0) * self.thickness * cosine
        s = np.sin(phase)
        return np.cos(phase), 1j * (s / cosine), 1j * (s * cosine)


InternalSheet = LimpSheet | ResistiveSheet
StackLayer = PorousLayer | InternalSheet | AirLayer


@dataclass(frozen=True)
class PorousStack(_Boundary):
    """Layers in cabin-to-wall order, then an optional air gap and a rigid or passive load."""

    layers: tuple[StackLayer, ...]
    air_gap: float = 0.0  # m
    termination: "PassiveImpedance | MassLawPanel | None" = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.layers, tuple)
            or not self.layers
            or not isinstance(self.layers[0], PorousLayer)
        ):
            raise ValueError("layers must be a tuple starting with a porous layer")
        object.__setattr__(self, "air_gap", _positive("air_gap", self.air_gap, allow_zero=True))
        if self.termination is not None and type(self.termination) not in (
            PassiveImpedance,
            MassLawPanel,
        ):
            raise ValueError("stack termination must be a PassiveImpedance or MassLawPanel")
        for i, layer in enumerate(self.layers):
            if type(layer) is AirLayer:
                if i == len(self.layers) - 1:
                    raise ValueError("use air_gap for air behind the last layer")
                if isinstance(self.layers[i - 1], AirLayer):
                    raise ValueError("combine adjacent air layers into one thickness")
            elif type(layer) in (LimpSheet, ResistiveSheet):
                if isinstance(self.layers[i - 1], InternalSheet):
                    raise ValueError("separate internal sheets with a porous or air layer")
                if i == len(self.layers) - 1 and not self.air_gap and self.termination is None:
                    raise ValueError("a sheet against the rigid wall has zero normal velocity")
            elif not isinstance(layer, PorousLayer):
                raise ValueError("expected porous layers, internal air layers or sheets")

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        return self._normal_impedance(f, air, 1.0)

    def plane_wave_reflection(
        self, f_hz: ArrayLike, *, incidence_cosine: float, air: Air = Air()
    ) -> NDArray[np.complex128]:
        """Pressure reflection of a plane wave on infinite parallel layers, before scattering.

        Conserve tangential wavenumber through the stack and gap. The incident angle
        is measured from the surface normal. Exact grazing has no incident normal flux.
        """
        return self._reflection(f_hz, incidence_cosine, air, None)

    def _reflection(
        self, f_hz: ArrayLike, incidence_cosine: float, air: Air, facing: "_Facing | None"
    ) -> NDArray[np.complex128]:
        if isinstance(self.termination, PassiveImpedance):
            raise ValueError("extended reaction requires a rigid or mass-law termination")
        cosine = _incidence_cosine(incidence_cosine)
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        z0 = _positive("air.z0", air.z0)
        z = self._projected_impedance(_frequencies(f_hz), air, cosine, facing)
        return (z - z0) / (z + z0)

    def plane_wave_transmission(
        self, f_hz: ArrayLike, *, incidence_cosine: float, air: Air = Air()
    ) -> NDArray[np.complex128]:
        """Outgoing pressure just behind a mass-law panel per unit incident front pressure."""
        cosine = _incidence_cosine(incidence_cosine)
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        if not isinstance(self.termination, MassLawPanel):
            raise ValueError("transmission requires a mass-law panel termination")
        p, u, transmitted = self._front_state(_frequencies(f_hz), air, cosine)
        # The incident pressure is (p + Z0 v / cosine) / 2 in the same scale.
        incident = cosine * p + u
        t = 2 * cosine * transmitted / incident
        r = (cosine * p - u) / incident
        if not np.all(np.abs(r) ** 2 + np.abs(t) ** 2 <= 1 + 1e-12):
            raise ValueError("stack reflection and transmission must conserve energy")
        return t

    def diffuse_transmission(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.float64]:
        """Fraction of diffuse incident power transmitted into identical exterior air."""

        def power(grid: NDArray[np.float64], cosine: float) -> NDArray[np.float64]:
            t = self.plane_wave_transmission(grid, incidence_cosine=cosine, air=air)
            return (np.abs(t) ** 2)[:, None]

        return _integrate_diffuse(_frequencies(f_hz), power, columns=1, transmission=True)[:, 0]

    def _projected_impedance(
        self, f: NDArray[np.float64], air: Air, cosine: float, facing: "_Facing | None"
    ) -> NDArray[np.complex128]:
        z = _passive(self._normal_impedance(f, air, cosine))
        if facing is not None:
            # The sheet and stack share normal velocity. Project their sum only once.
            z = _passive(z + facing._sheet_impedance(f))
        return z * cosine

    def _extended_diffuse(
        self, f_hz: ArrayLike, air: Air, facing: "_Facing | None"
    ) -> NDArray[np.float64]:
        """Refine the angular integral independently at each requested frequency."""
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        z0 = _positive("air.z0", air.z0)

        def absorption(grid: NDArray[np.float64], cosine: float) -> NDArray[np.float64]:
            z = self._projected_impedance(grid, air, cosine, facing) / z0
            # Evaluate 1 - |R|² without subtracting nearly equal numbers.
            absorbed = 4 * z.real
            return (absorbed / (absorbed + np.abs(z - 1) ** 2))[:, None]

        return _integrate_diffuse(_frequencies(f_hz), absorption, columns=1)[:, 0]

    def _normal_impedance(
        self, f: NDArray[np.float64], air: Air, cosine: float
    ) -> NDArray[np.complex128]:
        p, u, _ = self._front_state(f, air, cosine)
        return air.z0 * (p / u)

    def _front_state(
        self, f: NDArray[np.float64], air: Air, cosine: float
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128] | float]:
        # Propagate (pressure, Z0 * normal velocity) from the rear load. Keeping both
        # components avoids divisions at pressure or velocity nodes in the gap.
        phase = 2 * np.pi * f * self.air_gap / air.c0 * cosine
        c, js = np.cos(phase), 1j * np.sin(phase)
        transmitted: NDArray[np.complex128] | float = 0.0
        if self.termination is None:
            p, u = c, cosine * js
        elif isinstance(self.termination, MassLawPanel):
            # Unit outgoing pressure sets Z0 v = cosine. Add the sheet jump
            # before propagating through the gap. Never divide by a grazing cosine.
            transmitted = 1.0
            jump = self.termination.surface_impedance(f, air=air).imag
            rear = 1 + 1j * cosine * jump / air.z0
            p, u = c * rear + js, cosine * (js * rear + c)
        else:
            # Normal incidence only. Apply the gap matrix to (Z_load / Z0, 1)
            # instead of its first column alone, which represents a rigid wall.
            z = self.termination.surface_impedance(f, air=air) / air.z0
            p, u = c * z + js, js * z + c
        for layer in reversed(self.layers):
            if isinstance(layer, InternalSheet):
                # The pressure jump uses the continuous normal velocity here.
                p = p + layer._normalized_jump(f, air) * u
                continue
            if isinstance(layer, AirLayer):
                c, upper, lower = layer._transfer(f, air, cosine)
                p, u = c * p + upper * u, lower * p + c * u
                continue
            zc, k = layer._normal_waves(f, air, cosine)
            z = zc / air.z0
            # Scale cos(kh) and j sin(kh) by exp(-jkh) to avoid exponential
            # growth in lossy media. The common scale cancels in the ratio.
            js = -0.5 * np.expm1(-2j * k * layer.thickness)
            c = 1 - js
            p, u = c * p + js * z * u, js * p / z + c * u
            scale = np.maximum(np.abs(p), np.abs(u))
            p, u = p / scale, u / scale
            if isinstance(self.termination, MassLawPanel):
                # Keep the same complex scale on the exterior pressure.
                transmitted = transmitted * np.exp(-1j * k * layer.thickness) / scale
        return p, u, transmitted


@dataclass(frozen=True, kw_only=True)
class PassiveImpedance(_Boundary):
    """Parallel mass, resistance and stiffness branches in SI units on a closed band."""

    branches: tuple[tuple[float, float, float], ...]
    frequency_range_hz: tuple[float, float]

    def __post_init__(self) -> None:
        band = _frequency_band(self.frequency_range_hz)
        values = np.asarray(self.branches, dtype=object)
        if (
            np.ma.isMaskedArray(self.branches)
            or values.ndim != 2
            or not len(values)
            or values.shape[1] != 3
        ):
            raise ValueError("expected one or more mass, resistance, stiffness triples")
        rows = tuple(
            (
                _positive("mass", m, allow_zero=True),
                _positive("resistance", r),
                _positive("stiffness", k, allow_zero=True),
            )
            for m, r, k in values
        )
        object.__setattr__(self, "frequency_range_hz", band)
        object.__setattr__(self, "branches", rows)

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        low, high = self.frequency_range_hz
        if not np.all((low <= f) & (f <= high)):
            raise ValueError(f"impedance requires frequencies in [{low}, {high}] Hz")
        s = 2j * np.pi * f[:, None]
        m, r, k = np.asarray(self.branches).T
        return 1 / np.sum(1 / (s * m + r + k / s), axis=1)


@dataclass(frozen=True)
class RigidAirGap(_PositiveParameters):
    """Lossless local air column from a permeable screen to a rigid wall."""

    depth: float  # m

    def _half_waves(self, f: NDArray[np.float64], air: Air) -> NDArray[np.float64]:
        count = 2 * f * self.depth / air.c0
        if not np.all(np.isfinite(count) & (count > 0)):
            raise ValueError("air gap phase must be finite and positive")
        # Roundoff in n*c0/(4*depth) can move a pressure or velocity node.
        nearest = np.rint(2 * count) / 2
        return np.where(np.abs(count - nearest) <= 4 * np.finfo(float).eps * count, nearest, count)

    def _state(
        self, f: NDArray[np.float64], air: Air
    ) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
        # A half wavelength changes the sign of both components. Reduce first
        # so that both velocity nodes and quarter-wave pressure nodes are exact.
        phase = self._half_waves(f, air) % 1
        p = -1j * air.z0 * np.sin(np.pi * (0.5 - phase))
        v = np.sin(np.pi * np.minimum(phase, 1 - phase))
        return p, v

    def surface_impedance(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.complex128]:
        """Return the load at the sheet in Pa·s/m where the impedance is finite."""
        p, v = self._state(_frequencies(f_hz), air)
        if np.any(v == 0):
            raise ValueError("rigid air gap has an impedance pole at a half-wave multiple")
        return _passive(p / v)


PorousBacking = PorousLayer | PorousStack
FacingBacking = PorousBacking | PassiveImpedance
TextileBacking = FacingBacking | RigidAirGap


def _check_backing(backing: TextileBacking, *, permeable: bool = False) -> None:
    if permeable and type(backing) is RigidAirGap:
        return
    if not isinstance(backing, FacingBacking):
        raise ValueError("expected a porous or fitted backing, or a rigid air gap for a textile")


class _Facing(_Boundary):
    """A local pressure jump in series with the load at the contact plane."""

    backing: TextileBacking

    @abstractmethod
    def _sheet_impedance(self, f: NDArray[np.float64]) -> float | NDArray[np.complex128]:
        """Pressure jump divided by normal velocity, in Pa·s/m."""

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        return self.backing.surface_impedance(f, air=air) + self._sheet_impedance(f)

    def _local_state(
        self, f_hz: ArrayLike, air: Air
    ) -> tuple[NDArray[np.complex128], float | NDArray[np.float64]]:
        if not isinstance(self.backing, RigidAirGap):
            return super()._local_state(f_hz, air)
        f = _frequencies(f_hz)
        p, v = self.backing._state(f, air)
        return _passive(p + self._sheet_impedance(f) * v), v


@dataclass(frozen=True)
class LimpMembrane(_Facing):
    """Impervious, tension-free sheet over a porous or fitted backing."""

    surface_mass: float  # kg/m²
    backing: FacingBacking

    def __post_init__(self) -> None:
        object.__setattr__(self, "surface_mass", _positive("surface_mass", self.surface_mass))
        _check_backing(self.backing)

    def _sheet_impedance(self, f: NDArray[np.float64]) -> NDArray[np.complex128]:
        return 2j * np.pi * f * self.surface_mass


@dataclass(frozen=True)
class ResistiveFacing(_Facing):
    """Thin stationary screen in contact with the backing. Only air flows through it."""

    specific_resistance: float  # Pa·s/m
    backing: TextileBacking

    def __post_init__(self) -> None:
        value = _positive("specific_resistance", self.specific_resistance)
        object.__setattr__(self, "specific_resistance", value)
        _check_backing(self.backing, permeable=True)

    def _sheet_impedance(self, f: NDArray[np.float64]) -> float:
        return self.specific_resistance


@dataclass(frozen=True)
class PermeableFacing(_Facing):
    """Acoustically thin, freely moving textile at the front of its backing."""

    surface_mass: float  # kg/m²
    specific_resistance: float  # Pa·s/m
    backing: TextileBacking

    def __post_init__(self) -> None:
        for name in ("surface_mass", "specific_resistance"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        _check_backing(self.backing, permeable=True)

    def _sheet_impedance(self, f: NDArray[np.float64]) -> NDArray[np.complex128]:
        # The pressure drop drives sheet motion and flow through the fabric in parallel.
        mass = 2j * np.pi * f * self.surface_mass
        return 1 / (1 / mass + 1 / self.specific_resistance)


@dataclass(frozen=True)
class MassLawPanel(_Boundary):
    """Infinite limp panel radiating into identical air. All lost energy is transmitted."""

    surface_mass: float  # kg/m²

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        return _positive("air.z0", air.z0) + 2j * np.pi * f * self.surface_mass

    def plane_wave_reflection(
        self, f_hz: ArrayLike, *, incidence_cosine: float, air: Air = Air()
    ) -> NDArray[np.complex128]:
        """Pressure reflection with an outgoing plane wave on the far side."""
        cosine = _incidence_cosine(incidence_cosine)
        # Both air half-spaces present Z0 / cosine to the normal velocity.
        mass = self.surface_impedance(f_hz, air=air).imag
        jump = 0.5j * mass * cosine / air.z0
        return jump / (1 + jump)

    def _extended_diffuse(self, f_hz: ArrayLike, air: Air) -> NDArray[np.float64]:
        # Integrate 2u / (1 + x² u²) from grazing to normal incidence.
        x = 0.5 * self.surface_impedance(f_hz, air=air).imag / air.z0
        # log1p preserves the transparent limit. Avoid squaring a large mass.
        result = np.ones_like(x)
        small = x <= 1
        y = x[small] ** 2
        result[small] = np.divide(np.log1p(y), y, out=np.ones_like(y), where=y > 0)
        large = x[~small]
        result[~small] = 2 * np.log(np.hypot(1, large)) / large / large
        return result


@dataclass(frozen=True)
class DoublePanel(_Boundary):
    """Two infinite limp sheets separated by air, radiating into the same air."""

    front_surface_mass: float  # kg/m², cabin side
    rear_surface_mass: float  # kg/m²
    air_gap: float  # m

    def _front_state(
        self, f: NDArray[np.float64], cosine: float, air: Air
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        # Start with unit outgoing pressure and velocity scaled by Z0 / cos(theta).
        # Propagate through the rear sheet and gap, then add the front pressure jump.
        omega_n = 2 * np.pi * f * cosine
        scale = omega_n / _positive("air.z0", air.z0)
        rear = 1 + 1j * scale * self.rear_surface_mass
        phase = omega_n * self.air_gap / air.c0
        c, js = np.cos(phase), 1j * np.sin(phase)
        velocity = js * rear + c
        pressure = c * rear + js + 1j * scale * self.front_surface_mass * velocity
        if not np.all(np.isfinite(pressure + velocity)):
            raise ValueError("double panel requires a finite pressure and velocity")
        return pressure, velocity

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        p, u = self._front_state(f, 1.0, air)
        # Unit transmitted flux gives Re(p * conj(u)) = 1. Avoid losing the
        # small radiation resistance to cancellation in Re(p/u).
        return air.z0 * (1 / np.abs(u) ** 2 + 1j * (p / u).imag)

    def plane_wave_reflection(
        self, f_hz: ArrayLike, *, incidence_cosine: float, air: Air = Air()
    ) -> NDArray[np.complex128]:
        """Pressure reflection at the cabin-side sheet."""
        p, u = self._front_state(_frequencies(f_hz), _incidence_cosine(incidence_cosine), air)
        return (p - u) / (p + u)

    def plane_wave_transmission(
        self, f_hz: ArrayLike, *, incidence_cosine: float, air: Air = Air()
    ) -> NDArray[np.complex128]:
        """Outgoing pressure behind the rear sheet per incident front pressure."""
        p, u = self._front_state(_frequencies(f_hz), _incidence_cosine(incidence_cosine), air)
        return 2 / (p + u)

    def diffuse_transmission(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.float64]:
        """Transmitted power fraction for isotropic incident intensity."""

        def power(grid: NDArray[np.float64], cosine: float) -> NDArray[np.float64]:
            p, u = self._front_state(grid, cosine, air)
            return (np.abs(2 / (p + u)) ** 2)[:, None]

        return _integrate_diffuse(
            _frequencies(f_hz), power, columns=1, max_panels=256, transmission=True
        )[:, 0]

    def _extended_diffuse(self, f_hz: ArrayLike, air: Air) -> NDArray[np.float64]:
        # Neither sheet nor the gap dissipates energy.
        return self.diffuse_transmission(f_hz, air=air)


@dataclass(frozen=True)
class ThinPlate(MassLawPanel):
    """Infinite lossless plate. At normal incidence the mass law is unchanged."""

    flexural_rigidity: float  # N·m

    def critical_frequency_hz(self, *, air: Air = Air()) -> float:
        """Grazing coincidence of the free bending wave and the incident sound."""
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        ratio = self.surface_mass**0.5 / self.flexural_rigidity**0.5
        return _positive("critical frequency", air.c0 * air.c0 * ratio / (2 * np.pi))

    def _scaled_impedance(
        self, f: NDArray[np.float64], mu: float | NDArray[np.float64], air: Air, critical: float
    ) -> NDArray[np.complex128]:
        # Plate pressure jump per velocity divided by twice the exterior load.
        # D k_parallel^4 / (m' omega²) = (f sin²(theta) / f_critical)².
        ratio = f * (1 - mu**2) / critical
        x = np.pi * f * self.surface_mass / _positive("air.z0", air.z0)
        q = x * mu * (1 - ratio) * (1 + ratio)
        if not np.all(np.isfinite(q)):
            raise ValueError("plate reactance must be finite")
        return 1j * q

    def plane_wave_reflection(
        self, f_hz: ArrayLike, *, incidence_cosine: float, air: Air = Air()
    ) -> NDArray[np.complex128]:
        """Pressure reflection including bending and radiation into identical air."""
        mu = _incidence_cosine(incidence_cosine)
        critical = self.critical_frequency_hz(air=air)
        jump = self._scaled_impedance(_frequencies(f_hz), mu, air, critical)
        return jump / (1 + jump)

    def diffuse_transmission(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.float64]:
        """Fraction of isotropic incident power reaching the exterior, excluding heat."""
        return self._diffuse_power(f_hz, air, include_dissipation=False)

    def _extended_diffuse(self, f_hz: ArrayLike, air: Air) -> NDArray[np.float64]:
        return self._diffuse_power(f_hz, air, include_dissipation=True)

    def _diffuse_power(
        self, f_hz: ArrayLike, air: Air, *, include_dissipation: bool
    ) -> NDArray[np.float64]:
        critical = self.critical_frequency_hz(air=air)

        def power(f: NDArray[np.float64], u: float) -> NDArray[np.float64]:
            # Resolve grazing and coincidence. Split the cosine interval at
            # coincidence and halfway back to grazing. Start each piece at a
            # peak, substituting mu = start ± width * u² in the 2 mu dmu integral.
            peak = np.sqrt(np.maximum(0, 1 - critical / f))
            half = peak / 2
            mu = np.stack((half * u**2, peak - half * u**2, peak + (1 - peak) * u**2))
            width = np.stack((half, half, 1 - peak))
            q = self._scaled_impedance(f, mu, air, critical)
            # T = 1/(1+q). Power dissipated in the plate is 2 Re(q) |T|².
            # Avoid subtracting nearly equal powers for a reflective plate.
            amplitude = 1 / np.hypot(1 + q.real, q.imag)
            fraction = amplitude**2
            if include_dissipation:
                fraction += 2 * (q.real * amplitude) * amplitude
            # The shared quadrature supplies 2 u du.
            return (2 * width * mu * fraction).sum(axis=0)[:, None]

        loss = _integrate_diffuse(_frequencies(f_hz), power, columns=1)[:, 0]
        # At full transmission the three quadrature weights can sum to 1 + a few ulps.
        return np.minimum(loss, 1.0)


@dataclass(frozen=True)
class KelvinVoigtPlate(ThinPlate):
    """Plate with a viscous bending moment proportional to the curvature rate."""

    bending_viscosity: float  # N·m·s

    def _scaled_impedance(
        self, f: NDArray[np.float64], mu: float | NDArray[np.float64], air: Air, critical: float
    ) -> NDArray[np.complex128]:
        jump = super()._scaled_impedance(f, mu, air, critical)
        # With exp(+jωt), (D + jωB) k_parallel^4 / (jω) adds a real resistance.
        parallel_squared = (2 * np.pi * f / air.c0) ** 2 * (1 - mu**2)
        resistance = self.bending_viscosity * parallel_squared**2 * mu / (2 * air.z0)
        if not np.all(np.isfinite(resistance)):
            raise ValueError("plate bending resistance must be finite")
        return jump + resistance


@dataclass(frozen=True)
class ResistiveMaterial(_Boundary):
    """Frequency-independent, purely real specific resistance in Pa·s/m."""

    resistance: float

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        return np.full(f.shape, self.resistance, dtype=np.complex128)
