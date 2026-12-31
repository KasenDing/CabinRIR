"""Passive acoustic boundaries in SI units, with exp(+j omega t) time dependence."""

from abc import ABC, abstractmethod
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
def _diffuse_rule() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Integrate 2u (1 - |R|²) du, u = cos(theta). Use u = t² to resolve
    # the narrow grazing-angle peak of a nearly rigid boundary.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t = (nodes + 1) / 2
    return t**2, 2 * weights * t**3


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


class _Boundary(_PositiveParameters, ABC):
    @abstractmethod
    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        """Evaluate the model at validated frequencies."""

    def surface_impedance(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.complex128]:
        """Return pressure divided by particle velocity into the material (Pa·s/m)."""
        return _passive(self._impedance(_frequencies(f_hz), air))

    def absorption(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.float64]:
        """Normal-incidence absorbed energy fraction in the original frequency order."""
        z = self.surface_impedance(f_hz, air=air) / air.z0
        # |z+1|² = 4 Re(z) + |z-1|². This form stays bounded even near a
        # perfect match, where computing the two terms separately can give α > 1.
        absorbed = 4 * z.real
        return absorbed / (absorbed + np.abs(z - 1) ** 2)

    def diffuse_absorption(self, f_hz: ArrayLike, *, air: Air = Air()) -> NDArray[np.float64]:
        """Local-reaction energy loss averaged over isotropic incident intensity."""
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        z = self.surface_impedance(f_hz, air=air) / _positive("air.z0", air.z0)
        cosine, weights = _diffuse_rule()
        projected = z[:, None] * cosine
        absorbed = 4 * projected.real
        alpha = absorbed / (absorbed + np.abs(projected - 1) ** 2)
        return alpha @ weights


class _EquivalentFluid(_Boundary):
    thickness: float

    @abstractmethod
    def _waves(
        self, f: NDArray[np.float64], air: Air
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Return characteristic impedance and wavenumber for forward propagation."""

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        zc, k = self._waves(f, air)
        return -1j * zc / np.tan(k * self.thickness)


@dataclass(frozen=True)
class MikiModel(_EquivalentFluid):
    """Miki (1990) equivalent fluid on a rigid backing. Requires 0.01 < f / sigma < 1."""

    flow_resistivity: float  # Pa·s/m²
    thickness: float  # m

    def _waves(
        self, f: NDArray[np.float64], air: Air
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        sigma = self.flow_resistivity
        # Dividing f by sigma first can round the first interior frequency to 0.01.
        if not np.all((sigma / 100 < f) & (f < sigma)):
            raise ValueError("Miki requires 0.01 < f_hz / flow_resistivity < 1 in SI units")
        x = 1000 * (f / sigma)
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


@dataclass(frozen=True)
class PorousStack(_Boundary):
    """Layers in cabin-to-wall order, then an optional air gap and a rigid or passive load."""

    layers: tuple[PorousLayer | LimpSheet, ...]
    air_gap: float = 0.0  # m
    termination: "PassiveImpedance | None" = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.layers, tuple)
            or not self.layers
            or not isinstance(self.layers[0], PorousLayer)
        ):
            raise ValueError("layers must be a tuple starting with a porous layer")
        object.__setattr__(self, "air_gap", _positive("air_gap", self.air_gap, allow_zero=True))
        if self.termination is not None and type(self.termination) is not PassiveImpedance:
            raise ValueError("stack termination must be a PassiveImpedance")
        for i, layer in enumerate(self.layers):
            if type(layer) is LimpSheet:
                if not isinstance(self.layers[i - 1], PorousLayer):
                    raise ValueError("combine adjacent sheets into a single surface mass")
                if i == len(self.layers) - 1 and not self.air_gap and self.termination is None:
                    raise ValueError("a sheet against the rigid wall cannot move")
            elif not isinstance(layer, PorousLayer):
                raise ValueError("expected porous layers or internal limp sheets")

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
        if self.termination is not None:
            raise ValueError("extended reaction requires a rigid termination")
        cosine = _positive("incidence_cosine", incidence_cosine)
        if cosine > 1:
            raise ValueError("incidence_cosine must be at most 1")
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        z0 = _positive("air.z0", air.z0)
        f = _frequencies(f_hz)
        z = _passive(self._normal_impedance(f, air, cosine))
        if facing is not None:
            # The sheet and stack share normal velocity. Project their sum only once.
            z = _passive(z + facing._sheet_impedance(f))
        z = z * cosine
        return (z - z0) / (z + z0)

    def _normal_impedance(
        self, f: NDArray[np.float64], air: Air, cosine: float
    ) -> NDArray[np.complex128]:
        # Propagate (pressure, Z0 * normal velocity) from the rear load. Keeping both
        # components avoids divisions at pressure or velocity nodes in the gap.
        phase = 2 * np.pi * f * self.air_gap / air.c0 * cosine
        c, js = np.cos(phase), 1j * np.sin(phase)
        if self.termination is None:
            p, u = c, cosine * js
        else:
            # Normal incidence only. Apply the gap matrix to (Z_load / Z0, 1)
            # instead of its first column alone, which represents a rigid wall.
            z = self.termination.surface_impedance(f, air=air) / air.z0
            p, u = c * z + js, js * z + c
        tangent = None
        if cosine != 1:
            tangent = (2 * np.pi * f / air.c0) * np.sqrt((1 - cosine) * (1 + cosine))
        for layer in reversed(self.layers):
            if isinstance(layer, LimpSheet):
                # v_n is continuous. p_front - p_rear = j omega m' v_n.
                p = p + (2j * np.pi * f * (layer.surface_mass / air.z0)) * u
                continue
            zc, k = layer._waves(f, air)
            if tangent is not None:
                # Forward waves exp(-j q x) must decay into the stack. Project
                # velocity onto the normal, so the impedance scales by k/q.
                q = np.sqrt((k - tangent) * (k + tangent))
                q = np.where(q.imag > 0, -q, q)
                zc, k = zc * (k / q), q
            z = zc / air.z0
            # Scale cos(kh) and j sin(kh) by exp(-jkh) to avoid exponential
            # growth in lossy media. The common scale cancels in the ratio.
            js = -0.5 * np.expm1(-2j * k * layer.thickness)
            c = 1 - js
            p, u = c * p + js * z * u, js * p / z + c * u
            scale = np.maximum(np.abs(p), np.abs(u))
            p, u = p / scale, u / scale
        return air.z0 * (p / u)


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


PorousBacking = PorousLayer | PorousStack
FacingBacking = PorousBacking | PassiveImpedance


def _check_backing(backing: FacingBacking) -> None:
    if not isinstance(backing, FacingBacking):
        raise ValueError("backing must be a porous layer, PorousStack or PassiveImpedance")


class _Facing(_Boundary):
    """A local pressure jump in series with the load at the contact plane."""

    backing: FacingBacking

    @abstractmethod
    def _sheet_impedance(self, f: NDArray[np.float64]) -> float | NDArray[np.complex128]:
        """Pressure jump divided by normal velocity, in Pa·s/m."""

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        return self.backing.surface_impedance(f, air=air) + self._sheet_impedance(f)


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
    backing: FacingBacking

    def __post_init__(self) -> None:
        value = _positive("specific_resistance", self.specific_resistance)
        object.__setattr__(self, "specific_resistance", value)
        _check_backing(self.backing)

    def _sheet_impedance(self, f: NDArray[np.float64]) -> float:
        return self.specific_resistance


@dataclass(frozen=True)
class PermeableFacing(_Facing):
    """Acoustically thin, freely moving textile in contact with a porous or fitted backing."""

    surface_mass: float  # kg/m²
    specific_resistance: float  # Pa·s/m
    backing: FacingBacking

    def __post_init__(self) -> None:
        for name in ("surface_mass", "specific_resistance"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        _check_backing(self.backing)

    def _sheet_impedance(self, f: NDArray[np.float64]) -> NDArray[np.complex128]:
        # The pressure drop drives sheet motion and flow through the fabric in parallel.
        mass = 2j * np.pi * f * self.surface_mass
        return 1 / (1 / mass + 1 / self.specific_resistance)


@dataclass(frozen=True)
class ResistiveMaterial(_Boundary):
    """Frequency-independent, purely real specific resistance in Pa·s/m."""

    resistance: float

    def _impedance(self, f: NDArray[np.float64], air: Air) -> NDArray[np.complex128]:
        return np.full(f.shape, self.resistance, dtype=np.complex128)
