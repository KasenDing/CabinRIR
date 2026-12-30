"""Local bearings and scalar free-field transfer for a known unobstructed path."""

from dataclasses import dataclass, field
from math import dist, isfinite
from numbers import Real
from sys import float_info

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..geometry import DeviceSpec
from ..solvers._arrays import finite_numbers
from .devices import _rotation


def _gain(values: ArrayLike, name: str, size: int) -> NDArray[np.complex128]:
    gain = np.asarray(values)
    if (
        gain.shape not in ((), (size,))
        or gain.dtype.kind not in "iufc"
        or np.ma.isMaskedArray(values)
        or (
            not isinstance(values, np.ndarray)
            and any(isinstance(x, (bool, np.bool_)) for x in np.asarray(values, dtype=object).flat)
        )
    ):
        raise ValueError(f"{name} must be a scalar or one numeric value per frequency")
    with np.errstate(over="ignore"):
        gain = gain.astype(np.complex128, copy=False)
    if not np.isfinite(gain).all():
        raise ValueError(f"{name} must be finite")
    return gain


def _transfer(
    frequencies: NDArray[np.float64],
    distance_m: float,
    delay_s: float,
    source_gain: ArrayLike,
    receiver_gain: ArrayLike,
) -> NDArray[np.complex128]:
    source = _gain(source_gain, "source_gain", frequencies.size)
    receiver = _gain(receiver_gain, "receiver_gain", frequencies.size)
    with np.errstate(over="ignore", invalid="ignore"):
        phase = np.exp(-2j * np.pi * frequencies * delay_s)
        result = phase * source * receiver / (4 * np.pi) / distance_m
    if not np.isfinite(result).all():
        raise ValueError("nonfinite path transfer, check gains, distance and frequencies")
    return result


@dataclass(frozen=True)
class DirectPath:
    """One visible pair of point devices, with directions expressed in their local frames.

    Departure points toward the receiver. Arrival points back toward the source.
    The caller establishes visibility. This calculation uses no cabin geometry.
    """

    source: DeviceSpec
    receiver: DeviceSpec
    c0: float = 343.0
    distance_m: float = field(init=False)
    delay_s: float = field(init=False)
    departure_xyz: tuple[float, float, float] = field(init=False)
    arrival_xyz: tuple[float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        start = _rotation(self.source)
        end = _rotation(self.receiver)
        if (
            not isinstance(self.c0, Real)
            or isinstance(self.c0, bool)
            or not 0 < self.c0 <= float_info.max
            or float(self.c0) == 0
        ):
            raise ValueError("c0 must be finite and positive in m/s")
        distance = dist(self.source.position_m, self.receiver.position_m)
        delay = distance / float(self.c0)
        if not 0 < delay or not isfinite(delay):
            raise ValueError("expected distinct points with a finite positive propagation delay")
        direction = (
            np.asarray(self.receiver.position_m, dtype=float)
            - np.asarray(self.source.position_m, dtype=float)
        ) / distance
        object.__setattr__(self, "distance_m", distance)
        object.__setattr__(self, "delay_s", delay)
        object.__setattr__(
            self, "departure_xyz", tuple(start.apply(direction, inverse=True).tolist())
        )
        object.__setattr__(self, "arrival_xyz", tuple(end.apply(-direction, inverse=True).tolist()))

    def transfer(
        self,
        frequencies_hz: ArrayLike,
        *,
        source_gain: ArrayLike = 1.0,
        receiver_gain: ArrayLike = 1.0,
    ) -> NDArray[np.complex128]:
        """Return the point Green function in 1/m times both directional pressure gains.

        Evaluate the gains at the two local bearings. Each can be a scalar
        or a complex vector in frequency order. No delay is removed.
        """
        frequencies = finite_numbers(frequencies_hz, "frequencies_hz")
        if frequencies.ndim != 1 or not frequencies.size or (frequencies < 0).any():
            raise ValueError("frequencies_hz must be a nonempty vector of nonnegative values")
        return _transfer(frequencies, self.distance_m, self.delay_s, source_gain, receiver_gain)
