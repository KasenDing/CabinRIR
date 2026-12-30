"""Coherent direct and first-order point transfers on a verified cabin."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from ..solvers._arrays import finite_numbers
from ..solvers._specular import Reflection, trace
from .devices import _rotation
from .direct import DirectPath, _transfer

if TYPE_CHECKING:
    from ..geometry.shell import CabinShell

Vector = tuple[float, float, float]
Gain = Callable[[Vector, NDArray[np.float64]], ArrayLike]


@dataclass(frozen=True, eq=False)
class PathContribution:
    """The direct path has no reflection. Each transfer includes both pressure gains."""

    reflection: Reflection | None
    distance_m: float
    delay_s: float
    departure_xyz: Vector
    arrival_xyz: Vector
    transfer: NDArray[np.complex128]


@dataclass(frozen=True, eq=False)
class EarlyResponse:
    """Individual visible paths and their complex sum in the requested frequency order."""

    frequencies_hz: NDArray[np.float64]
    paths: tuple[PathContribution, ...]
    total: NDArray[np.complex128]


def early_response(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    profile: MaterialProfile,
    source: DeviceSpec,
    receiver: DeviceSpec,
    frequencies_hz: ArrayLike,
    air: Air = Air(),
    source_gain: Gain | None = None,
    receiver_gain: Gain | None = None,
) -> EarlyResponse:
    """Evaluate a single pair with at most one specular bounce per path.

    Each gain function receives a local unit bearing and a frequency vector
    in Hz. It returns one pressure ratio or a vector in frequency order.
    The default is omnidirectional. Requires the geometry extra at call time.
    """
    from ..solvers._cavity import verify_points

    if not isinstance(profile, MaterialProfile) or not isinstance(air, Air):
        raise ValueError("expected a MaterialProfile and Air")
    if any(g is not None and not callable(g) for g in (source_gain, receiver_gain)):
        raise ValueError("directional gains must be callable")
    f = finite_numbers(frequencies_hz, "frequencies_hz").copy()
    if f.ndim != 1 or not f.size or not np.all(f > 0):
        raise ValueError("frequencies_hz must be a nonempty vector of positive frequencies")
    f.flags.writeable = False
    pair = DirectPath(source, receiver, c0=air.c0)
    sources, receivers = verify_points(
        shell, spec, [source.position_m], [receiver.position_m], air.c0
    )
    a, b = sources[0], receivers[0]
    clear, reflections = trace(shell.mesh, shell.tags, a, b)
    paths: list[PathContribution] = []

    def add(
        reflection: Reflection | None, length: float, departure: Vector, arrival: Vector
    ) -> None:
        delay = length / air.c0
        transfer = _transfer(
            f,
            length,
            delay,
            1 if source_gain is None else source_gain(departure, f),
            1 if receiver_gain is None else receiver_gain(arrival, f),
        )
        if reflection is not None:
            transfer *= profile.surfaces[reflection.tag].specular_gain(
                f, incidence_cosine=reflection.incidence_cosine, air=air
            )
        transfer.flags.writeable = False
        paths.append(PathContribution(reflection, length, delay, departure, arrival, transfer))

    if clear:
        add(None, pair.distance_m, pair.departure_xyz, pair.arrival_xyz)
    start = _rotation(source)
    end = _rotation(receiver)
    for bounce in reflections:
        point = np.asarray(bounce.point_m)
        first, last = point - a, point - b
        d1, d2 = float(np.linalg.norm(first)), float(np.linalg.norm(last))
        departure = tuple(start.apply(first / d1, inverse=True).tolist())
        arrival = tuple(end.apply(last / d2, inverse=True).tolist())
        add(bounce, d1 + d2, departure, arrival)

    with np.errstate(over="ignore", invalid="ignore"):
        total = sum((p.transfer for p in paths), np.zeros(f.size, dtype=np.complex128))
    if not np.isfinite(total).all():
        raise ValueError("nonfinite early transfer")
    total.flags.writeable = False
    return EarlyResponse(f, tuple(paths), total)
