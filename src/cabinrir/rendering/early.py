"""Coherent direct and early reflected point transfers on a verified cabin."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import hypot, isclose
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from ..solvers._arrays import finite_numbers
from ..solvers._specular import Reflection, trace, trace_pairs, trace_triples
from .devices import _rotation
from .direct import DirectPath, _transfer

if TYPE_CHECKING:
    from ..geometry.shell import CabinShell

Vector = tuple[float, float, float]
Gain = Callable[[Vector, NDArray[np.float64]], ArrayLike]


@dataclass(frozen=True)
class FirstOrderDirectivity:
    """Ideal plane-wave pressure pattern about a device's local +X axis."""

    alpha: float = 0.5

    def __post_init__(self) -> None:
        weight = finite_numbers(self.alpha, "alpha")
        if weight.ndim or not 0 <= weight <= 1:
            raise ValueError("alpha must be a scalar between zero and one")
        object.__setattr__(self, "alpha", float(weight))

    def gain(self, bearing_xyz: ArrayLike, frequencies_hz: ArrayLike) -> float:
        """Return a signed, frequency-independent pressure gain for one local bearing."""
        vector = finite_numbers(bearing_xyz, "bearing_xyz")
        if vector.shape != (3,) or not isclose(length := hypot(*vector), 1, abs_tol=1e-8):
            raise ValueError("bearing_xyz must be a local unit vector")
        f = finite_numbers(frequencies_hz, "frequencies_hz")
        if f.ndim != 1 or not f.size or np.any(f <= 0):
            raise ValueError("frequencies_hz must be a nonempty vector of positive frequencies")
        cosine = float(vector[0]) / length
        return self.alpha + (1 - self.alpha) * cosine


@dataclass(frozen=True, eq=False)
class PathContribution:
    """The direct path has no reflection. Each transfer includes both pressure gains."""

    reflection: Reflection | None
    distance_m: float
    delay_s: float
    departure_xyz: Vector
    arrival_xyz: Vector
    transfer: NDArray[np.complex128]
    second_reflection: Reflection | None = None
    third_reflection: Reflection | None = None

    @property
    def reflections(self) -> tuple[Reflection, ...]:
        """Reflection points in physical order from source to receiver."""
        if self.reflection is None:
            return ()
        if self.second_reflection is None:
            return (self.reflection,)
        if self.third_reflection is None:
            return self.reflection, self.second_reflection
        return self.reflection, self.second_reflection, self.third_reflection


@dataclass(frozen=True, eq=False)
class EarlyResponse:
    """Individual visible paths and their complex sum in the requested frequency order."""

    frequencies_hz: NDArray[np.float64]
    paths: tuple[PathContribution, ...]
    total: NDArray[np.complex128]


def _check_settings(
    profile: MaterialProfile, air: Air, max_order: int, extended_reaction_tags: Sequence[str]
) -> tuple[str, ...]:
    if type(max_order) is not int or max_order not in (0, 1, 2, 3):
        raise ValueError("max_order must be 0, 1, 2 or 3")
    if not isinstance(profile, MaterialProfile) or not isinstance(air, Air):
        raise ValueError("expected a MaterialProfile and Air")
    if isinstance(extended_reaction_tags, (str, bytes)) or not isinstance(
        extended_reaction_tags, Sequence
    ):
        raise ValueError("extended_reaction_tags must be a sequence of surface tags")
    tags = tuple(extended_reaction_tags)
    if not tags:
        return ()
    if max_order == 0:
        raise ValueError("extended reaction requires at least one reflection order")
    selected = profile.exposed_tags(tags)
    if len(selected) != len(tags):
        raise ValueError("duplicate surface in extended_reaction_tags")
    for tag in selected:
        if not profile.surfaces[tag].supports_extended_reaction:
            raise ValueError(
                f"{tag}: extended reaction requires a porous layer or stack with a rigid termination"
            )
    return tuple(selected)


def early_response(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    profile: MaterialProfile,
    source: DeviceSpec,
    receiver: DeviceSpec,
    frequencies_hz: ArrayLike,
    air: Air = Air(),
    max_order: int = 1,
    extended_reaction_tags: Sequence[str] = (),
    source_gain: Gain | None = None,
    receiver_gain: Gain | None = None,
) -> EarlyResponse:
    """Evaluate a single pair through specular reflection order 0, 1, 2 or 3.

    Each gain function receives a local unit bearing and a frequency vector
    in Hz. It returns one pressure ratio or a vector in frequency order.
    The default is omnidirectional. Only tags in extended_reaction_tags use
    lateral propagation in porous layers. Requires the geometry extra at call time.
    """
    from ..solvers._cavity import verify_points

    tags = _check_settings(profile, air, max_order, extended_reaction_tags)
    if any(g is not None and not callable(g) for g in (source_gain, receiver_gain)):
        raise ValueError("directional gains must be callable")
    f = finite_numbers(frequencies_hz, "frequencies_hz").copy()
    if f.ndim != 1 or not f.size or not np.all(f > 0):
        raise ValueError("frequencies_hz must be a nonempty vector of positive frequencies")
    f.flags.writeable = False
    pair = DirectPath(source, receiver, c0=air.c0)
    verify_points(shell, spec, [source.position_m], [receiver.position_m], air.c0)
    return _evaluate_pair(
        shell,
        pair,
        profile,
        air,
        max_order,
        f,
        source_gain,
        receiver_gain,
        extended_reaction_tags=tags,
    )


def _evaluate_pair(
    shell: CabinShell,
    pair: DirectPath,
    profile: MaterialProfile,
    air: Air,
    max_order: int,
    f: NDArray[np.float64],
    source_gain: Gain | None = None,
    receiver_gain: Gain | None = None,
    *,
    extended_reaction_tags: tuple[str, ...] = (),
) -> EarlyResponse:
    """Evaluate one pair after checking the mesh and all endpoints in the batch."""
    source, receiver = pair.source, pair.receiver
    a = np.asarray(source.position_m, dtype=float)
    b = np.asarray(receiver.position_m, dtype=float)
    clear, reflections = trace(shell.mesh, shell.tags, a, b, direct_only=max_order == 0)
    paths: list[PathContribution] = []
    checked_tags: set[str] = set()

    def add(
        hits: tuple[Reflection, ...], length: float, departure: Vector, arrival: Vector
    ) -> None:
        delay = length / air.c0
        transfer = _transfer(
            f,
            length,
            delay,
            1 if source_gain is None else source_gain(departure, f),
            1 if receiver_gain is None else receiver_gain(arrival, f),
        )
        for reflection in hits:
            if reflection.tag not in checked_tags:
                profile.check_source_bands(reflection.tag, f)
                checked_tags.add(reflection.tag)
            transfer *= profile.surfaces[reflection.tag].specular_gain(
                f,
                incidence_cosine=reflection.incidence_cosine,
                air=air,
                extended_reaction=reflection.tag in extended_reaction_tags,
            )
        transfer.flags.writeable = False
        paths.append(
            PathContribution(
                hits[0] if hits else None,
                length,
                delay,
                departure,
                arrival,
                transfer,
                hits[1] if len(hits) >= 2 else None,
                hits[2] if len(hits) == 3 else None,
            )
        )

    if clear:
        add((), pair.distance_m, pair.departure_xyz, pair.arrival_xyz)
    start = _rotation(source)
    end = _rotation(receiver)
    sequences: list[tuple[Reflection, ...]] = [(bounce,) for bounce in reflections]
    if max_order >= 2:
        sequences.extend(trace_pairs(shell.mesh, shell.tags, a, b))
    if max_order == 3:
        sequences.extend(trace_triples(shell.mesh, shell.tags, a, b))
    for hits in sequences:
        first = np.asarray(hits[0].point_m) - a
        last = np.asarray(hits[-1].point_m) - b
        d1, d2 = float(np.linalg.norm(first)), float(np.linalg.norm(last))
        departure = tuple(start.apply(first / d1, inverse=True).tolist())
        arrival = tuple(end.apply(last / d2, inverse=True).tolist())
        length = d1 + d2
        for left, right in pairwise(hits):
            length += float(np.linalg.norm(np.subtract(left.point_m, right.point_m)))
        add(hits, length, departure, arrival)

    with np.errstate(over="ignore", invalid="ignore"):
        total = sum((p.transfer for p in paths), np.zeros(f.size, dtype=np.complex128))
    if not np.isfinite(total).all():
        raise ValueError("nonfinite early transfer")
    total.flags.writeable = False
    return EarlyResponse(f, tuple(paths), total)
