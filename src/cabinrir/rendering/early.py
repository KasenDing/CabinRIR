"""Coherent direct and early reflected point transfers on a verified cabin."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from ..solvers._arrays import finite_numbers
from ..solvers._directivity import FirstOrderDirectivity as FirstOrderDirectivity
from ..solvers._specular import _DISTANCE_M, Reflection, trace, trace_pairs, trace_triples
from ..surfaces import SURFACE_TAGS
from .devices import _rotation
from .direct import DirectPath, _transfer

if TYPE_CHECKING:
    from ..geometry.shell import CabinShell

Vector = tuple[float, float, float]
Gain = Callable[[Vector, NDArray[np.float64]], ArrayLike]


@dataclass(frozen=True)
class MaterialPatch:
    """Select a material in a closed cabin-frame box and optionally override its reaction."""

    surface_tag: str
    material_tag: str
    lower_m: Vector
    upper_m: Vector
    profile: MaterialProfile | None = field(default=None, kw_only=True)
    reaction: Literal["local", "extended"] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for tag in (self.surface_tag, self.material_tag):
            if not isinstance(tag, str) or tag not in SURFACE_TAGS:
                raise ValueError(f"unknown material patch tag {tag!r}")
        if self.profile is not None and not isinstance(self.profile, MaterialProfile):
            raise ValueError("material patch profile must be a MaterialProfile")
        if self.reaction is not None and (
            not isinstance(self.reaction, str) or self.reaction not in ("local", "extended")
        ):
            raise ValueError("material patch reaction must be local or extended")
        if self.surface_tag == self.material_tag and self.profile is None and self.reaction is None:
            raise ValueError("material patch requires a different tag, second profile or reaction")
        for name in ("lower_m", "upper_m"):
            point = finite_numbers(getattr(self, name), f"material patch {name}")
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError(f"material patch {name} must be a finite XYZ triple in meters")
            object.__setattr__(self, name, tuple(point.tolist()))
        if any(lo >= hi for lo, hi in zip(self.lower_m, self.upper_m, strict=True)):
            raise ValueError("material patch requires lower_m < upper_m on every axis")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaterialPatch:
        """Replay a patch from early RIR metadata, including legacy single-profile runs."""
        if not isinstance(data, dict):
            raise ValueError("material patch must be a JSON object")
        fields = data.copy()
        if "reaction" in fields and fields["reaction"] is None:
            raise ValueError("omit material patch reaction to inherit the tag setting")
        if "profile" in fields:
            fields["profile"] = MaterialProfile.from_dict(fields["profile"])
        try:
            return cls(**fields)
        except TypeError as exc:
            raise ValueError(f"invalid material patch fields: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        """Keep the patch profile separate from the base profile's source IDs."""
        data = {
            "surface_tag": self.surface_tag,
            "material_tag": self.material_tag,
            "lower_m": list(self.lower_m),
            "upper_m": list(self.upper_m),
        }
        if self.profile is not None:
            data["profile"] = self.profile.to_dict()
        if self.reaction is not None:
            data["reaction"] = self.reaction
        return data

    def _extended(self, tags: Sequence[str]) -> bool:
        """Inherit the applied material's tag setting unless explicitly overridden."""
        if self.reaction is None:
            return self.material_tag in tags
        return self.reaction == "extended"

    def covers(self, hit: Reflection) -> bool:
        """Include points on the box boundary within the trace tolerance."""
        return hit.tag == self.surface_tag and all(
            lo - _DISTANCE_M <= x <= hi + _DISTANCE_M
            for x, lo, hi in zip(hit.point_m, self.lower_m, self.upper_m, strict=True)
        )

    def area_m2(self, shell: CabinShell, *, spec: CabinSpec, c0: float = 343.0) -> float:
        """Measure the exposed surface inside the nominal box, without hit tolerance.

        Requires the geometry extra. An absent tag or a point or edge contact
        contributes zero. The material assigned to a hit does not affect area.
        """
        from ..geometry._coverage import patch_area_m2

        return patch_area_m2(shell, spec, self.surface_tag, self.lower_m, self.upper_m, c0)


@dataclass(frozen=True, eq=False)
class PathContribution:
    """Material tags follow the reflections. patch_hits indexes them from zero."""

    reflection: Reflection | None
    distance_m: float
    delay_s: float
    departure_xyz: Vector
    arrival_xyz: Vector
    transfer: NDArray[np.complex128]
    second_reflection: Reflection | None = None
    third_reflection: Reflection | None = None
    material_tags: tuple[str, ...] = ()
    patch_hits: tuple[int, ...] = ()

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
    profile: MaterialProfile,
    air: Air,
    max_order: int,
    extended_reaction_tags: Sequence[str],
    material_patch: MaterialPatch | None = None,
) -> tuple[str, ...]:
    if type(max_order) is not int or max_order not in (0, 1, 2, 3):
        raise ValueError("max_order must be 0, 1, 2 or 3")
    if not isinstance(profile, MaterialProfile) or not isinstance(air, Air):
        raise ValueError("expected a MaterialProfile and Air")
    tags = profile._extended_tags(extended_reaction_tags)
    if tags and max_order == 0:
        raise ValueError("extended reaction requires at least one reflection order")
    if material_patch is not None:
        if not isinstance(material_patch, MaterialPatch):
            raise ValueError("expected a MaterialPatch")
        if max_order == 0:
            raise ValueError("material patch requires at least one reflection order")
        if material_patch._extended(tags):
            selected = material_patch.profile or profile
            selected._extended_tags([material_patch.material_tag])
    return tags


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
    material_patch: MaterialPatch | None = None,
    source_gain: Gain | None = None,
    receiver_gain: Gain | None = None,
) -> EarlyResponse:
    """Evaluate a single pair through specular reflection order 0, 1, 2 or 3.

    Each gain function receives a local unit bearing and a frequency vector
    in Hz. It returns one pressure ratio or a vector in frequency order.
    The default is omnidirectional. A patch can override the applied material's
    extended_reaction_tags setting without changing the geometric hit.
    Requires the geometry extra.
    """
    from ..solvers._cavity import verify_points

    tags = _check_settings(profile, air, max_order, extended_reaction_tags, material_patch)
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
        material_patch=material_patch,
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
    material_patch: MaterialPatch | None = None,
) -> EarlyResponse:
    """Evaluate one pair after checking the mesh and all endpoints in the batch."""
    source, receiver = pair.source, pair.receiver
    a = np.asarray(source.position_m, dtype=float)
    b = np.asarray(receiver.position_m, dtype=float)
    clear, reflections = trace(shell.mesh, shell.tags, a, b, direct_only=max_order == 0)
    paths: list[PathContribution] = []
    checked_tags: set[tuple[bool, str]] = set()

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
        materials = []
        patch_hits = []
        for index, reflection in enumerate(hits):
            tag = reflection.tag
            selected = profile
            if material_patch is not None and material_patch.covers(reflection):
                patch_hits.append(index)
                tag = material_patch.material_tag
                selected = material_patch.profile or profile
                extended = material_patch._extended(extended_reaction_tags)
            else:
                extended = tag in extended_reaction_tags
            materials.append(tag)
            key = (selected is profile, tag)
            if key not in checked_tags:
                selected.check_source_bands(tag, f)
                checked_tags.add(key)
            transfer *= selected.surfaces[tag].specular_gain(
                f,
                incidence_cosine=reflection.incidence_cosine,
                air=air,
                extended_reaction=extended,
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
                material_tags=tuple(materials),
                patch_hits=tuple(patch_hits),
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
