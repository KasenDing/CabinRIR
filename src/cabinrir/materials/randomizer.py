"""Select complete, frequency-checked constructions from material profiles."""

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from random import Random
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from .library import (
    MaterialProfile,
    MaterialSource,
    MaterialSpec,
    _frequency_grid,
    _load_donor,
    _MaterialRecords,
)
from .models import Air, _positive

# Stable draw order. Surfaces in a row share one candidate, including its scattering.
_ZONES = {
    "glass": ("glass_windshield", "glass_side_rear"),
    "seats": ("seat_fabric", "seat_leather"),
    "headliner": ("headliner",),
    "carpet": ("carpet",),
    "dashboard_trim": ("dashboard_trim",),
    "door_panel": ("door_panel",),
    "occupant": ("occupant",),
}
_ZONE_FOR = {tag: zone for zone, tags in _ZONES.items() for tag in tags}


def _load_for_surface(path: Path, tag: str) -> _MaterialRecords:
    """Read a full profile or exactly the inspected surface's complete zone."""
    return _load_donor(path, set(_ZONES[_ZONE_FOR[tag]]))


def _load_patch_profile(base: MaterialProfile, path: Path, tag: str) -> MaterialProfile:
    """Resolve a patch for replay. The renderer checks frequency limits at each hit."""
    if tag not in _ZONE_FOR:
        raise ValueError(f"unknown material patch tag {tag!r}")
    try:
        records = _load_for_surface(path, tag)
    except (ValueError, ArithmeticError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if records.surfaces.keys() == base.surfaces.keys():
        # Keep full profiles intact, including their original source IDs.
        return MaterialProfile(sources=records.sources, surfaces=records.surfaces)
    indices = dict.fromkeys(_ZONES, 0)
    indices[_ZONE_FOR[tag]] = 1
    return _assemble_profile((base, records), indices)


def _linked_zones(groups: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    """Validate disjoint groups and put their members in the fixed draw order."""
    if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes, bytearray)):
        raise ValueError("linked_zones must be a sequence of zone groups")
    result = []
    seen: set[str] = set()
    for i, group in enumerate(groups):
        if (
            not isinstance(group, Sequence)
            or isinstance(group, (str, bytes, bytearray))
            or len(group) < 2
        ):
            raise ValueError(f"linked_zones[{i}] requires at least two zones")
        for zone in group:
            if not isinstance(zone, str) or zone not in _ZONES:
                raise ValueError(
                    f"linked_zones[{i}]: unknown zone {zone!r}. Choose from {', '.join(_ZONES)}"
                )
            if zone in seen:
                raise ValueError(f"linked_zones[{i}]: repeated zone {zone!r}")
            seen.add(zone)
        result.append(tuple(zone for zone in _ZONES if zone in group))
    return tuple(result)


def _zone_candidates(
    selections: Mapping[str, Sequence[int]], count: int, groups: tuple[tuple[str, ...], ...]
) -> Mapping[str, tuple[int, ...]]:
    """Keep original profile indices in input order, with one choice set per draw."""
    if not isinstance(selections, Mapping):
        raise ValueError("zone_candidates must map zones to profile indices")
    result = {}
    for zone, indices in selections.items():
        if zone not in _ZONES:
            raise ValueError(f"unknown zone {zone!r}. Choose from {', '.join(_ZONES)}")
        if (
            not isinstance(indices, Sequence)
            or isinstance(indices, (str, bytes, bytearray))
            or not indices
            or any(type(i) is not int or not 0 <= i < count for i in indices)
        ):
            raise ValueError(f"{zone} requires profile indices from 0 to {count - 1}")
        if len(set(indices)) != len(indices):
            raise ValueError(f"{zone} has repeated profile indices")
        result[zone] = tuple(sorted(indices))
    for group in groups:
        if len({result[zone] for zone in group if zone in result}) > 1:
            raise ValueError(f"linked zones {group} require the same candidate indices")
    return MappingProxyType(result)


def _numeric_fields(value: object, path: str = "") -> Iterator[tuple[str, float]]:
    """Visit numeric fields in the public profile representation, including ordered layers."""
    if type(value) in (int, float):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _numeric_fields(item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _numeric_fields(item, f"{path}.{index}")


def _limits(limits: Mapping[str, Sequence[float]]) -> dict[str, tuple[float, float]]:
    if not isinstance(limits, Mapping):
        raise ValueError("limits must map surface fields to inclusive intervals")
    result = {}
    for path, interval in limits.items():
        if not isinstance(path, str) or not path:
            raise ValueError("limits require nonempty surface field names")
        if (
            not isinstance(interval, Sequence)
            or isinstance(interval, (str, bytes, bytearray))
            or len(interval) != 2
        ):
            raise ValueError(f"limits for {path} require two endpoints")
        low, high = (_positive(f"limit for {path}", x, allow_zero=True) for x in interval)
        if low > high:
            raise ValueError(f"lower limit for {path} exceeds upper limit")
        result[path] = (low, high)
    return result


_Tables = Mapping[tuple[str, ...], Collection[Sequence[float]]]


def _allowed_combinations(tables: _Tables, groups: tuple[tuple[str, ...], ...]) -> _Tables:
    """Freeze exact SI rows and ensure every draw preserves the checked combinations."""
    if not isinstance(tables, Mapping):
        raise ValueError("allowed_combinations must map tuples of fields to rows")
    leaders = {zone: group[0] for group in groups for zone in group}
    draw = {tag: leaders.get(zone, zone) for tag, zone in _ZONE_FOR.items()}
    seen: set[frozenset[str]] = set()
    result = {}
    for fields, rows in tables.items():
        if (
            not isinstance(fields, tuple)
            or len(fields) < 2
            or not all(isinstance(path, str) and path for path in fields)
            or len(set(fields)) != len(fields)
        ):
            raise ValueError(
                f"allowed_combinations requires at least two distinct field names, got {fields!r}"
            )
        if frozenset(fields) in seen:
            raise ValueError(f"duplicate combination fields {fields}")
        seen.add(frozenset(fields))
        try:
            zones = {draw[path.partition(".")[0]] for path in fields}
        except KeyError as exc:
            raise ValueError(f"unknown surface {exc} in {fields}") from exc
        if len(zones) != 1:
            raise ValueError(f"{fields} span independent draws. Use linked_zones or --link-zones")
        if not isinstance(rows, Collection) or isinstance(rows, Mapping) or len(rows) == 0:
            raise ValueError(f"expected at least one combination for {fields}")
        allowed = set()
        for i, row in enumerate(rows):
            if (
                not isinstance(row, Sequence)
                or isinstance(row, (str, bytes, bytearray))
                or len(row) != len(fields)
            ):
                raise ValueError(f"combination {i} requires one value per field in {fields}")
            allowed.add(
                tuple(
                    _positive(f"combination {i} for {path}", value, allow_zero=True)
                    for path, value in zip(fields, row, strict=True)
                )
            )
        result[fields] = frozenset(allowed)
    return MappingProxyType(result)


@dataclass(frozen=True, kw_only=True)
class MaterialBounds:
    """Ordered candidate profiles and the frequency grid required of every construction.

    Optional inclusive SI limits apply to every eligible candidate. Use dot-separated
    fields below "surfaces", e.g. "carpet.model.layers.0.thickness".
    allowed_combinations maps tuples of such fields to exact SI rows.
    Fields in a row must share a draw. Rows never set sampling weights.
    Each group in linked_zones shares the candidate drawn for its earliest
    zone in the fixed order, e.g. (("seats", "headliner", "carpet"),).
    zone_candidates restricts a zone or its whole linked group to zero-based
    profile indices. Unrestricted zones use all profiles. The caller is responsible
    for selecting compatible assemblies and checking the underlying evidence.
    """

    profiles: Sequence[MaterialProfile]
    frequencies_hz: ArrayLike
    air: Air = Air()
    limits: Mapping[str, Sequence[float]] = field(default_factory=dict)
    linked_zones: Sequence[Sequence[str]] = ()
    allowed_combinations: _Tables = field(default_factory=dict)
    zone_candidates: Mapping[str, Sequence[int]] = field(default_factory=dict)

    def profile_indices(self, tag: str) -> Sequence[int]:
        """Eligible input rows for a surface, including any linked zone's restriction."""
        if not isinstance(tag, str) or tag not in _ZONE_FOR:
            raise ValueError(f"unknown surface tag {tag!r}")
        zone = _ZONE_FOR[tag]
        group = next((g for g in self.linked_zones if zone in g), (zone,))
        for member in group:
            if member in self.zone_candidates:
                return self.zone_candidates[member]
        return range(len(self.profiles))

    def __post_init__(self) -> None:
        if not isinstance(self.profiles, Sequence) or not self.profiles:
            raise ValueError("profiles must be a nonempty ordered sequence of MaterialProfile")
        profiles = tuple(self.profiles)
        if not all(isinstance(profile, MaterialProfile) for profile in profiles):
            raise ValueError("profiles must contain only MaterialProfile instances")
        if not isinstance(self.air, Air):
            raise ValueError("air must be an Air instance")
        grid = _frequency_grid(self.frequencies_hz)
        limits = _limits(self.limits)
        groups = _linked_zones(self.linked_zones)
        tables = _allowed_combinations(self.allowed_combinations, groups)
        selections = _zone_candidates(self.zone_candidates, len(profiles), groups)
        object.__setattr__(self, "linked_zones", groups)
        object.__setattr__(self, "zone_candidates", selections)
        required = dict.fromkeys(limits)
        for fields in tables:
            required.update(dict.fromkeys(fields))
        eligible = {
            path: frozenset(self.profile_indices(path.partition(".")[0])) for path in required
        }

        # Reject invalid candidates once, before any seed can select a partial profile.
        for index, profile in enumerate(profiles):
            if required:
                values = dict(_numeric_fields(profile.to_dict()["surfaces"]))
                for path, candidates in eligible.items():
                    if index not in candidates:
                        continue
                    if path not in values:
                        raise ValueError(f"profiles[{index}].{path}: expected a numeric field")
                for path, (low, high) in limits.items():
                    if index not in eligible[path]:
                        continue
                    value = values[path]
                    if not low <= value <= high:
                        raise ValueError(
                            f"profiles[{index}].{path}: {value} outside [{low}, {high}]"
                        )
                for fields, allowed in tables.items():
                    # The table validator requires every column to share one draw.
                    if index not in eligible[fields[0]]:
                        continue
                    row = tuple(values[path] for path in fields)
                    if row not in allowed:
                        raise ValueError(
                            f"profiles[{index}]: {row} is not an allowed combination for {fields}"
                        )
            try:
                _check_profile_grid(profile, grid, self.air)
            except ValueError as exc:
                raise ValueError(f"profiles[{index}].{exc}") from exc
        object.__setattr__(self, "limits", MappingProxyType(limits))
        object.__setattr__(self, "allowed_combinations", tables)
        object.__setattr__(self, "profiles", profiles)
        object.__setattr__(self, "frequencies_hz", tuple(grid.tolist()))


def _check_profile_grid(profile: MaterialProfile, grid: ArrayLike, air: Air) -> None:
    for tag, surface in profile.surfaces.items():
        profile.check_source_bands(tag, grid)
        try:
            alpha = surface.model.absorption(grid, air=air)
            if not np.all((0 <= alpha) & (alpha <= 1)):
                raise ValueError("absorption must be finite and in [0, 1]")
        except (ArithmeticError, ValueError) as exc:
            raise ValueError(f"{tag}: {exc}") from exc


_Donor = MaterialProfile | str | Path


def compose_material_profile(
    base: MaterialProfile,
    donor: _Donor,
    *,
    zones: Sequence[str],
    frequencies_hz: ArrayLike,
    air: Air = Air(),
    additional_donors: Sequence[tuple[_Donor, Sequence[str]]] = (),
) -> MaterialProfile:
    """Take disjoint zones from donors and keep the others from base (p0).

    After donor (p1), supply (donor, zones) pairs in source order (p2, p3, ...).
    Each file can contain exactly its selected zones or a complete profile.
    Only the final constructions need to cover the requested grid.
    """
    if not isinstance(base, MaterialProfile):
        raise ValueError("base must be a MaterialProfile")
    if not isinstance(air, Air):
        raise ValueError("air must be an Air instance")
    if not isinstance(additional_donors, Sequence) or isinstance(
        additional_donors, (str, bytes, bytearray)
    ):
        raise ValueError("additional_donors must be a sequence of (donor, zones) pairs")
    indices = dict.fromkeys(_ZONES, 0)
    profiles: list[_MaterialRecords] = [base]
    for index, pair in enumerate(((donor, zones), *additional_donors), start=1):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"p{index} requires a (donor, zones) pair")
        source, names = pair
        if not isinstance(source, _Donor):
            raise ValueError(f"p{index} donor must be a MaterialProfile or a JSON file path")
        if (
            not isinstance(names, Sequence)
            or isinstance(names, (str, bytes, bytearray))
            or not names
        ):
            raise ValueError(f"p{index} zones must be a nonempty sequence of zone names")
        selected: set[str] = set()
        for zone in names:
            if not isinstance(zone, str) or zone not in _ZONES:
                raise ValueError(f"unknown zone {zone!r}. Choose from {', '.join(_ZONES)}")
            if indices[zone]:
                raise ValueError(
                    f"repeated zone {zone!r} in p{index}, already assigned to p{indices[zone]}"
                )
            indices[zone] = index
            selected.update(_ZONES[zone])
        try:
            records = (
                source if isinstance(source, MaterialProfile) else _load_donor(source, selected)
            )
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{source}: {exc}") from exc
        profiles.append(records)
    result = _assemble_profile(profiles, indices)
    _check_profile_grid(result, _frequency_grid(frequencies_hz), air)
    return result


def sample_material_profile(seed: int, *, bounds: MaterialBounds) -> MaterialProfile:
    """Draw a candidate per zone, sharing indices only within explicitly linked groups."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(bounds, MaterialBounds):
        raise ValueError("bounds must be a MaterialBounds instance")
    rng = Random(seed)
    # Preserve all seven original draws. Redraw only excluded indices. Give
    # each zone its own stream so changing a subset cannot shift later choices.
    indices = {zone: rng.randrange(len(bounds.profiles)) for zone in _ZONES}
    if bounds.zone_candidates:
        for zone, tags in _ZONES.items():
            redraw_seed = rng.getrandbits(128)
            choices = bounds.profile_indices(tags[0])
            if indices[zone] not in choices:
                indices[zone] = Random(redraw_seed).choice(choices)
    for group in bounds.linked_zones:
        for zone in group[1:]:
            indices[zone] = indices[group[0]]
    return _assemble_profile(bounds.profiles, indices)


def _assemble_profile(
    profiles: Sequence[_MaterialRecords], indices: Mapping[str, int]
) -> MaterialProfile:
    sources: dict[str, MaterialSource] = {}
    surfaces: dict[str, MaterialSpec] = {}
    for zone, tags in _ZONES.items():
        index = indices[zone]
        profile = profiles[index]
        # A local source ID can denote different records in different profiles.
        prefix = f"p{index}."
        for tag in tags:
            spec = profile.surfaces[tag]
            for key in spec.source_ids():
                sources[prefix + key] = profile.sources[key]
            surfaces[tag] = replace(
                spec,
                model_source=prefix + spec.model_source,
                scattering_source=prefix + spec.scattering_source,
                backing_source=prefix + spec.backing_source if spec.backing_source else None,
            )
    return MaterialProfile(sources=sources, surfaces=surfaces)
