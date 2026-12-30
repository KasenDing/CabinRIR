"""Draw complete, frequency-checked constructions from a finite set of profiles."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real
from random import Random

import numpy as np
from numpy.typing import ArrayLike

from .library import MaterialProfile, MaterialSource, MaterialSpec
from .models import Air

# Stable draw order. Surfaces in a row share one candidate, including its scattering.
_ZONES = (
    ("glass_windshield", "glass_side_rear"),
    ("seat_fabric", "seat_leather"),
    ("headliner",),
    ("carpet",),
    ("dashboard_trim",),
    ("door_panel",),
    ("occupant",),
)


@dataclass(frozen=True, kw_only=True)
class MaterialBounds:
    """Ordered candidate profiles and the frequency grid required of every construction.

    A zone can take exactly the values in these profiles. The caller is responsible
    for selecting compatible assemblies and checking the underlying evidence.
    """

    profiles: Sequence[MaterialProfile]
    frequencies_hz: ArrayLike
    air: Air = Air()

    def __post_init__(self) -> None:
        if not isinstance(self.profiles, Sequence) or not self.profiles:
            raise ValueError("profiles must be a nonempty ordered sequence of MaterialProfile")
        profiles = tuple(self.profiles)
        if not all(isinstance(profile, MaterialProfile) for profile in profiles):
            raise ValueError("profiles must contain only MaterialProfile instances")
        if not isinstance(self.air, Air):
            raise ValueError("air must be an Air instance")
        # Keep a boolean in a mixed list from being promoted to 1 Hz.
        grid = np.asarray(self.frequencies_hz, dtype=object)
        if (
            grid.ndim != 1
            or not grid.size
            or any(isinstance(f, bool) or not isinstance(f, Real) for f in grid)
        ):
            raise ValueError("frequencies_hz must be a nonempty sequence of numbers")
        try:
            frequencies = tuple(float(f) for f in grid)
        except OverflowError as exc:
            raise ValueError("frequencies_hz must be finite") from exc
        if not all(isfinite(f) and f > 0 for f in frequencies):
            raise ValueError("frequencies_hz must be finite and positive")

        # Reject invalid candidates once, before any seed can select a partial profile.
        for index, profile in enumerate(profiles):
            for tag, surface in profile.surfaces.items():
                try:
                    alpha = surface.model.absorption(frequencies, air=self.air)
                    if not np.all((0 <= alpha) & (alpha <= 1)):
                        raise ValueError("absorption must be finite and in [0, 1]")
                except ValueError as exc:
                    raise ValueError(f"profiles[{index}].{tag}: {exc}") from exc
        object.__setattr__(self, "profiles", profiles)
        object.__setattr__(self, "frequencies_hz", frequencies)


def sample_material_profile(seed: int, *, bounds: MaterialBounds) -> MaterialProfile:
    """Draw one candidate index per zone. The cabin geometry selects the exposed seat trim."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(bounds, MaterialBounds):
        raise ValueError("bounds must be a MaterialBounds instance")
    rng = Random(seed)
    sources: dict[str, MaterialSource] = {}
    surfaces: dict[str, MaterialSpec] = {}
    for tags in _ZONES:
        index = rng.randrange(len(bounds.profiles))
        profile = bounds.profiles[index]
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
