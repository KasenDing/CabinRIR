"""Normal-incidence energy inputs for the CPU solver, independent of its backend."""

from collections.abc import Iterable
from math import isfinite

from ..materials import Air, MaterialProfile


def octave_centers(sample_rate_hz: int) -> list[int]:
    """Native pyroomacoustics centers, including the outer bands."""
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    return [125 * 2**i for i in range(7 if sample_rate_hz == 16000 else 8)]


def resolve_profile_bands(
    profile: MaterialProfile,
    tags: Iterable[str],
    sample_rate_hz: int,
    *,
    air: Air = Air(),
) -> dict[str, dict[str, list[float]]]:
    """Resolve only exposed materials. Report all unsupported centers in one error."""
    centers = octave_centers(sample_rate_hz)
    if not isinstance(profile, MaterialProfile) or not isinstance(air, Air):
        raise ValueError("expected a MaterialProfile and Air")
    if isinstance(tags, str):
        raise ValueError("expected a sequence of surface tags")
    used = set()
    for tag in tags:
        if not isinstance(tag, str) or tag not in profile.surfaces:
            raise ValueError(f"unknown surface tag {tag!r}")
        used.add(tag)
    if not used:
        raise ValueError("expected one or more known surface tags")
    result = {}
    problems = []
    for tag in sorted(used):
        surface = profile.surfaces[tag]
        absorption = []
        for hz in centers:
            try:
                value = float(surface.model.absorption([hz], air=air)[0])
                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("absorption must be finite and in [0, 1]")
                absorption.append(value)
            except ValueError as exc:
                problems.append(f"{tag} at {hz} Hz ({exc})")
        result[tag] = {"absorption": absorption, "scattering": [surface.scattering] * len(centers)}
    if problems:
        raise ValueError("Unsupported material bands\n" + "\n".join(problems))
    return result
