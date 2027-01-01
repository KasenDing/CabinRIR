"""Resolve channel patterns once and retain enough information for replay."""

from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from ..solvers._directivity import FirstOrderDirectivity, first_order_patterns
from .early_band import Pattern
from .sofa import Role, SofaDirectivity, SofaPhaseCenter, load_sofa_directivity

PatternFiles = Sequence[str | Path | None]
PhaseCenters = Sequence[SofaPhaseCenter | None]


def load_patterns(
    paths: PatternFiles | None,
    alpha: Sequence[float | None] | None,
    count: int,
    role: Role,
    max_angle_deg: float | None,
    centers: PhaseCenters | None,
) -> tuple[list[Pattern], list[str | None]]:
    """Load each pattern once per role and retain its checksum without local paths."""
    if paths is None:
        paths = [None] * count
    if (
        isinstance(paths, str)
        or not isinstance(paths, Sequence)
        or len(paths) != count
        or any(p is not None and not isinstance(p, (str, Path)) for p in paths)
    ):
        raise ValueError(f"expected one SOFA path or None per {role}")
    if centers is None:
        centers = [None] * count
    if (
        not isinstance(centers, Sequence)
        or len(centers) != count
        or any(c is not None and not isinstance(c, SofaPhaseCenter) for c in centers)
    ):
        raise ValueError(f"expected one SofaPhaseCenter or None per {role}")
    ideal = first_order_patterns(alpha, count, role)
    cache: dict[Path, tuple[SofaDirectivity, str]] = {}
    patterns: list[Pattern] = []
    digests: list[str | None] = []
    for i, (entry, directivity, center) in enumerate(zip(paths, ideal, centers, strict=True)):
        if entry is None:
            if center is not None:
                raise ValueError(f"{role} {i} phase center requires a SOFA file")
            patterns.append(directivity)
            digests.append(None)
            continue
        if directivity is not None:
            raise ValueError(f"{role} {i} cannot specify both SOFA and alpha")
        path = Path(entry)
        if path not in cache:
            digest = sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                stream.seek(0)
                try:
                    pattern = load_sofa_directivity(stream, role=role, max_angle_deg=max_angle_deg)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{role} {i} SOFA {path}: {exc}") from exc
            cache[path] = pattern, digest.hexdigest()
        pattern, checksum = cache[path]
        patterns.append(pattern if center is None else replace(pattern, phase_center=center))
        digests.append(checksum)
    return patterns, digests


def pattern_metadata(
    sources: Sequence[Pattern],
    max_angle_deg: float | None,
    receivers: Sequence[Pattern] = (),
) -> dict[str, object]:
    """Encode only the active channel weights and angular interpolation policy."""
    metadata: dict[str, object] = {}
    channels = (("source", sources), ("receiver", receivers))
    for role, patterns in channels:
        if any(isinstance(p, FirstOrderDirectivity) for p in patterns):
            metadata[f"{role}_alpha"] = [
                p.alpha if isinstance(p, FirstOrderDirectivity) else None for p in patterns
            ]
    if max_angle_deg is not None:
        policy: dict[str, object] = {
            "method": "complex_linear_azimuth_elevation",
            "max_angle_deg": float(max_angle_deg),
        }
        for role, patterns in channels:
            centers = [p.phase_center if isinstance(p, SofaDirectivity) else None for p in patterns]
            if any(centers):
                policy["method"] = "phase_aligned_complex_linear_azimuth_elevation"
                policy[f"{role}_phase_centers"] = [
                    {"offset_m": list(c.offset_m), "c0": c.c0} if c else None for c in centers
                ]
        metadata["sofa_interpolation"] = policy
    return metadata
