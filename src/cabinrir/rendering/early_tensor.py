"""Build a reproducible, filtered early response for HDF5 and microphone rendering."""

from collections.abc import Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from ..solvers._directivity import first_order_patterns
from ..solvers.rir_tensor import RIRTensor
from . import _early_signal as signal
from .early import FirstOrderDirectivity, MaterialPatch, _check_settings
from .early_band import Pattern, directional_impulses
from .sofa import Role, SofaDirectivity, SofaPhaseCenter, load_sofa_directivity

PatternFiles = Sequence[str | Path | None]
PhaseCenters = Sequence[SofaPhaseCenter | None]


def _patterns(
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


def early_rir_tensor(
    spec: CabinSpec,
    *,
    profile: MaterialProfile,
    sources: Sequence[DeviceSpec],
    receivers: Sequence[DeviceSpec],
    sample_rate_hz: int,
    seed: int,
    source_sofa: PatternFiles | None = None,
    receiver_sofa: PatternFiles | None = None,
    sofa_max_angle_deg: float | None = None,
    source_phase_centers: PhaseCenters | None = None,
    receiver_phase_centers: PhaseCenters | None = None,
    source_alpha: Sequence[float | None] | None = None,
    receiver_alpha: Sequence[float | None] | None = None,
    seats: bool = False,
    occupants: bool = False,
    max_order: int = 1,
    extended_reaction_tags: Sequence[str] = (),
    material_patch: MaterialPatch | None = None,
    air: Air = Air(),
    design_band_hz: tuple[int, int] = signal.DESIGN_BAND_HZ,
) -> RIRTensor:
    """Build a trimmed cabin and return its forward, early-only digital responses.

    Set a SOFA file or an ideal first-order alpha per physical channel.
    Leave both entries at None for an omnidirectional device. Set
    sofa_max_angle_deg to enable bounded ring interpolation for both roles.
    Optionally supply one local SofaPhaseCenter or None per channel. The
    returned float32 weights include the 15 ms filter delay. Sample zero is
    the start of the digital drive. No diffuse tail or low modes are present.
    """
    from ..geometry.interior import build_cabin

    if not isinstance(spec, CabinSpec):
        raise ValueError("expected a CabinSpec")
    tags = _check_settings(profile, air, max_order, extended_reaction_tags, material_patch)
    signal.passband_hz(design_band_hz)
    if not isinstance(sources, Sequence) or not isinstance(receivers, Sequence):
        raise ValueError("sources and receivers must be sequences of DeviceSpec poses")
    src, src_ids = _patterns(
        source_sofa, source_alpha, len(sources), "source", sofa_max_angle_deg, source_phase_centers
    )
    mic, mic_ids = _patterns(
        receiver_sofa,
        receiver_alpha,
        len(receivers),
        "receiver",
        sofa_max_angle_deg,
        receiver_phase_centers,
    )
    if sofa_max_angle_deg is not None and not any(src_ids + mic_ids):
        raise ValueError("sofa_max_angle_deg requires at least one SOFA file")
    shell = build_cabin(spec, seed=seed, c0=air.c0, seats=seats, occupants=occupants)
    response = directional_impulses(
        shell,
        spec=spec,
        profile=profile,
        sources=sources,
        receivers=receivers,
        source_patterns=src,
        receiver_patterns=mic,
        sample_rate_hz=sample_rate_hz,
        air=air,
        max_order=max_order,
        extended_reaction_tags=tags,
        material_patch=material_patch,
        design_band_hz=design_band_hz,
    )
    metadata = {
        "source_normalization": "green",
        "solver_version": "cabinrir.early.v1",
        "direction": response.direction,
        "cabin_spec": spec.to_dict(),
        "build": {"seats": seats or occupants, "occupants": occupants},
        "material_spec": profile.to_dict(),
        "air": asdict(air),
        "c0": air.c0,
        "seed": seed,
        "crossover_hz": None,
        "source_positions": [list(s.position_m) for s in sources],
        "receiver_positions": [list(r.position_m) for r in receivers],
        "source_orientations_deg": [list(s.orientation_deg) for s in sources],
        "receiver_orientations_deg": [list(r.orientation_deg) for r in receivers],
        "source_sofa_sha256": src_ids,
        "receiver_sofa_sha256": mic_ids,
        "directivity": "applied_per_path_relative_to_local_+X",
        "max_order": max_order,
        "path_counts": response.path_counts.tolist(),
        "surface_path_counts": {
            tag: counts.tolist() for tag, counts in response.surface_path_counts.items()
        },
        "time_origin": "digital_drive_start",
        "latency_samples": round(response.latency_s * sample_rate_hz),
        "passband_hz": list(response.passband_hz),
        "design_band_hz": list(response.design_band_hz),
    }
    for role, patterns in (("source", src), ("receiver", mic)):
        if any(isinstance(p, FirstOrderDirectivity) for p in patterns):
            metadata[f"{role}_alpha"] = [
                p.alpha if isinstance(p, FirstOrderDirectivity) else None for p in patterns
            ]
    if sofa_max_angle_deg is not None:
        policy = {
            "method": "complex_linear_azimuth_elevation",
            "max_angle_deg": float(sofa_max_angle_deg),
        }
        for role, patterns in (("source", src), ("receiver", mic)):
            centers = [p.phase_center if isinstance(p, SofaDirectivity) else None for p in patterns]
            if any(centers):
                policy["method"] = "phase_aligned_complex_linear_azimuth_elevation"
                policy[f"{role}_phase_centers"] = [
                    {"offset_m": list(c.offset_m), "c0": c.c0} if c else None for c in centers
                ]
        metadata["sofa_interpolation"] = policy
    if tags:
        metadata["extended_reaction_tags"] = list(tags)
    if material_patch is not None:
        assert response.patch_path_counts is not None
        metadata["material_patch"] = {
            "surface_tag": material_patch.surface_tag,
            "material_tag": material_patch.material_tag,
            "lower_m": list(material_patch.lower_m),
            "upper_m": list(material_patch.upper_m),
        }
        metadata["patch_path_counts"] = response.patch_path_counts.tolist()
    return RIRTensor(response.samples.astype(np.float32), sample_rate_hz, metadata)
