"""Build a reproducible, filtered early response for HDF5 and microphone rendering."""

import platform
from collections.abc import Sequence
from dataclasses import asdict

import h5py
import numpy as np
import scipy

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from ..solvers.rir_tensor import RIRTensor
from . import _early_signal as signal
from ._patterns import PatternFiles, PhaseCenters, RingAxes, load_patterns, pattern_metadata
from .early import MaterialPatch, _check_settings
from .early_band import directional_impulses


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
    source_ring_axes: RingAxes | None = None,
    receiver_ring_axes: RingAxes | None = None,
    source_alpha: Sequence[float | None] | None = None,
    receiver_alpha: Sequence[float | None] | None = None,
    seats: bool = False,
    occupants: bool = False,
    max_order: int = 1,
    extended_reaction_tags: Sequence[str] = (),
    material_patch: MaterialPatch | None = None,
    air: Air = Air(),
    design_band_hz: tuple[int, int] = signal.DESIGN_BAND_HZ,
    path_duration_s: float = signal.OUTPUT_S,
) -> RIRTensor:
    """Build a trimmed cabin and return its forward, early-only digital responses.

    Set a SOFA file or an ideal first-order alpha per physical channel.
    Leave both entries at None for an omnidirectional device. Set
    sofa_max_angle_deg to enable bounded ring interpolation for both roles.
    Select "x" for front-pole rings on individual channels (default "z").
    Optionally supply one local SofaPhaseCenter or None per channel. The
    returned float32 weights include the 15 ms filter delay. Sample zero is
    the start of the digital drive. Increase path_duration_s from 0.08 to
    retain longer filters. No diffuse tail or low modes are present.
    """
    import cadquery
    import trimesh

    from ..geometry.interior import build_cabin

    if not isinstance(spec, CabinSpec):
        raise ValueError("expected a CabinSpec")
    tags = _check_settings(profile, air, max_order, extended_reaction_tags, material_patch)
    signal.passband_hz(design_band_hz)
    if not isinstance(sources, Sequence) or not isinstance(receivers, Sequence):
        raise ValueError("sources and receivers must be sequences of DeviceSpec poses")
    src, src_ids = load_patterns(
        source_sofa,
        source_alpha,
        len(sources),
        "source",
        sofa_max_angle_deg,
        source_phase_centers,
        source_ring_axes,
    )
    mic, mic_ids = load_patterns(
        receiver_sofa,
        receiver_alpha,
        len(receivers),
        "receiver",
        sofa_max_angle_deg,
        receiver_phase_centers,
        receiver_ring_axes,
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
        path_duration_s=path_duration_s,
    )
    metadata = {
        "source_normalization": "green",
        "solver_version": "cabinrir.early.v1",
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cadquery": cadquery.__version__,
            "trimesh": trimesh.__version__,
            "h5py": h5py.__version__,
        },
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
    metadata.update(pattern_metadata(src, sofa_max_angle_deg, mic))
    if path_duration_s != signal.OUTPUT_S:
        metadata["path_duration_s"] = path_duration_s
    if tags:
        metadata["extended_reaction_tags"] = list(tags)
    if material_patch is not None:
        assert response.patch_path_counts is not None
        metadata["material_patch"] = material_patch.to_dict()
        metadata["patch_path_counts"] = response.patch_path_counts.tolist()
        metadata["patch_area_m2"] = material_patch.area_m2(shell, spec=spec, c0=air.c0)
        metadata["patch_surface_area_m2"] = shell.report.area_by_tag_m2.get(
            material_patch.surface_tag, 0.0
        )
    return RIRTensor(response.samples.astype(np.float32), sample_rate_hz, metadata)
