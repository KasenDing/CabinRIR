"""Recompute early v1 responses from the saved physical channels."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from ..solvers.rir_tensor import RIRTensor
from ._early_signal import OUTPUT_S
from ._patterns import sofa_checksum
from .early import MaterialPatch
from .early_tensor import early_rir_tensor
from .sofa import SofaPhaseCenter


def _rebuild(tensor: RIRTensor, files: dict[str, Path]) -> RIRTensor:
    meta = tensor.metadata
    policy = meta.get("sofa_interpolation", {})
    if not isinstance(policy, dict):
        raise ValueError("expected a sofa_interpolation object")
    for key in ("air", "build"):
        if not isinstance(meta[key], dict):
            raise ValueError(f"invalid early metadata: expected an object for {key}")
    channels: dict[str, Any] = {}
    used = set()
    for role in ("source", "receiver"):
        # Positions already include any additional device microphones.
        positions = meta[f"{role}_positions"]
        for key in (f"{role}_orientations_deg", f"{role}_sofa_sha256"):
            if not isinstance(meta[key], list) or len(meta[key]) != len(positions):
                raise ValueError(f"{key} must contain {len(positions)} entries")
        poses = zip(positions, meta[f"{role}_orientations_deg"], strict=True)
        channels[role + "s"] = [
            DeviceSpec(position_m=tuple(p), orientation_deg=tuple(a)) for p, a in poses
        ]
        paths = []
        for i, digest in enumerate(meta[f"{role}_sofa_sha256"]):
            if digest is not None:
                if digest not in files:
                    raise ValueError(f"missing SOFA file for {role} {i} with SHA-256 {digest}")
                used.add(digest)
            paths.append(files.get(digest))
        channels[f"{role}_sofa"] = paths
        channels[f"{role}_alpha"] = meta.get(f"{role}_alpha")
        channels[f"{role}_ring_axes"] = policy.get(f"{role}_ring_axes")
        key = f"{role}_phase_centers"
        if key in policy:
            channels[key] = [SofaPhaseCenter(**c) if c is not None else None for c in policy[key]]
    if unused := files.keys() - used:
        raise ValueError(f"unused SOFA file: {files[min(unused)]}")

    patch = MaterialPatch.from_dict(meta["material_patch"]) if "material_patch" in meta else None
    return early_rir_tensor(
        CabinSpec.from_dict(meta["cabin_spec"]),
        profile=MaterialProfile.from_dict(meta["material_spec"]),
        air=Air(**meta["air"]),
        sample_rate_hz=tensor.sample_rate_hz,
        seed=meta["seed"],
        seats=meta["build"]["seats"],
        occupants=meta["build"]["occupants"],
        max_order=meta["max_order"],
        design_band_hz=tuple(meta["design_band_hz"]),
        path_duration_s=meta.get("path_duration_s", OUTPUT_S),
        extended_reaction_tags=meta.get("extended_reaction_tags", ()),
        material_patch=patch,
        sofa_max_angle_deg=policy.get("max_angle_deg"),
        **channels,
    )


def _version_note(saved: object, current: dict[str, str]) -> str:
    if not isinstance(saved, dict):
        return ""
    changes = []
    for name, version in current.items():
        old = saved.get(name)
        if isinstance(old, str) and old.strip() and old != version:
            changes.append(f"{name} {old!a} -> {version!a}")
    return "\nSoftware versions (saved -> replay) | " + ", ".join(changes) if changes else ""


def verify_early_rir_tensor(tensor: RIRTensor, *, sofa_files: Sequence[str | Path] = ()) -> None:
    """Re-render an early array. Raise ValueError on a setting, path or sample mismatch.

    Supply the original SOFA files in any order. Only caller-supplied paths are opened.
    Additional annotations outside the renderer are ignored. Requires the geometry extra.
    """
    if not isinstance(tensor, RIRTensor):
        raise ValueError("expected an RIRTensor")
    tensor._validate()
    meta = tensor.metadata
    if meta["solver_version"] != "cabinrir.early.v1" or meta["direction"] != "forward":
        raise ValueError("expected a forward cabinrir.early.v1 tensor")
    if isinstance(sofa_files, str) or not isinstance(sofa_files, Sequence):
        raise ValueError("expected a sequence of SOFA files")
    files = {}
    for path in sofa_files:
        if not isinstance(path, (str, Path)):
            raise ValueError("expected SOFA file paths")
        with Path(path).open("rb") as stream:
            files[sofa_checksum(stream)] = Path(path)
    try:
        replay = _rebuild(tensor, files)
    except KeyError as exc:
        raise ValueError(f"missing early metadata field {exc}") from exc
    except (TypeError, ArithmeticError) as exc:
        raise ValueError(f"invalid early metadata: {exc}") from exc

    # Runtime differences can help explain a mismatch but never decide the result.
    note = _version_note(meta.get("software_versions"), replay.metadata["software_versions"])
    # Earlier v1 writers omitted some derived fields. Compare them whenever present.
    optional = {"source_normalization", "surface_path_counts"}
    areas = {"patch_area_m2", "patch_surface_area_m2"}
    if areas.isdisjoint(meta):
        optional.update(areas)
    for key, value in replay.metadata.items():
        if key == "software_versions" or (key not in meta and key in optional):
            continue
        if meta.get(key) != value:
            raise ValueError(f"early replay differs in {key}{note}")
    settings = {
        "source_alpha",
        "receiver_alpha",
        "sofa_interpolation",
        "extended_reaction_tags",
        "path_duration_s",
        "patch_path_counts",
        *areas,
    }
    if extra := (meta.keys() & settings) - replay.metadata.keys():
        raise ValueError(f"unexpected early metadata field {min(extra)}{note}")
    if replay.rirs.shape != tensor.rirs.shape:
        raise ValueError(
            f"early replay shape {replay.rirs.shape} differs from {tensor.rirs.shape}{note}"
        )
    if not np.array_equal(replay.rirs, tensor.rirs):
        error = np.abs(replay.rirs.astype(float) - tensor.rirs)
        s, m, t = np.unravel_index(error.argmax(), error.shape)
        raise ValueError(
            f"early replay differs in {np.count_nonzero(error)}/{error.size} samples "
            f"(peak absolute error {error[s, m, t]:.9g} at source {s}, receiver {m}, sample {t})"
            f"{note}"
        )
