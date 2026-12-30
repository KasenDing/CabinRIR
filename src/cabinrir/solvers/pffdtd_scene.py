"""Write an inward, unvoxelized PFFDTD RoomGeo scene with the geometry extra."""

import json
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from ..geometry import CabinSpec
from ..geometry.shell import CabinShell
from ._cavity import verify_points


def export_scene(
    path: str | Path,
    shell: CabinShell,
    *,
    spec: CabinSpec,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    c0: float = 343.0,
) -> None:
    """Export a new PFFDTD scene in meters. Supply the original spec and build sound speed.

    Channel order is physical source and receiver order. Material names identify
    tagged surfaces only. A wave run also needs impedance files and a checked grid.
    """
    target = Path(path)
    if target.suffix.lower() != ".json":
        raise ValueError("scene output must use the .json extension")
    sources, receivers = verify_points(shell, spec, source_positions, receiver_positions, c0)
    mesh, tags = shell.mesh, shell.tags
    if np.any(mesh.area_faces < 1e-6):
        raise ValueError("PFFDTD would discard triangles smaller than 1e-6 m²")

    materials = {}
    labels = np.asarray(tags)
    for tag in sorted(set(tags)):
        faces = mesh.faces[labels == tag]
        # Each material has its own vertex table. Preserve triangle order and winding.
        indices, inverse = np.unique(faces.ravel(), return_inverse=True)
        materials[tag] = {
            "pts": mesh.vertices[indices].tolist(),
            "tris": inverse.reshape(-1, 3).tolist(),
            "sides": [2] * len(faces),  # front only, pointing into the cabin
            "color": [160, 160, 160],
        }
    scene = {
        "mats_hash": materials,
        "sources": [{"xyz": xyz} for xyz in sources.tolist()],
        "receivers": [{"xyz": xyz} for xyz in receivers.tolist()],
    }
    payload = json.dumps(scene, allow_nan=False, separators=(",", ":"))
    with target.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
