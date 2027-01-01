"""Mesh checks for a single cabin air cavity."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import trimesh

from ..surfaces import SHELL_TAGS
from .spec import CabinSpec


@dataclass(frozen=True)
class ShellReport:
    volume_m3: float
    triangle_count: int
    area_by_tag_m2: dict[str, float]
    minimum_edge_m: float
    minimum_altitude_m: float


def check_cavity_boundary(mesh: trimesh.Trimesh) -> None:
    """Check topology and orientation without changing the input triangles."""
    if not mesh.is_watertight or mesh.euler_number != 2:
        raise ValueError("expected one closed watertight shell without handles")
    if not mesh.referenced_vertices.all():
        raise ValueError("cabin mesh contains unused vertices")

    # A vertex graph can join separate cavities at their tips. Walk between faces
    # only across shared edges, including every face in the component count.
    labels = trimesh.graph.connected_component_labels(
        mesh.face_adjacency, node_count=len(mesh.faces)
    )
    if not (labels == labels[0]).all():
        raise ValueError("all cabin faces must be connected through shared edges")
    if not mesh.is_winding_consistent or mesh.volume >= 0:
        raise ValueError("triangle winding must consistently face inward")


def verify_shell(
    mesh: trimesh.Trimesh,
    tags: Sequence[str],
    spec: CabinSpec,
    *,
    c0: float = 343.0,
    seats: bool = False,
    occupants: bool = False,
) -> ShellReport:
    """Check the actual triangles without repairing holes or flipping bad normals."""
    if type(seats) is not bool:
        raise ValueError("seats must be a boolean")
    if type(occupants) is not bool:
        raise ValueError("occupants must be a boolean")
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("expected a nonempty mesh with finite vertices")
    check_cavity_boundary(mesh)

    # Inward winding gives negative signed volume in a right-handed frame.
    volume = -float(mesh.volume)
    if not 1.5 <= volume <= 7.0:
        raise ValueError(f"enclosed volume {volume:g} m³ is outside [1.5, 7.0] m³")
    expected = SHELL_TAGS
    if occupants:
        if spec.occupants is None:
            raise ValueError("occupant tags require an occupants section")
        if any(spec.occupants.occupant_mask):
            expected = expected | {"occupant"}
    if seats or occupants:
        if spec.interior is None:
            raise ValueError("seat tags require an interior layout")
        expected = expected | {f"seat_{spec.interior.seat_trim_type}"}
    if len(tags) != len(mesh.faces) or set(tags) != expected:
        raise ValueError("expected one tag per triangle and all required surface tags")

    # A long, thin triangle can have three long edges but a tiny altitude.
    edge = float(mesh.edges_unique_length.min())
    longest = mesh.edges_unique_length[mesh.faces_unique_edges].max(axis=1)
    altitudes = 2 * mesh.area_faces / longest
    altitude = float(altitudes.min())
    floor = spec.minimum_feature_size_m(c0=c0)
    if spec.envelope.roof_arch_height < floor:
        raise ValueError(f"roof_arch_height is below minimum feature size {floor:g} m")
    if min(edge, altitude) < floor:
        # Even a headrest that clears the backrest ledges can leave a small
        # triangle where a seated occupant joins the seat.
        face = int(altitudes.argmin())
        x, y, z = mesh.triangles_center[face]
        raise ValueError(
            f"mesh edge or triangle altitude below minimum feature size {floor:g} m. "
            f"Smallest altitude {altitude:g} m on {tags[face]} near "
            f"({x:g}, {y:g}, {z:g}) m"
        )

    areas: dict[str, float] = defaultdict(float)
    for tag, area in zip(tags, mesh.area_faces, strict=True):
        areas[tag] += float(area)
    return ShellReport(volume, len(tags), dict(sorted(areas.items())), edge, altitude)
