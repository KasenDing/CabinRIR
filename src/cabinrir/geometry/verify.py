"""Mesh checks for a single empty cabin air cavity."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import trimesh

from .spec import CabinSpec

SHELL_TAGS = frozenset(
    {"carpet", "dashboard_trim", "door_panel", "glass_windshield", "glass_side_rear", "headliner"}
)


@dataclass(frozen=True)
class ShellReport:
    volume_m3: float
    triangle_count: int
    area_by_tag_m2: dict[str, float]
    minimum_edge_m: float
    minimum_altitude_m: float


def verify_shell(
    mesh: trimesh.Trimesh, tags: Sequence[str], spec: CabinSpec, *, c0: float = 343.0
) -> ShellReport:
    """Check the actual triangles without repairing holes or flipping bad normals."""
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("expected a nonempty mesh with finite vertices")
    if not mesh.is_watertight or mesh.euler_number != 2 or mesh.body_count != 1:
        raise ValueError("expected one watertight manifold shell")
    if not mesh.is_winding_consistent or mesh.volume >= 0:
        raise ValueError("triangle winding must consistently face inward")

    # Inward winding gives negative signed volume in a right-handed frame.
    volume = -float(mesh.volume)
    if not 1.5 <= volume <= 7.0:
        raise ValueError(f"enclosed volume {volume:g} m³ is outside [1.5, 7.0] m³")
    if len(tags) != len(mesh.faces) or set(tags) != SHELL_TAGS:
        raise ValueError("expected one tag per triangle and all six empty-shell surface tags")

    # A long, thin triangle can have three long edges but a tiny altitude.
    edge = float(mesh.edges_unique_length.min())
    longest = mesh.edges_unique_length[mesh.faces_unique_edges].max(axis=1)
    altitude = float(np.min(2 * mesh.area_faces / longest))
    floor = spec.minimum_feature_size_m(c0=c0)
    if spec.envelope.roof_arch_height < floor:
        raise ValueError(f"roof_arch_height is below minimum feature size {floor:g} m")
    if min(edge, altitude) < floor:
        raise ValueError(f"mesh edge or triangle altitude below minimum feature size {floor:g} m")

    areas: dict[str, float] = defaultdict(float)
    for tag, area in zip(tags, mesh.area_faces, strict=True):
        areas[tag] += float(area)
    return ShellReport(volume, len(tags), dict(sorted(areas.items())), edge, altitude)
