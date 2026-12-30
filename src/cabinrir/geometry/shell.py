"""Parametric, empty sedan shell. Requires the optional geometry extra."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import isclose, radians, tan
from pathlib import Path

import cadquery as cq
import trimesh

from .spec import CabinEnvelope, CabinSpec
from .verify import ShellReport, verify_shell

Point = tuple[float, float, float]


@dataclass(frozen=True)
class CabinShell:
    """An inward-facing triangle mesh with tags in face order."""

    mesh: trimesh.Trimesh
    tags: tuple[str, ...]
    report: ShellReport

    def export_obj(self, path: Path) -> None:
        """Write a local OBJ in meters, preserving material tags as named groups."""
        if path.suffix.lower() != ".obj":
            raise ValueError("shell output must use the .obj extension")
        with path.open("x", encoding="utf-8") as output:
            for x, y, z in self.mesh.vertices:
                output.write(f"v {x} {y} {z}\n")
            previous = None
            for tag, (a, b, c) in zip(self.tags, self.mesh.faces, strict=True):
                if tag != previous:
                    output.write(f"g {tag}\n")
                    previous = tag
                output.write(f"f {a + 1} {b + 1} {c + 1}\n")


def _panels(env: CabinEnvelope) -> Iterator[tuple[str, list[Point]]]:
    """Join transverse sections in order from the firewall to the rear bulkhead."""
    length, height = env.cabin_length, env.cabin_height
    belt = 0.55 * height  # The envelope schema has no separate window sill height.
    eave = height - env.roof_arch_height
    front = (eave - belt) / tan(radians(env.windshield_rake_deg))
    rear = length - (eave - belt) / tan(radians(env.rear_glass_rake_deg))
    if rear - front <= 2 * env.roof_arch_height:
        raise ValueError("glass rake and cabin length leave insufficient span for the roof arc")

    arc = cq.Edge.makeThreePointArc(
        (front, 0, eave), ((front + rear) / 2, 0, height), (rear, 0, eave)
    )
    # Matching stations avoid tiny triangles where the curved roof meets side glass.
    roof = [arc.positionAt(i / 6) for i in range(7)]
    profile = [(0.0, belt), *((p.x, p.z) for p in roof), (length, belt)]
    half = env.cabin_width_shoulder / 2
    sections = []
    for x, z in profile:
        top = half + (env.cabin_width_roof / 2 - half) * (z - belt) / (height - belt)
        sections.append(
            [
                (x, -half, 0.0),
                (x, half, 0.0),
                (x, half, belt),
                (x, top, z),
                (x, -top, z),
                (x, -half, belt),
            ]
        )

    yield "dashboard_trim", [sections[0][i] for i in (0, 1, 2, 5)]
    yield "door_panel", [sections[-1][i] for i in (0, 5, 2, 1)]
    for index, (start, end) in enumerate(zip(sections, sections[1:])):
        top_tag = "headliner"
        if index == 0:
            top_tag = "glass_windshield"
        elif index == len(sections) - 2:
            top_tag = "glass_side_rear"
        tags = ("carpet", "door_panel", "glass_side_rear", top_tag, "glass_side_rear", "door_panel")
        for i, tag in enumerate(tags):
            j = (i + 1) % len(tags)
            # At either end of the cabin the side window tapers to a point.
            yield tag, list(dict.fromkeys((start[i], end[i], end[j], start[j])))


def build_shell(spec: CabinSpec, *, seed: int = 0, c0: float = 343.0) -> CabinShell:
    """Build and verify a sedan in meters. The fixed envelope needs no random draws."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if spec.body_class != "sedan" or spec.envelope.cargo_coupled:
        raise ValueError("build-shell currently supports only a sedan with sealed cargo")

    panels = []
    vertices: list[Point] = []
    triangles: list[tuple[int, int, int]] = []
    tags: list[str] = []
    for tag, corners in _panels(spec.envelope):
        panel = cq.Face.makeFromWires(cq.Wire.makePolygon(corners, close=True))
        panels.append(panel)
        points, faces = panel.tessellate(0.001)
        offset = len(vertices)
        vertices.extend(p.toTuple() for p in points)
        triangles.extend((a + offset, b + offset, c + offset) for a, b, c in faces)
        tags.extend([tag] * len(faces))

    solid = cq.Solid.makeSolid(cq.Shell.makeShell(panels))
    if not solid.isValid():
        raise ValueError("CadQuery produced an invalid cabin solid")
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    mesh.merge_vertices()
    report = verify_shell(mesh, tags, spec, c0=c0)
    if not isclose(report.volume_m3, solid.Volume(), rel_tol=1e-8):
        raise ValueError("mesh and CadQuery solid volumes disagree")
    return CabinShell(mesh, tuple(tags), report)
