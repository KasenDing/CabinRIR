"""Parametric empty cabin shells. Requires the optional geometry extra."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import isclose, radians, tan
from pathlib import Path

import cadquery as cq
import trimesh

from .seats import cut_seats, split_floor_edges
from .spec import CabinEnvelope, CabinSpec
from .verify import ShellReport, verify_shell

Point = tuple[float, float, float]
Section = tuple[Point, Point]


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


def _sill_height(env: CabinEnvelope) -> float:
    return 0.55 * env.cabin_height


def _panels(
    env: CabinEnvelope, floor: float, *, dash_depth: float = 0.0
) -> Iterator[tuple[str, list[Point]]]:
    """With a dashboard, leave the firewall and passenger floor to the trim builder."""
    length, height = env.cabin_length, env.cabin_height
    belt = _sill_height(env)
    eave = height - env.roof_arch_height
    front = (eave - belt) / tan(radians(env.windshield_rake_deg))
    rear = length - (eave - belt) / tan(radians(env.rear_glass_rake_deg))
    if rear - front <= 2 * env.roof_arch_height:
        raise ValueError("glass rake and cabin length leave insufficient span for the roof arc")

    crown = (front + rear) / 2
    arc = cq.Edge.makeThreePointArc((front, 0, eave), (crown, 0, height), (rear, 0, eave))
    half = env.cabin_width_shoulder / 2

    def section(x: float, z: float) -> Section:
        taper = max(z - belt, 0) / (height - belt)
        y = half + (env.cabin_width_roof / 2 - half) * taper
        return (x, -y, z), (x, y, z)

    # The two end chords have the shortest X projection. Coarsen a short
    # roof symmetrically so that the crown remains a mesh vertex.
    segments = 4 if arc.positionAt(1 / 6).x - front < floor else 6
    roof = []
    for i in range(segments + 1):
        p = arc.positionAt(i / segments)
        roof.append(section(p.x, p.z))
    # Keep the sill independent of the steep rear glass projection.
    # Match the side glass to the dashboard edge without a second, nearby vertex.
    station = dash_depth or crown / 2
    if dash_depth and crown - station < floor:
        raise ValueError("insufficient space between the front sill station and roof crown")
    sill = [section(x, belt) for x in (0, station, crown, (crown + length) / 2, length)]
    upper = [sill[0], *roof, sill[-1]]
    for i, (a, b) in enumerate(zip(upper, upper[1:])):
        tag = "headliner"
        if i == 0:
            tag = "glass_windshield"
        elif i == len(upper) - 2:
            tag = "glass_side_rear"
        yield tag, [a[1], b[1], b[0], a[0]]

    # Cargo is inside the envelope. Only the step up to the load floor closes
    # part of the cross section, so the air above it remains connected.
    lower = [section(dash_depth, 0)]
    if env.cargo_coupled:
        if env.cargo_length < floor:
            raise ValueError(f"cargo_length is below minimum feature size {floor:g} m")
        start = length - env.cargo_length
        deck = 0.20 * height
        lower.extend([section(start, 0), section(start, deck), section(length, deck)])
    else:
        lower.append(section(length, 0))
    bottom = lower[1:] if dash_depth else lower
    for a, b in zip(bottom, bottom[1:]):
        yield "carpet", [a[0], b[0], b[1], a[1]]

    if not dash_depth:
        yield "dashboard_trim", [*lower[0], *reversed(sill[0])]
    yield "door_panel", [*sill[-1], *reversed(lower[-1])]
    # Fan from the sill under the crown so each side triangle touches just
    # one roof edge. Three adjacent roof vertices can form a sliver.
    panes = [[*sill[:3], roof[0]], [*sill[2:], roof[-1]]]
    panes.extend([sill[2], b, a] for a, b in zip(roof, roof[1:]))
    wall_top = sill[1:] if dash_depth else sill
    for side in (0, 1):
        wall = [s[side] for s in lower + wall_top[::-1]]
        yield "door_panel", wall if side else wall[::-1]
        for pane in panes:
            glass = [s[side] for s in pane]
            yield "glass_side_rear", glass if side else glass[::-1]


def _assemble(
    spec: CabinSpec,
    surfaces: Iterator[tuple[str, list[Point]]],
    *,
    seed: int,
    c0: float,
    seats: bool = False,
    occupants: bool = False,
) -> CabinShell:
    """Sew the tagged, inward-facing panels and check the mesh against the solid."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    panels = []
    for tag, corners in surfaces:
        if seats:
            corners = split_floor_edges(corners)
        panel = cq.Face.makeFromWires(cq.Wire.makePolygon(corners, close=True))
        panels.append((tag, panel))
    solid = cq.Solid.makeSolid(cq.Shell.makeShell([face for _, face in panels]))
    if seats:
        if spec.interior is None:
            raise ValueError("seats require an interior layout")
        solid, panels = cut_seats(
            solid,
            panels,
            spec.envelope,
            spec.interior,
            spec.minimum_feature_size_m(c0=c0),
            _sill_height(spec.envelope),
            spec.occupants if occupants else None,
        )
    if not solid.isValid():
        raise ValueError("CadQuery produced an invalid cabin solid")
    vertices: list[Point] = []
    triangles: list[tuple[int, int, int]] = []
    tags: list[str] = []
    for tag, panel in panels:
        points, faces = panel.tessellate(0.001)
        offset = len(vertices)
        vertices.extend(p.toTuple() for p in points)
        triangles.extend((a + offset, b + offset, c + offset) for a, b, c in faces)
        tags.extend([tag] * len(faces))

    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    mesh.merge_vertices()
    report = verify_shell(mesh, tags, spec, c0=c0, seats=seats, occupants=occupants)
    if not isclose(report.volume_m3, solid.Volume(), rel_tol=1e-8):
        raise ValueError("mesh and CadQuery solid volumes disagree")
    return CabinShell(mesh, tuple(tags), report)


def build_shell(spec: CabinSpec, *, seed: int = 0, c0: float = 343.0) -> CabinShell:
    """Build and verify an empty cabin in meters. The fixed envelope needs no random draws."""
    surfaces = _panels(spec.envelope, spec.minimum_feature_size_m(c0=c0))
    return _assemble(spec, surfaces, seed=seed, c0=c0)
