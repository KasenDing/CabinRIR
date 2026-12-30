"""Parametric empty cabin shells. Requires the optional geometry extra."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import hypot, isclose, radians, tan
from pathlib import Path

import cadquery as cq
import trimesh

from .seats import cut_seats, split_floor_edges
from .spec import CabinEnvelope, CabinSpec, InteriorSpec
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


def _dash_corners(env: CabinEnvelope, layout: InteriorSpec) -> list[Section]:
    """Shared front corners of the dash top, from the windshield to the side windows."""
    y, z = env.cabin_width_shoulder / 2, env.sill_height
    inner = y - (layout.a_pillar_depth or 0)
    corners: list[Section] = [((0, -inner, z), (0, inner, z))]
    if layout.a_pillar_depth is not None:
        x = layout.pillar_width
        corners.append(((x, -y, z), (x, y, z)))
    return corners


def _pillar_top(roof: list[Section], center: float, width: float) -> tuple[Section, Section]:
    """Attach to one chord, inserting at most one new station in the roof."""

    def midpoint(i: int) -> float:
        return (roof[i][1][0] + roof[i + 1][1][0]) / 2

    i = min(range(len(roof) - 1), key=lambda j: abs(midpoint(j) - center))
    a, b = roof[i : i + 2]
    x0, y0, z0 = a[1]
    x1, y1, z1 = b[1]
    if x1 - x0 < 2 * width:
        return a, b
    # Keep the end nearest the row midpoint. Interpolate on the chord so
    # inserting the new station leaves the faceted roof profile unchanged.
    rear = center > midpoint(i)
    t = width / (x1 - x0)
    if rear:
        t = 1 - t
    x, y, z = x0 + t * (x1 - x0), y0 + t * (y1 - y0), z0 + t * (z1 - z0)
    split = ((x, -y, z), (x, y, z))
    roof.insert(i + 1, split)
    return (split, b) if rear else (a, split)


def _panels(
    env: CabinEnvelope, floor: float, *, layout: InteriorSpec | None = None
) -> Iterator[tuple[str, list[Point]]]:
    """With a dashboard, leave the firewall and passenger floor to the trim builder."""
    dash_depth = layout.dash_depth if layout is not None else 0.0
    length, height = env.cabin_length, env.cabin_height
    belt = env.sill_height
    eave = height - env.roof_arch_height
    front = (eave - belt) / tan(radians(env.windshield_rake_deg))
    rear = length - (eave - belt) / tan(radians(env.rear_glass_rake_deg))
    if rear - front <= 2 * env.roof_arch_height:
        raise ValueError("glass rake and cabin length leave insufficient span for the roof arc")

    crown = (front + rear) / 2
    arc = cq.Edge.makeThreePointArc((front, 0, eave), (crown, 0, height), (rear, 0, eave))
    half = env.cabin_width_shoulder / 2

    def section(x: float, z: float, *, cut: float = 0.0) -> Section:
        taper = max(z - belt, 0) / (height - belt)
        y = half + (env.cabin_width_roof / 2 - half) * taper - cut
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
    inset: dict[Section, Section] = {}
    trim: list[list[Section]] = []
    if layout is not None and layout.b_pillar_depth is not None:
        center = (layout.row1_x + layout.row2_x) / 2
        width, depth = layout.pillar_width, layout.b_pillar_depth
        # The smallest altitude on the rectangular sill cap is to its diagonal.
        if width * depth / hypot(width, depth) < floor:
            raise ValueError(f"B-pillar sill cap below minimum feature size {floor:g} m")
        footprint = (center - width / 2, center + width / 2)
        stations = (0, station, *footprint, (center + length) / 2, length)
        sill = [section(x, belt) for x in stations]
        top_front, top_rear = _pillar_top(roof, center, width)
        # Move the side patch inward along Y. Expose both returns and the
        # sill cap. Its fourth edge meets the shortened headliner directly.
        outer = [sill[2], sill[3], top_rear, top_front]
        inner = [((x, -y + depth, z), (x, y - depth, z)) for _, (x, y, z) in outer]
        if min(2 * right[1] for _, right in inner) < floor:
            raise ValueError(f"B-pillar separation below minimum feature size {floor:g} m")
        inset = {top_rear: inner[2], top_front: inner[3]}
        trim.append(inner)
        for i, j in ((3, 0), (0, 1), (1, 2)):
            trim.append([outer[i], outer[j], inner[j], inner[i]])
    else:
        if dash_depth and crown - station < floor:
            raise ValueError("insufficient space between the front sill station and roof crown")
        sill = [section(x, belt) for x in (0, station, crown, (crown + length) / 2, length)]
    windshield = sill[0]
    if layout is not None and layout.a_pillar_depth is not None:
        # Check both legs of the removed corner, which are absent from the mesh.
        width, depth = layout.pillar_width, layout.a_pillar_depth
        if min(width, depth, station - width, 2 * (half - depth)) < floor:
            raise ValueError(f"A-pillar cut or edge below minimum feature size {floor:g} m")
        windshield, sill[0] = _dash_corners(env, layout)
        # The chamfer tapers to the original windshield corner at the eave.
        trim.append([windshield, sill[0], roof[0]])
    rear_glass = rear_side = sill[-1]
    rear_edge = list(rear_glass)
    wall_top = sill[1:] if dash_depth else sill
    if layout is not None and layout.rear_pillar_depth is not None:
        width, depth = layout.pillar_width, layout.rear_pillar_depth
        if width * depth / hypot(width, depth) < floor:
            raise ValueError(f"rear pillar sill cap below minimum feature size {floor:g} m")
        if min(length - width - sill[-2][1][0], 2 * (half - depth)) < floor:
            raise ValueError(f"rear glass edge below minimum feature size {floor:g} m")
        rear_glass = section(length, belt, cut=depth)
        rear_side = section(length - width, belt)
        trim.append([rear_side, rear_glass, roof[-1]])
        # Air below the rear chamfer needs a downward cap. Match both legs
        # of the cap on the walls while keeping the original lower corner.
        trim.append([rear_side, sill[-1], rear_glass])
        rear_edge[1:1] = rear_glass
        wall_top.insert(-1, rear_side)
    upper = [windshield, *roof, rear_glass]
    for i, (a, b) in enumerate(zip(upper, upper[1:])):
        tag = "headliner"
        if i == 0:
            tag = "glass_windshield"
        elif i == len(upper) - 2:
            tag = "glass_side_rear"
        if a in inset and b in inset:
            a, b = inset[a], inset[b]
        # Split the transverse edges of adjoining panels at both pillar tops.
        yield tag, [a[1], b[1], *reversed(inset.get(b, ())), b[0], a[0], *inset.get(a, ())]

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
    yield "door_panel", [*rear_edge, *reversed(lower[-1])]
    # Fan from the sill so each side triangle touches just one roof edge.
    # Switch the fan origin across the gap occupied by the pillar.
    panes = [[*sill[:3], roof[0]], [*sill[-3:-1], rear_side, roof[-1]]]
    anchor = sill[2]
    for a, b in pairwise(roof):
        if a in inset and b in inset:
            anchor = sill[-3]
        else:
            panes.append([anchor, b, a])
    for side in (0, 1):
        wall = [s[side] for s in lower + wall_top[::-1]]
        yield "door_panel", wall if side else wall[::-1]
        for pane in panes:
            glass = [s[side] for s in pane]
            yield "glass_side_rear", glass if side else glass[::-1]
        for patch in trim:
            panel = [s[side] for s in patch]
            yield "door_panel", panel if side else panel[::-1]


def _assemble(
    spec: CabinSpec,
    surfaces: Iterator[tuple[str, list[Point]]],
    *,
    seed: int,
    c0: float,
    seats: bool = False,
    occupants: bool = False,
    split_floor: bool = False,
) -> CabinShell:
    """Sew the tagged, inward-facing panels and check the mesh against the solid."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    panels = []
    for tag, corners in surfaces:
        if seats or split_floor:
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
