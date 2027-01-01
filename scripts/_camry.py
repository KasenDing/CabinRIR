"""Structural dimensions and solid volumes in the CCSA 2012 Camry detailed v5a release."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from hashlib import sha384
from io import BufferedReader
from itertools import pairwise
from math import dist, fsum, isfinite
from pathlib import Path
from zipfile import ZipFile

from _camry_openings import ABOVE_SHELF_M, IN_TRUNK_M, Passage, passages

# CCSA at George Mason University and FHWA. Release and usage notes in VEHICLE_CHECKS.md.
# https://www.ccsa.gmu.edu/models/2012-toyota-camry/
SHA384 = (
    "ab781414ef68e424b2ccf1560a2ed9d43f558ae98fe0d10c"
    "3ea849ff6f4fdedae9716912005b45375bbc2e8bcf0dfc38"
)
VEHICLE = "2012-toyota-camry-detailed-v5a/camry-detailed-v5a.key"
LEFT, RIGHT = 2005052, 2001053  # foam solids, excluding the support bars
WINDSHIELD = (2000290, 2000647, 2000648)  # midlayer, top and bottom reference shells
DASH = 2000685  # 937_dashmain
FLOOR = 2000125  # 116_floorfront
SHELF = 2000147  # 171_shelfpanel
TRUNK = 2000204  # 157_trunkfloor
WHEEL_NODES = (3582811, 3582815, 3582936, 3582931)  # first nodes of revolute joints 7–10
ROOF = 2000222  # 301_roofouter
MEMBERS = (2000277, 2000624, 2000286, 2000287)  # front header bracket, crossmembers and bow
Spans = tuple[tuple[float, float], tuple[float, float]]
Point = tuple[float, float, float]
Edge = tuple[int, int]
Faces = list[tuple[int, ...]]

# Outward cycles on the eight slots of a positive SOLID brick, zero-based.
_SIDES = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


@dataclass(frozen=True)
class FoamVolume:
    """Net solid volume and its undeformed exterior, before choosing quad diagonals."""

    volume_m3: float
    diagonal_half_range_m3: float
    faces_m: tuple[tuple[Point, ...], ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class StructuralSection:
    """Vertical shell separations, independent of trim and the translation to cabin axes."""

    x_m: float
    spans_m: tuple[float | None, ...]  # left, middle, right
    floor_rise_m: float | None
    member: tuple[int, float] | None  # part and drop below the roof at mid-width


@dataclass(frozen=True)
class FloorCheck:
    """Height of the lower glass above a line through paired front floor samples."""

    lateral_m: float
    glass_height_m: float
    max_residual_m: float


@dataclass(frozen=True)
class DashSection:
    """Project the leading dash edge onto the glass in a constant-Y cut."""

    lateral_m: float
    vertical_x_m: float  # Both X offsets start at the lower glass edge in this cut.
    vertical_gap_m: float
    nearest_x_m: float
    distance_m: float


@dataclass(frozen=True)
class CamryDimensions:
    headrests: Spans
    foam_volumes: tuple[FoamVolume, FoamVolume]
    origin_m: Point  # structural comparison only, in rotated deck coordinates
    foam_centers_m: tuple[Point, Point]  # bounding-box midpoints relative to origin_m
    floor_checks: tuple[FloorCheck, ...]
    dash_sections: tuple[DashSection, ...]
    run_m: float
    rise_m: float
    floor_gap_m: float
    section_gap_m: float
    sections: tuple[StructuralSection, ...]
    openings: tuple[Passage, ...] = ()


def _foam_boundary(cells: list[tuple[int, ...]]) -> Faces:
    """Cancel opposite internal faces before choosing any surface diagonals."""
    sides: dict[tuple[int, ...], Faces] = defaultdict(list)
    for cell in cells:
        count = len(set(cell))
        if len(cell) != 8 or not (
            count == 8 or (count == 6 and cell[4] == cell[5] and cell[6] == cell[7])
        ):
            raise ValueError("expected a Camry foam brick or collapsed wedge")
        for side in _SIDES:
            # The wedge's top is an edge. Its two end faces reduce to triangles.
            face = tuple(dict.fromkeys(cell[i] for i in side))
            if len(face) < 3:
                continue
            start = face.index(min(face))
            sides[tuple(sorted(face))].append(face[start:] + face[:start])

    exterior = []
    edges: Counter[Edge] = Counter()
    for copies in sides.values():
        face = copies[0]
        if len(copies) == 1:
            exterior.append(face)
            edges.update(pairwise((*face, face[0])))
        elif len(copies) != 2 or copies[1][1:] != face[:0:-1]:
            raise ValueError("expected opposite winding on each shared Camry foam face")
    if not edges or any(n != 1 or edges[b, a] != 1 for (a, b), n in edges.items()):
        raise ValueError("expected a closed, consistently oriented Camry foam boundary")
    return exterior


def _foam_volume(cells: list[tuple[int, ...]], nodes: dict[int, Point]) -> FoamVolume:
    """Integrate Z over oriented XY projections, retaining holes in the solid."""
    boundary = _foam_boundary(cells)
    z0 = nodes[boundary[0][0]][2]

    def contribution(a: Point, b: Point, c: Point) -> float:
        # Signed projected area times mean height above a nearby reference plane.
        twice_area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return twice_area * ((a[2] - z0) + (b[2] - z0) + (c[2] - z0)) / 6

    volumes, changes = [], []
    for face in boundary:
        a, b, c = (nodes[i] for i in face[:3])
        first = contribution(a, b, c)
        if len(face) == 3:
            volumes.append(first)
            continue
        d = nodes[face[3]]
        first += contribution(a, c, d)
        second = contribution(a, b, d) + contribution(b, c, d)
        volumes.append((first + second) / 2)
        changes.append(abs(first - second) / 2)
    volume = fsum(volumes)
    if not isfinite(volume) or volume <= 0:
        raise ValueError("expected positive finite Camry foam volume")
    faces = tuple(tuple(nodes[i] for i in face) for face in boundary)
    return FoamVolume(volume, fsum(changes), faces)


def _boundary(faces: Faces) -> list[Edge]:
    """Keep edges used by one shell element, dropping the repeated corner of a triangle."""
    counts: Counter[Edge] = Counter()
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1], strict=True):
            if a != b:
                counts[min(a, b), max(a, b)] += 1
    if not counts or max(counts.values()) > 2:
        raise ValueError("invalid Camry shell edge incidence")
    return [edge for edge, n in counts.items() if n == 1]


def _glass_arcs(edges: list[Edge], nodes: dict[int, Point]) -> tuple[list[int], list[int]]:
    """Split the v5a perimeter at the lateral extremes. Both arcs increase in Y."""
    neighbors: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    if not neighbors or any(len(pair) != 2 for pair in neighbors.values()):
        raise ValueError("expected a closed Camry windshield perimeter")

    def lateral(i: int) -> float:
        return nodes[i][1]

    start = min(neighbors, key=lateral)
    end = max(neighbors, key=lateral)
    arcs = []
    for first in neighbors[start]:
        arc = [start]
        current = first
        while True:
            if lateral(current) <= lateral(arc[-1]):
                raise ValueError("expected increasing Y along both windshield arcs")
            arc.append(current)
            if current == end:
                break
            a, b = neighbors[current]
            current = b if a == arc[-2] else a
        arcs.append(arc)
    if sum(len(arc) - 1 for arc in arcs) != len(edges):
        raise ValueError("expected a single Camry windshield perimeter")
    return arcs[0], arcs[1]


def _section(edges: Iterable[Edge], nodes: dict[int, Point], y: float) -> list[tuple[float, float]]:
    """Interpolate X and Z on each edge crossing the lateral station."""
    cuts = []
    for i, j in edges:
        x0, y0, z0 = nodes[i]
        x1, y1, z1 = nodes[j]
        if min(y0, y1) <= y < max(y0, y1):
            t = (y - y0) / (y1 - y0)
            cuts.append((x0 + t * (x1 - x0), z0 + t * (z1 - z0)))
    if not cuts:
        raise ValueError("missing Camry shell crossing at the lateral station")
    return cuts


def _height(faces: Faces, nodes: dict[int, Point], x: float, y: float) -> float | None:
    """Intersect a vertical line with one reference sheet, splitting quads along 1–3."""
    height = None
    for face in faces:
        a, b, c, d = (nodes[i] for i in face)
        if not min(a[0], b[0], c[0], d[0]) <= x <= max(a[0], b[0], c[0], d[0]):
            continue
        if not min(a[1], b[1], c[1], d[1]) <= y <= max(a[1], b[1], c[1], d[1]):
            continue
        dx, dy = x - a[0], y - a[1]
        cx, cy = c[0] - a[0], c[1] - a[1]
        for side in (b, d):
            sx, sy = side[0] - a[0], side[1] - a[1]
            det = cx * sy - cy * sx
            if det == 0:  # Edge-on triangle or repeated last node.
                continue
            u = (dx * sy - dy * sx) / det
            v = (cx * dy - cy * dx) / det
            if min(u, v, 1 - u - v) < -1e-10:
                continue
            z = a[2] + u * (c[2] - a[2]) + v * (side[2] - a[2])
            if height is not None and abs(z - height) > 1e-9:
                raise ValueError("multiple Camry sheet heights at one station")
            height = z
    return height


def _dash_section(
    shells: dict[int, Faces],
    nodes: dict[int, Point],
    lower: list[int],
    center_y: float,
    lateral: float,
) -> DashSection:
    """Compare vertical and closest projections without treating either as a trim seal."""
    y = center_y + lateral
    base_x, _ = _section(pairwise(lower), nodes, y)[0]
    glass = shells[WINDSHIELD[0]]
    # Some dash edges have three incident faces. Keep every side and check
    # that the first crossing is unique, on a free edge of this part.
    sides = (edge for face in shells[DASH] for edge in pairwise((*face, face[0])))
    cuts = sorted(_section(sides, nodes, y))
    x, z = cuts[0]
    if len(cuts) > 1 and cuts[1][0] - x < 1e-9:
        raise ValueError("ambiguous leading Camry dash edge")
    above = _height(glass, nodes, x, y)
    if above is None:
        raise ValueError("missing Camry windshield above the dash edge")

    # Use the same 1–3 diagonal as _height. Clamp each projection to the
    # actual triangle cut, including endpoints of the curved section.
    closest = (x, above)
    for a, b, c, d in glass:
        for i in (b, d):
            ys = nodes[a][1], nodes[i][1], nodes[c][1]
            if not min(ys) <= y < max(ys):
                continue
            start, end = _section(((a, i), (i, c), (c, a)), nodes, y)
            dx, dz = end[0] - start[0], end[1] - start[1]
            length2 = dx * dx + dz * dz
            if not length2:
                continue
            t = ((x - start[0]) * dx + (z - start[1]) * dz) / length2
            t = max(0.0, min(t, 1.0))
            point = start[0] + t * dx, start[1] + t * dz
            if dist(point, (x, z)) < dist(closest, (x, z)):
                closest = point
    return DashSection(lateral, x - base_x, above - z, closest[0] - base_x, dist(closest, (x, z)))


def _structural_section(
    shells: dict[int, Faces], nodes: dict[int, Point], x0: float, y0: float, offset: float
) -> StructuralSection:
    x = x0 + offset

    def heights(part: int) -> tuple[float | None, ...]:
        return tuple(_height(shells[part], nodes, x, y0 + dy) for dy in (-0.4, 0.0, 0.4))

    floor = heights(FLOOR)
    roof = heights(ROOF)
    spans = tuple(
        top - bottom if top is not None and bottom is not None else None
        for top, bottom in zip(roof, floor, strict=True)
    )
    left, middle, right = floor
    rise = None
    if left is not None and middle is not None and right is not None:
        rise = middle - (left + right) / 2

    member = None
    if roof[1] is not None:
        for pid in MEMBERS:
            z = _height(shells[pid], nodes, x, y0)
            if z is not None and (member is None or roof[1] - z > member[1]):
                member = pid, roof[1] - z
    return StructuralSection(offset, spans, rise, member)


def _floor_check(floor: Faces, nodes: dict[int, Point], glass: Point, lateral: float) -> FloorCheck:
    x, y, z = glass

    def mean_height(dx: float) -> float:
        left = _height(floor, nodes, x + dx, y - lateral)
        right = _height(floor, nodes, x + dx, y + lateral)
        if left is None or right is None:
            raise ValueError(f"missing Camry floor sample at X={dx:g}, Y=±{lateral:g} m")
        return (left + right) / 2

    # Extrapolate to the glass without pitching the vehicle axes.
    front, back = mean_height(0.4), mean_height(0.6)
    slope = (back - front) / 0.2
    intercept = front - 0.4 * slope
    residual = max(abs(mean_height(dx) - (intercept + dx * slope)) for dx in (0.5, 0.7, 0.8))
    return FloorCheck(lateral, z - intercept, residual)


def _check_shelf(shelf: Faces, trunk: Faces, nodes: dict[int, Point], x: float, y: float) -> None:
    """Check the opening between shelf hits and locate the trunk floor below the endpoint."""
    if _height(shelf, nodes, x, y) is not None:
        raise ValueError("expected a Camry rear shelf opening")
    for dx in (-0.10, 0.10):
        z = _height(shelf, nodes, x + dx, y)
        if z is None or not IN_TRUNK_M < z < ABOVE_SHELF_M:
            raise ValueError("expected Camry shelf hits ahead of and behind the opening")
    floor_z = _height(trunk, nodes, x, y)
    if floor_z is None or floor_z >= IN_TRUNK_M:
        raise ValueError("expected a Camry trunk floor below the endpoint")


def _camry_dimensions(
    lines: Iterable[bytes], *, assembly: Iterable[bytes] | None = None
) -> CamryDimensions:
    # Element connectivity precedes the nodes in this release.
    parts: dict[int, list[tuple[int, ...]]] = {LEFT: [], RIGHT: []}
    shells: dict[int, Faces] = {pid: [] for pid in (*WINDSHIELD, DASH, FLOOR, ROOF, *MEMBERS)}
    if assembly is not None:
        shells.update({SHELF: [], TRUNK: []})
    wanted = set(WHEEL_NODES)
    nodes: dict[int, Point] = {}
    card = b""
    for row in lines:
        if row.startswith(b"*"):
            card = row.strip()
        elif row.startswith(b"$"):
            continue
        elif card == b"*ELEMENT_SOLID":
            part = int(row[8:16])
            if part in parts:
                corners = tuple(int(row[i : i + 8]) for i in range(16, 80, 8))
                parts[part].append(corners)
                wanted.update(corners)
        elif card == b"*ELEMENT_SHELL":
            part = int(row[8:16])
            if part in shells:
                corners = tuple(int(row[i : i + 8]) for i in range(16, 48, 8))
                shells[part].append(corners)
                wanted.update(corners)
        elif card == b"*NODE":
            node = int(row[:8])
            if assembly is not None or node in wanted:
                # Rotate to rearward X and vehicle-right Y before translation.
                nodes[node] = (
                    -float(row[8:24]) / 1000,
                    -float(row[24:40]) / 1000,
                    float(row[40:56]) / 1000,
                )

    if not all(parts.values()) or not all(shells.values()) or not wanted.issubset(nodes):
        raise ValueError("incomplete Camry parts or nodes")

    glass = shells[WINDSHIELD[0]]
    if any(shells[pid] != glass for pid in WINDSHIELD[1:]):
        raise ValueError("expected matching Camry windshield layers")
    arcs = _glass_arcs(_boundary(glass), nodes)
    y = (nodes[arcs[0][0]][1] + nodes[arcs[0][-1]][1]) / 2
    crossings = [(_section(pairwise(arc), nodes, y)[0], arc) for arc in arcs]
    ((x0, z0), lower), ((x1, z1), _) = sorted(crossings, key=lambda item: item[0][1])
    floor = shells[FLOOR]
    floor_start = min(nodes[i][0] for face in floor for i in face)
    section_start = min(x for x, _ in _section(_boundary(floor), nodes, y))

    # Keep the mid-width glass cuts above independent of the wheel-based registration.
    cy = fsum(nodes[i][1] for i in WHEEL_NODES) / len(WHEEL_NODES)
    cx, cz = _section(pairwise(lower), nodes, cy)[0]
    inner, nominal, outer = (_floor_check(floor, nodes, (cx, cy, cz), b) for b in (0.3, 0.4, 0.5))
    origin = (cx, cy, cz - nominal.glass_height_m)

    def bounds(part: int) -> tuple[tuple[float, float], Point]:
        points = [nodes[i] for i in {i for cell in parts[part] for i in cell}]
        spans = [(min(axis), max(axis)) for axis in zip(*points, strict=True)]
        x, y, z = (sum(span) / 2 - base for span, base in zip(spans, origin, strict=True))
        return spans[1], (x, y, z)

    left, right = bounds(LEFT), bounds(RIGHT)
    openings = () if assembly is None else passages(assembly, nodes, x0, y)
    for route in openings:
        # Check each vertical leg against the panel and two nearby controls.
        x, station = x0 + route.x_m, y + route.y_m
        if route.panel == "shelf":
            _check_shelf(shells[SHELF], shells[TRUNK], nodes, x, station)
            continue
        hits = [_height(floor, nodes, x + dx, station) is not None for dx in (-0.03, 0, 0.03)]
        if hits != [True, False, True]:
            raise ValueError("expected each Camry opening between two front floor hits")
    return CamryDimensions(
        headrests=(left[0], right[0]),
        foam_volumes=(_foam_volume(parts[LEFT], nodes), _foam_volume(parts[RIGHT], nodes)),
        origin_m=origin,
        foam_centers_m=(left[1], right[1]),
        floor_checks=(inner, nominal, outer),
        dash_sections=tuple(_dash_section(shells, nodes, lower, cy, dy) for dy in (-0.4, 0.0, 0.4)),
        run_m=x1 - x0,
        rise_m=z1 - z0,
        floor_gap_m=floor_start - max(nodes[i][0] for i in lower),
        section_gap_m=section_start - x0,
        sections=tuple(
            _structural_section(shells, nodes, x0, y, dx)
            for dx in (1.0, 1.25, 1.40, 1.50, 1.55, 1.60)
        ),
        openings=openings,
    )


def camry_dimensions(path: Path, *, openings: bool = False) -> CamryDimensions:
    """Verify the official archive before interpreting revision-specific part IDs."""
    with path.open("rb") as source:
        digest = sha384()
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != SHA384:
            raise ValueError("SHA-384 mismatch for the 2012 Camry detailed v5a ZIP")
        source.seek(0)
        with ZipFile(source) as archive, archive.open(VEHICLE) as vehicle:
            if openings:
                # The connectivity precedes the nodes. Reopen for a second pass
                # rather than retaining every element alongside the node table.
                with archive.open(VEHICLE) as assembly:
                    return _camry_dimensions(
                        BufferedReader(vehicle), assembly=BufferedReader(assembly)
                    )
            return _camry_dimensions(BufferedReader(vehicle))
