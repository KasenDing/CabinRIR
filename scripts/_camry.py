"""Projected dimensions in the CCSA 2012 Camry detailed v5a release only."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha384
from io import BufferedReader
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

# CCSA at George Mason University and FHWA. Release and usage notes in VEHICLE_CHECKS.md.
# https://www.ccsa.gmu.edu/models/2012-toyota-camry/
SHA384 = (
    "ab781414ef68e424b2ccf1560a2ed9d43f558ae98fe0d10c"
    "3ea849ff6f4fdedae9716912005b45375bbc2e8bcf0dfc38"
)
VEHICLE = "2012-toyota-camry-detailed-v5a/camry-detailed-v5a.key"
LEFT, RIGHT = 2005052, 2001053  # foam solids, excluding the support bars
WINDSHIELD = (2000290, 2000647, 2000648)  # midlayer, top and bottom reference shells
FLOOR = 2000125  # 116_floorfront
ROOF = 2000222  # 301_roofouter
MEMBERS = (2000277, 2000624, 2000286, 2000287)  # front header bracket, crossmembers and bow
Spans = tuple[tuple[float, float], tuple[float, float]]
Point = tuple[float, float, float]
Edge = tuple[int, int]
Faces = list[tuple[int, ...]]


@dataclass(frozen=True)
class StructuralSection:
    """Vertical shell separations, independent of trim and the translation to cabin axes."""

    x_m: float
    spans_m: tuple[float | None, ...]  # left, middle, right
    floor_rise_m: float | None
    member: tuple[int, float] | None  # part and drop below the roof at mid-width


@dataclass(frozen=True)
class CamryDimensions:
    headrests: Spans
    run_m: float
    rise_m: float
    floor_gap_m: float
    section_gap_m: float
    sections: tuple[StructuralSection, ...]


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
        raise ValueError("missing Camry boundary at the windshield section")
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


def _camry_dimensions(lines: Iterable[bytes]) -> CamryDimensions:
    # Element connectivity precedes the nodes in this release.
    parts: dict[int, set[int]] = {LEFT: set(), RIGHT: set()}
    shells: dict[int, Faces] = {pid: [] for pid in (*WINDSHIELD, FLOOR, ROOF, *MEMBERS)}
    wanted: set[int] = set()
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
                parts[part].update(corners)
                wanted.update(corners)
        elif card == b"*ELEMENT_SHELL":
            part = int(row[8:16])
            if part in shells:
                corners = tuple(int(row[i : i + 8]) for i in range(16, 48, 8))
                shells[part].append(corners)
                wanted.update(corners)
        elif card == b"*NODE":
            node = int(row[:8])
            if node in wanted:
                # Rotate to rearward X and vehicle-right Y. Translation cancels.
                nodes[node] = (
                    -float(row[8:24]) / 1000,
                    -float(row[24:40]) / 1000,
                    float(row[40:56]) / 1000,
                )

    if not all(parts.values()) or not all(shells.values()) or nodes.keys() != wanted:
        raise ValueError("incomplete Camry parts or nodes")

    def span(part: int) -> tuple[float, float]:
        values = [nodes[node][1] for node in parts[part]]
        return min(values), max(values)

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
    return CamryDimensions(
        headrests=(span(LEFT), span(RIGHT)),
        run_m=x1 - x0,
        rise_m=z1 - z0,
        floor_gap_m=floor_start - max(nodes[i][0] for i in lower),
        section_gap_m=section_start - x0,
        sections=tuple(
            _structural_section(shells, nodes, x0, y, dx)
            for dx in (1.0, 1.25, 1.40, 1.50, 1.55, 1.60)
        ),
    )


def camry_dimensions(path: Path) -> CamryDimensions:
    """Verify the official archive before interpreting revision-specific part IDs."""
    with path.open("rb") as source:
        digest = sha384()
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != SHA384:
            raise ValueError("SHA-384 mismatch for the 2012 Camry detailed v5a ZIP")
        source.seek(0)
        with ZipFile(source) as archive, archive.open(VEHICLE) as vehicle:
            return _camry_dimensions(BufferedReader(vehicle))
