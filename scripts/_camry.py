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
Spans = tuple[tuple[float, float], tuple[float, float]]
Point = tuple[float, float, float]
Edge = tuple[int, int]


@dataclass(frozen=True)
class CamryDimensions:
    headrests: Spans
    run_m: float
    rise_m: float
    floor_gap_m: float
    section_gap_m: float


def _boundary(faces: list[tuple[int, ...]]) -> list[Edge]:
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


def _camry_dimensions(lines: Iterable[bytes]) -> CamryDimensions:
    # Element connectivity precedes the nodes in this release.
    parts: dict[int, set[int]] = {LEFT: set(), RIGHT: set()}
    shells: dict[int, list[tuple[int, ...]]] = {pid: [] for pid in (*WINDSHIELD, FLOOR)}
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
