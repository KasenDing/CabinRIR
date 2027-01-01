"""Check floor and shelf passages in the CCSA / FHWA Camry v5a reference elements."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import inf, isfinite

Point = tuple[float, float, float]
Gap = tuple[float, int]  # conservative clearance in metres and limiting part
# BEAM's third node sets orientation. Only the first two define its axis.
_CORNERS = {b"*ELEMENT_SHELL": 4, b"*ELEMENT_SOLID": 8, b"*ELEMENT_BEAM": 2}
_V5A_ELEMENTS = 2_032_594 + 218_785 + 5_886  # shells, solids and beams
HALF_WIDTH_M = {"floor": 0.015, "shelf": 0.050}
ABOVE_SHELF_M = 1.110
IN_TRUNK_M = 0.700


@dataclass(frozen=True)
class Passage:
    panel: str
    side: str
    x_m: float
    y_m: float
    gaps: tuple[Gap, ...]

    @property
    def clear(self) -> bool:
        # Treat roundoff at contact as unresolved.
        return min(gap for gap, _ in self.gaps) > HALF_WIDTH_M[self.panel] + 1e-12


def trace(
    lines: Iterable[bytes],
    nodes: dict[int, Point],
    routes: Sequence[tuple[Point, ...]],
    *,
    expected_elements: int | None = None,
) -> tuple[tuple[Gap, ...], ...]:
    """Find minimum L-infinity gaps for all routes in a single pass over the elements."""
    if not routes:
        raise ValueError("expected at least one route")
    # Both trunk routes follow the same legs over the rear seats.
    indices: dict[tuple[Point, Point], int] = {}
    for route in routes:
        if len(route) < 2 or any(len(p) != 3 or not all(map(isfinite, p)) for p in route):
            raise ValueError("expected a finite route in three dimensions")
        for a, b in pairwise(route):
            if sum(x != y for x, y in zip(a, b, strict=True)) != 1:
                raise ValueError("expected nonzero axis-aligned segments")
            indices.setdefault((a, b), len(indices))

    legs = [tuple((min(x, y), max(x, y)) for x, y in zip(a, b, strict=True)) for a, b in indices]

    best = [(inf, 0)] * len(legs)
    seen = 0
    count = 0
    for row in lines:
        if row.startswith(b"*"):
            count = _CORNERS.get(row.strip(), 0)
        elif count and not row.startswith(b"$"):
            seen += 1
            try:
                points = [nodes[int(row[i : i + 8])] for i in range(16, 16 + 8 * count, 8)]
            except KeyError as exc:
                raise ValueError("missing Camry element node") from exc
            if not all(len(p) == 3 and all(map(isfinite, p)) for p in points):
                raise ValueError("invalid Camry element coordinates")
            xs, ys, zs = zip(*points, strict=True)
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            z0, z1 = min(zs), max(zs)
            for j, ((xa, xb), (ya, yb), (za, zb)) in enumerate(legs):
                gap = max(0.0, x0 - xb, xa - x1, y0 - yb, ya - y1, z0 - zb, za - z1)
                if gap < best[j][0]:
                    best[j] = gap, int(row[8:16])
    if not seen or (expected_elements is not None and seen != expected_elements):
        raise ValueError(f"incomplete Camry reference elements (read {seen})")
    return tuple(tuple(best[indices[leg]] for leg in pairwise(route)) for route in routes)


def passages(
    lines: Iterable[bytes], nodes: dict[int, Point], x0: float, y0: float
) -> tuple[Passage, ...]:
    """Trace from below the roof to the exterior and into the trunk."""
    if any(abs(p[1] - y0) >= 1.10 - HALF_WIDTH_M["floor"] for p in nodes.values()):
        raise ValueError("expected both route exits beyond the vehicle")
    start = (x0 + 1.0, y0, 1.130)
    stations = (
        ("floor", "Left", 0.737, -0.596),
        ("floor", "Right", 0.736, 0.591),
        ("shelf", "Left", 2.795, -0.395),
        ("shelf", "Right", 2.795, 0.385),
    )
    routes: list[tuple[Point, ...]] = []
    for panel, _, dx, dy in stations:
        x, y = x0 + dx, y0 + dy
        if panel == "floor":
            exit_y = y0 + (1.10 if dy > 0 else -1.10)
            routes.append((start, (x, y0, 1.130), (x, y, 1.130), (x, y, 0.050), (x, exit_y, 0.050)))
        else:
            routes.append(
                (
                    start,
                    (start[0], y0, 1.200),
                    (x0 + 2.650, y0, 1.200),
                    (x0 + 2.650, y0, ABOVE_SHELF_M),
                    (x, y0, ABOVE_SHELF_M),
                    (x, y, ABOVE_SHELF_M),
                    (x, y, IN_TRUNK_M),
                )
            )
    gaps = trace(lines, nodes, routes, expected_elements=_V5A_ELEMENTS)
    return tuple(Passage(*station, result) for station, result in zip(stations, gaps, strict=True))
