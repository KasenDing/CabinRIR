"""Check two routes through the CCSA / FHWA Camry v5a reference elements."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from math import inf, isfinite

Point = tuple[float, float, float]
Gap = tuple[float, int]  # conservative clearance in metres and limiting part
# BEAM's third node sets orientation. Only the first two define its axis.
_CORNERS = {b"*ELEMENT_SHELL": 4, b"*ELEMENT_SOLID": 8, b"*ELEMENT_BEAM": 2}
_V5A_ELEMENTS = 2_032_594 + 218_785 + 5_886  # shells, solids and beams
HALF_WIDTH_M = 0.015


@dataclass(frozen=True)
class Passage:
    side: str
    x_m: float
    y_m: float
    gaps: tuple[Gap, ...]

    @property
    def clear(self) -> bool:
        # Treat roundoff at contact as unresolved.
        return min(gap for gap, _ in self.gaps) > HALF_WIDTH_M + 1e-12


def trace(
    lines: Iterable[bytes],
    nodes: dict[int, Point],
    route: tuple[Point, ...],
    *,
    expected_elements: int | None = None,
) -> tuple[Gap, ...]:
    """Minimum L-infinity separation from each axial leg to any element box."""
    if len(route) < 2 or any(len(p) != 3 or not all(map(isfinite, p)) for p in route):
        raise ValueError("expected a finite route in three dimensions")
    legs = []
    for a, b in pairwise(route):
        if sum(x != y for x, y in zip(a, b, strict=True)) != 1:
            raise ValueError("expected nonzero axis-aligned segments")
        legs.append(tuple((min(x, y), max(x, y)) for x, y in zip(a, b, strict=True)))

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
    return tuple(best)


def passages(
    lines: Iterable[bytes], nodes: dict[int, Point], x0: float, y0: float
) -> tuple[Passage, ...]:
    """Trace from below the roof out through each footwell in one element pass."""
    if any(abs(p[1] - y0) >= 1.10 - HALF_WIDTH_M for p in nodes.values()):
        raise ValueError("expected both route exits beyond the vehicle")
    stations = (("Left", 0.737, -0.596), ("Right", 0.736, 0.591))
    routes = []
    for _, dx, dy in stations:
        x, y = x0 + dx, y0 + dy
        routes.append(
            (
                (x0 + 1.0, y0, 1.130),
                (x, y0, 1.130),
                (x, y, 1.130),
                (x, y, 0.050),
                (x, y0 + (1.10 if dy > 0 else -1.10), 0.050),
            )
        )
    # Walk from the left exit through the common start to the right exit.
    left, right = routes
    gaps = trace(lines, nodes, left[:0:-1] + right, expected_elements=_V5A_ELEMENTS)
    return (
        Passage(*stations[0], gaps[:4][::-1]),
        Passage(*stations[1], gaps[4:]),
    )
