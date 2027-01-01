"""Check route clearance against synthetic fixed-width Camry elements."""

from itertools import product
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def openings(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import _camry_openings

    return _camry_openings


def _row(*fields: int) -> bytes:
    return ("".join(f"{n:8d}" for n in fields) + "\n").encode()


def test_nearest_part_per_leg(openings: ModuleType) -> None:
    route = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))
    nodes = {
        1: (0.25, 0.125, -0.0625),
        2: (0.5, 0.125, -0.125),
        3: (0.5, 0.25, -0.125),
        4: (1.125, 1, 0.625),
        5: (1.0625, 1, 0.375),
        6: (1, 1, 0.5),  # Orientation node on the route, off the beam axis.
    }
    corners = product((1.5, 1.25), (0.375, 0.625), (-0.375, -0.0625))
    nodes.update(enumerate(corners, 10_000_000))
    lines = [
        b"*ELEMENT_SHELL\n",
        _row(1, 11, 1, 2, 3, 3),
        b"*ELEMENT_SOLID\n",
        b"$ eid, pid, eight nodes\n",
        _row(2, 22, *range(10_000_000, 10_000_008)),
        b"*ELEMENT_BEAM\n",
        _row(3, 33, 4, 5, 6),
        b"*ELEMENT_MASS\n",
        _row(4, 44, 6),
    ]
    # The first leg clears the shell by 1/8 in y and 1/16 in z. Take the larger.
    expected = ((0.125, 11), (0.25, 22), (0.0625, 33))
    paths = (route, route[::-1])
    assert openings.trace(iter(lines), nodes, paths) == (expected, expected[::-1])


@pytest.mark.parametrize("x", [0.5, 1.0])
def test_crossing_and_endpoint_contact(openings: ModuleType, x: float) -> None:
    nodes = {1: (x, 1, 0), 2: (x, 0, 1), 3: (x, -1, 0), 4: (x, 0, -1)}
    route = ((0, 0, -0.5), (1, 0, -0.5))
    for face in ((1, 2, 3, 4), (4, 3, 2, 1)):
        lines = [b"*ELEMENT_SHELL\n", _row(1, 42, *face)]
        assert openings.trace(lines, nodes, [route]) == (((0.0, 42),),)


@pytest.mark.parametrize("end", [(0, 0, 0), (1, 1, 0)])
def test_reject_invalid_leg(openings: ModuleType, end: tuple[int, int, int]) -> None:
    lines = [b"*ELEMENT_BEAM\n", _row(1, 11, 1, 2)]
    with pytest.raises(ValueError, match="axis-aligned"):
        openings.trace(lines, {1: (0, 1, 0), 2: (1, 1, 0)}, [((0, 0, 0), end)])


def test_reject_incomplete_geometry(openings: ModuleType) -> None:
    route = ((0, 0, 0), (1, 0, 0))
    nodes = {1: (0, 1, 0), 2: (1, 1, 0), 3: (float("nan"), 0, 0)}
    beam = [b"*ELEMENT_BEAM\n", _row(1, 11, 1, 2)]
    with pytest.raises(ValueError, match="route"):
        openings.trace(beam, nodes, [])
    with pytest.raises(ValueError, match="finite route"):
        openings.trace(beam, nodes, [route, ((0, 0, 1),)])
    for bad_id in (3, 4):
        with pytest.raises(ValueError):
            openings.trace([*beam, _row(2, 22, 1, bad_id)], nodes, [route])
    with pytest.raises(ValueError, match="elements"):
        openings.trace([b"*ELEMENT_MASS\n", _row(1, 11, 1)], nodes, [route])
    with pytest.raises(ValueError, match="elements"):
        openings.trace(beam, nodes, [route], expected_elements=2)


@pytest.mark.parametrize("offset, clear", [(0.0, False), (0.015, False), (0.020, True)])
def test_paired_passages(
    openings: ModuleType, monkeypatch: pytest.MonkeyPatch, offset: float, clear: bool
) -> None:
    from check_vehicle_evidence import opening_table

    x0, y0 = 1.2, -2.1
    nodes = {
        1: (x0 + 0.737, y0 - 0.596, 0.2),
        2: (x0 + 0.737, y0 - 0.596, 0.3),
        3: (x0 + 0.736 + offset, y0 + 0.591, 0.2),
        4: (x0 + 0.736 + offset, y0 + 0.591, 0.3),
    }
    lines = [b"*ELEMENT_BEAM\n", _row(1, 11, 1, 2), _row(2, 22, 3, 4)]
    monkeypatch.setattr(openings, "_V5A_ELEMENTS", 2)
    left, right = openings.passages(iter(lines), nodes, x0, y0)[:2]
    assert left.gaps[2] == (0.0, 11)
    assert right.gaps[2] == (pytest.approx(offset), 22)
    assert not left.clear and right.clear is clear
    rows = opening_table((left, right)).splitlines()
    assert "Excludes shell thickness" in rows[1]
    assert rows[-2].endswith("| unresolved |")
    assert rows[-1].endswith("| clear |" if clear else "| unresolved |")

    nodes[5] = (x0, y0 + 1.09, 0.2)
    with pytest.raises(ValueError, match="exits"):
        openings.passages(lines, nodes, x0, y0)


@pytest.mark.parametrize("offset, clear", [(0.0, False), (0.05, False), (0.06, True)])
def test_trunk_passages_share_the_cabin_approach(
    openings: ModuleType, monkeypatch: pytest.MonkeyPatch, offset: float, clear: bool
) -> None:
    from check_vehicle_evidence import opening_table

    x0, y0 = -1.9, 0.13
    x = x0 + 2.795
    nodes = {
        1: (x0 + 2.3, y0, 1.1),
        2: (x0 + 2.3, y0, 1.14),
        3: (x + offset, y0 - 0.395, 0.9),
        4: (x + offset, y0 - 0.395, 1.0),
    }
    lines = [b"*ELEMENT_BEAM\n", _row(1, 11, 1, 2), _row(2, 22, 3, 4)]
    monkeypatch.setattr(openings, "_V5A_ELEMENTS", 2)
    routes = openings.passages(iter(lines), nodes, x0, y0)
    left, right = routes[2:]
    assert left.gaps[:4] == right.gaps[:4]
    assert left.gaps[1] == (pytest.approx(0.06), 11)
    assert left.gaps[5] == (pytest.approx(offset), 22)
    assert left.clear is clear and right.clear
    rows = opening_table(routes).splitlines()
    assert "0.05 m half-width" in rows[-4]
    assert rows[-2].endswith("| clear |" if clear else "| unresolved |")
    assert rows[-1].endswith("| clear |")

    # A barrier across the shared approach affects both exits to the trunk.
    nodes[2] = (x0 + 2.3, y0, 1.21)
    front_l, front_r, left, right = openings.passages(iter(lines), nodes, x0, y0)
    assert front_l.clear and front_r.clear
    assert not left.clear and not right.clear
