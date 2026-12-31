"""Check the Camry comparison with synthetic fixed-width records only."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def camry(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import _camry

    return _camry


def _records(shift: int = 0) -> list[bytes]:
    # Cabin axes in mm. Two triangles and one quad share the internal glass edges.
    points = {
        1: (200, -600, 420),
        2: (0, -100, 300),
        3: (120, 300, 360),
        4: (240, 600, 420),
        5: (780, 100, 760),
        6: (660, -300, 700),
        7: (600, -400, 0),
        8: (850, 600, 0),
        9: (1400, 600, 0),
        10: (1400, -400, 0),
    }
    glass = [(1, 2, 6, 6), (2, 3, 5, 6), (3, 4, 5, 5)]
    shells = [b"*ELEMENT_SHELL\n"]
    parts = {2000290: glass, 2000647: glass, 2000648: glass, 2000125: [(7, 8, 9, 10)]}
    for part, faces in parts.items():
        for face in faces:
            fields = (100 + len(shells), part, *face)
            shells.append(("".join(f"{n:8d}" for n in fields) + "\n").encode())
    # Right first, with unrelated nodes outside both headrests. Full-width
    # node IDs can touch the preceding field without intervening whitespace.
    solids = [b"*ELEMENT_SOLID\n", b"$ eid, pid, eight nodes\n"]
    for eid, (part, y) in enumerate(((2001053, 300), (123, -2000), (2005052, -490)), 1):
        start = 10_000_000 + eid * 8
        ids = range(start, start + 8)
        solids.append(("".join(f"{n:8d}" for n in (eid, part, *ids)) + "\n").encode())
        for i, nid in enumerate(ids):
            x = 1200 + 100 * (i % 4 in (1, 2))
            side = y + 210 * (i % 4 >= 2)
            z = 900 + 200 * (i // 4)
            points[nid] = (x, side, z)
    nodes = [b"*NODE\n"]
    for nid, (x, y, z) in points.items():
        nodes.append(f"{nid:8d}{-x - shift:16.4f}{-y - shift:16.4f}{z + shift:16.4f}\n".encode())
    return [*shells, *solids, *nodes]


def test_lateral_limits_in_cabin_meters(camry: ModuleType) -> None:
    left, right = camry._camry_dimensions(iter(_records())).headrests
    assert left == pytest.approx((-0.490, -0.280))
    assert right == pytest.approx((0.300, 0.510))


@pytest.mark.parametrize("shift", [0, 1200])
def test_glass_section_and_floor_gap(camry: ModuleType, shift: int) -> None:
    result = camry._camry_dimensions(iter(_records(shift)))
    # At mid-width, interpolate the lower (30, 315) and upper (750, 745) X,Z.
    assert result.run_m == pytest.approx(0.720)
    assert result.rise_m == pytest.approx(0.430)
    assert result.floor_gap_m == pytest.approx((600 - 240) / 1000)
    assert result.section_gap_m == pytest.approx((700 - 30) / 1000)


def test_missing_part_or_referenced_node(camry: ModuleType) -> None:
    records = _records()
    with pytest.raises(ValueError):
        camry._camry_dimensions(records[:-1])
    # Leave all coordinates but remove a solid, a laminate or the front floor.
    for part in (b" 2001053", b" 2000647", b" 2000125"):
        with pytest.raises(ValueError):
            camry._camry_dimensions(line for line in records if line[8:16] != part)


def test_bad_glass_perimeter_or_layer_mismatch(camry: ModuleType) -> None:
    records = _records()
    # Removing the middle quad on each layer leaves two disjoint triangle loops.
    quad = b"       2       3       5       6\n"
    with pytest.raises(ValueError, match="windshield"):
        camry._camry_dimensions(line for line in records if not line.endswith(quad))
    # Removing it on just one layer leaves the same set of nodes in all three.
    with pytest.raises(ValueError, match="windshield layers"):
        camry._camry_dimensions(line for line in records if not line.endswith(b" 2000648" + quad))


def test_reject_unverified_archive_before_parsing(tmp_path: Path) -> None:
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"invalid")
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_vehicle_evidence.py"), "--camry", str(archive)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "SHA-384" in result.stderr
    assert not result.stdout
