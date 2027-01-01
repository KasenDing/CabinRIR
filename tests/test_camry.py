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
        # Two floor panels share a raised seam ending ahead of the side edges.
        7: (900, -500, 20),
        8: (900, 600, 30),
        9: (1650, 600, 30),
        10: (1650, -500, 20),
        11: (900, 0, 120),
        12: (1400, 0, 120),
        13: (900, -500, 1200),
        14: (900, 500, 1200),
        15: (1700, 500, 1280),
        16: (1700, -500, 1280),
        # Extend both panels forward with a longitudinal slope of -0.1.
        17: (250, -500, 85),
        18: (350, 0, 175),
        19: (280, 600, 92),
        20: (250, -500, 300),
        21: (250, 500, 300),
        22: (400, 0, 300),
    }
    glass = [(1, 2, 6, 6), (2, 3, 5, 6), (3, 4, 5, 5)]
    shells = [b"*ELEMENT_SHELL\n"]
    parts = {
        2000290: glass,
        2000647: glass,
        2000648: glass,
        2000685: [(20, 21, 22, 22)],
        2000125: [(17, 18, 11, 7), (18, 19, 8, 11), (7, 11, 12, 10), (11, 8, 9, 12)],
        2000222: [(13, 14, 15, 16)],
    }
    # Four overlapping triangles below the roof at the first station only.
    for part, z in ((2000277, 1200), (2000624, 1180), (2000286, 1190), (2000287, 1195)):
        i = len(points) + 1
        points[i], points[i + 1], points[i + 2] = (950, -100, z), (950, 100, z), (1100, 0, z)
        parts[part] = [(i, i + 1, i + 2, i + 2)]
    for part, faces in parts.items():
        for face in faces:
            fields = (100 + len(shells), part, *face)
            shells.append(("".join(f"{n:8d}" for n in fields) + "\n").encode())
    # Right first, with unrelated nodes outside both headrests. Full-width
    # node IDs can touch the preceding field without intervening whitespace.
    solids = [b"*ELEMENT_SOLID\n", b"$ eid, pid, eight nodes\n"]
    blocks = ((2001053, 300, 100), (123, -2000, 50), (2005052, -490, 120))
    for eid, (part, y, depth) in enumerate(blocks, 1):
        start = 10_000_000 + eid * 8
        ids = range(start, start + 8)
        solids.append(("".join(f"{n:8d}" for n in (eid, part, *ids)) + "\n").encode())
        for i, nid in enumerate(ids):
            x = 1200 + depth * (i % 4 in (1, 2))
            side = y + 210 * (i % 4 >= 2)
            z = 900 + 200 * (i // 4)
            points[nid] = (x, side, z)
    # Front and rear midpoints at 40 and 60 mm make each axle matter.
    points[3582811], points[3582815] = (-100, -700, 0), (-100, 780, 0)
    points[3582936], points[3582931] = (2600, -650, 0), (2600, 770, 0)
    nodes = [b"*NODE\n"]
    for nid, (x, y, z) in points.items():
        nodes.append(f"{nid:8d}{-x - shift:16.4f}{-y - shift:16.4f}{z + shift:16.4f}\n".encode())
    return [*shells, *solids, *nodes]


def test_lateral_limits_in_cabin_meters(camry: ModuleType) -> None:
    left, right = camry._camry_dimensions(iter(_records())).headrests
    assert left == pytest.approx((-0.490, -0.280))
    assert right == pytest.approx((0.300, 0.510))


@pytest.mark.parametrize("shift", [0, 1200])
def test_foam_volumes_in_cubic_meters(camry: ModuleType, shift: int) -> None:
    left, right = camry._camry_dimensions(_records(shift)).foam_volumes
    assert left.volume_m3 == pytest.approx(0.12 * 0.21 * 0.20)
    assert right.volume_m3 == pytest.approx(0.10 * 0.21 * 0.20)
    assert left.diagonal_half_range_m3 == pytest.approx(0)
    assert right.diagonal_half_range_m3 == pytest.approx(0)


def _stacked_cubes() -> dict[int, tuple[float, float, float]]:
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    return {4 * k + i: (x, y, k) for k in range(3) for i, (x, y) in enumerate(square)}


def test_warped_foam_face_only_counts_on_the_exterior(camry: ModuleType) -> None:
    nodes = _stacked_cubes()
    nodes[6] = (1, 1, 1.5)
    lower = tuple(range(8))
    # The two splits put the raised corner on one or both half-square triangles.
    # The extra half-metre contributes 1/12 or 1/6 m³ to the unit cube.
    outer = camry._foam_volume([lower], nodes)
    assert outer.volume_m3 == pytest.approx(1 + 1 / 8)
    assert outer.diagonal_half_range_m3 == pytest.approx(1 / 24)

    # Rotate the upper cell's node order so the local diagonals differ.
    upper = (5, 6, 7, 4, 9, 10, 11, 8)
    joined = camry._foam_volume([lower, upper], nodes)
    assert joined.volume_m3 == pytest.approx(2)
    assert joined.diagonal_half_range_m3 == pytest.approx(0)


def test_collapsed_foam_wedge(camry: ModuleType) -> None:
    nodes = _stacked_cubes()
    # Collapse the top of a unit cube onto one edge to give a triangular prism.
    wedge = (0, 1, 2, 3, 4, 4, 7, 7)
    result = camry._foam_volume([wedge], nodes)
    assert result.volume_m3 == pytest.approx(0.5)
    assert result.diagonal_half_range_m3 == pytest.approx(0)

    with pytest.raises(ValueError, match="wedge"):
        camry._foam_volume([(0, 1, 2, 3, 4, 7, 4, 7)], nodes)
    with pytest.raises(ValueError, match="opposite winding"):
        camry._foam_volume([wedge, wedge], nodes)


def test_invalid_foam_boundary_and_volume(camry: ModuleType) -> None:
    nodes = _stacked_cubes()
    with pytest.raises(ValueError, match="positive"):
        camry._foam_volume([(0, 3, 2, 1, 4, 7, 6, 5)], nodes)

    # Two positive bricks sharing only a vertical edge leave four faces on it.
    for i in (1, 2, 3, 5, 6, 7):
        x, y, z = nodes[i]
        nodes[i + 12] = (-x, -y, z)
    with pytest.raises(ValueError, match="boundary"):
        camry._foam_volume([tuple(range(8)), (0, 13, 14, 15, 4, 17, 18, 19)], nodes)


@pytest.mark.parametrize("shift", [0, 1200])
def test_glass_section_and_floor_gap(camry: ModuleType, shift: int) -> None:
    result = camry._camry_dimensions(iter(_records(shift)))
    # At mid-width, interpolate the lower (30, 315) and upper (750, 745) X,Z.
    assert result.run_m == pytest.approx(0.720)
    assert result.rise_m == pytest.approx(0.430)
    assert result.floor_gap_m == pytest.approx((250 - 240) / 1000)
    assert result.section_gap_m == pytest.approx((350 - 30) / 1000)


@pytest.mark.parametrize("shift", [0, 1200])
def test_headrest_positions_use_joint_station_and_extrapolated_floor(
    camry: ModuleType, shift: int
) -> None:
    result = camry._camry_dimensions(_records(shift))
    # Glass at (45, 50, 322.5) mm. At X = 900 the ±400 mm pair averages
    # (50 + 52.5)/2 mm. Extrapolating forward adds 85.5 mm to that height.
    expected = tuple((v + shift) / 1000 for v in (45, 50, 136.75))
    assert result.origin_m == pytest.approx(expected)
    left, right = result.foam_centers_m
    assert left == pytest.approx((1.215, -0.435, 0.86325))
    assert right == pytest.approx((1.205, 0.355, 0.86325))
    cuts = result.floor_checks
    assert [c.lateral_m for c in cuts] == [0.3, 0.4, 0.5]
    assert [c.glass_height_m for c in cuts] == pytest.approx([0.16825, 0.18575, 0.20325])
    assert all(c.max_residual_m == pytest.approx(0) for c in cuts)


@pytest.mark.parametrize("shift", [0, 1200])
def test_dash_offsets_use_each_local_glass_edge(camry: ModuleType, shift: int) -> None:
    result = camry._camry_dimensions(_records(shift))
    # The wheel centerline is at 50 mm. At Y = -350, 50 and 450 mm
    # the lower glass is at X = 100, 45 and 180 mm respectively.
    cuts = result.dash_sections
    assert [s.lateral_m for s in cuts] == [-0.4, 0.0, 0.4]
    assert [s.vertical_x_m for s in cuts] == pytest.approx([0.150, 0.205, 0.070])
    assert all(0 < s.distance_m < s.vertical_gap_m for s in cuts)


@pytest.mark.parametrize("height, nearest_x, gap", [(0.2, 0.4, 0.08**0.5), (-0.8, 0, 1)])
def test_dash_projection_on_inclined_glass(
    camry: ModuleType, height: float, nearest_x: float, gap: float
) -> None:
    # In this section the glass runs from (0, 0) to (1, 1). In the
    # second case the infinite line would put the foot outside the sheet.
    nodes = {
        1: (0, -1, 0),
        2: (0, 1, 0),
        3: (1, 1, 1),
        4: (1, -1, 1),
        5: (0.6, -1, height),
        6: (0.6, 1, height),
        7: (1, 0, height),
    }
    shells = {camry.WINDSHIELD[0]: [(1, 2, 3, 4)], camry.DASH: [(5, 6, 7, 7)]}
    cut = camry._dash_section(shells, nodes, [1, 2], 0.0, 0.0)
    assert cut.vertical_x_m == pytest.approx(0.6)
    assert cut.vertical_gap_m == pytest.approx(0.6 - height)
    assert cut.nearest_x_m == pytest.approx(nearest_x)
    assert cut.distance_m == pytest.approx(gap)


def test_dash_uses_piecewise_glass_cut_and_tolerates_rear_seams(camry: ModuleType) -> None:
    # The 1–3 diagonal puts the middle of the cut at (0.5, 0.5).
    # Joining the outer edges directly would put it at (0.5, 0).
    nodes = {
        1: (0, -1, 0),
        2: (0, 1, 0),
        3: (1, 1, 1),
        4: (1, -1, -1),
        5: (0.3, -1, 0.1),
        6: (0.3, 1, 0.1),
        7: (0.6, 1, 0.1),
        8: (0.6, -1, 0.1),
        9: (1, 0, 0),
        10: (1, 0, 0.1),
    }
    shells = {
        camry.WINDSHIELD[0]: [(1, 2, 3, 4)],
        camry.DASH: [(5, 6, 7, 8), (7, 8, 9, 9), (7, 8, 10, 10)],
    }
    cut = camry._dash_section(shells, nodes, [1, 2], 0.0, 0.0)
    assert cut.vertical_gap_m == pytest.approx(0.2)
    assert cut.nearest_x_m == pytest.approx(0.2)
    assert cut.distance_m == pytest.approx(0.02**0.5)


def test_dash_requires_one_leading_edge_under_glass(camry: ModuleType) -> None:
    nodes = {
        1: (0, -1, 0),
        2: (0, 1, 0),
        3: (1, 1, 1),
        4: (1, -1, 1),
        5: (2, -1, 0),
        6: (2, 1, 0),
        7: (3, 0, 0),
    }
    shells = {camry.WINDSHIELD[0]: [(1, 2, 3, 4)], camry.DASH: [(5, 6, 7, 7)]}
    with pytest.raises(ValueError, match="windshield above"):
        camry._dash_section(shells, nodes, [1, 2], 0.0, 0.0)
    shells[camry.DASH].append((6, 5, 7, 7))
    with pytest.raises(ValueError, match="ambiguous leading"):
        camry._dash_section(shells, nodes, [1, 2], 0.0, 0.0)


def test_floor_check_reports_departure_from_line_and_rejects_missing_side(
    camry: ModuleType,
) -> None:
    # Flat up to 0.6 m, with the right side dropping 20 mm by 0.8 m.
    nodes = {
        1: (0.3, -0.5, 0),
        2: (0.3, 0.5, 0),
        3: (0.6, 0.5, 0),
        4: (0.6, -0.5, 0),
        5: (0.8, 0.5, -0.02),
        6: (0.8, -0.5, 0),
    }
    floor = [(1, 2, 3, 4), (4, 3, 5, 6)]
    cut = camry._floor_check(floor, nodes, (0, 0, 0.7), 0.5)
    assert cut.glass_height_m == pytest.approx(0.7)
    assert cut.max_residual_m == pytest.approx(0.01)
    with pytest.raises(ValueError, match="missing Camry floor sample"):
        camry._floor_check(floor, nodes, (0, 0.1, 0.7), 0.5)


def test_position_table_uses_signed_sedan_minus_foam_distances(camry: ModuleType) -> None:
    from check_vehicle_evidence import position_table

    table = position_table(camry._camry_dimensions(_records()))
    assert "| 0.40 | 0.185750 | 0.000000 |" in table
    assert "| Left X | 1.047590 | 1.215000 | -0.167410 |" in table
    assert "| Left Y | -0.380000 | -0.435000 | +0.055000 |" in table
    assert "| Right Y | 0.380000 | 0.355000 | +0.025000 |" in table
    assert "| Right Z | 0.783200 | 0.863250 | -0.080050 |" in table
    assert "Vertical gap | Nearest X | Distance in cut" in table
    assert "| 0.00 | 0.205000 |" in table


@pytest.mark.parametrize("shift", [0, 1200])
def test_matched_roof_and_floor_sections(camry: ModuleType, shift: int) -> None:
    cuts = camry._camry_dimensions(_records(shift)).sections
    assert [cut.x_m for cut in cuts] == [1.0, 1.25, 1.4, 1.5, 1.55, 1.6]
    # X = 30 + 1000 mm. The roof is at 1213 mm, the floor at 40, 120 and 60 mm.
    assert cuts[0].spans_m == pytest.approx((1.173, 1.093, 1.153))
    assert cuts[0].floor_rise_m == pytest.approx(0.070)
    part, drop = cuts[0].member
    assert part == 2000624 and drop == pytest.approx(0.033)
    assert cuts[1].member is None
    # The center floor ends 30 mm before this cut. Preserve both side samples.
    assert cuts[2].spans_m == pytest.approx((1.213, None, 1.193))
    assert cuts[2].floor_rise_m is None


def test_warped_quad_and_multiple_heights(camry: ModuleType) -> None:
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 2), 4: (0, 1, 0)}
    faces = [(1, 2, 3, 4)]
    # The 1–3 diagonal gives 1 m at the center. The other diagonal would give 0.
    assert camry._height(faces, nodes, 0.5, 0.5) == pytest.approx(1)
    faces.append((1, 2, 4, 4))
    with pytest.raises(ValueError, match="multiple Camry sheet heights"):
        camry._height(faces, nodes, 0.25, 0.25)


def test_missing_part_or_referenced_node(camry: ModuleType) -> None:
    records = _records()
    with pytest.raises(ValueError):
        camry._camry_dimensions(records[:-1])
    with pytest.raises(ValueError, match="incomplete Camry"):
        camry._camry_dimensions(line for line in records if not line.startswith(b" 3582811"))
    # Leave all coordinates but remove a required part.
    for part in (b" 2001053", b" 2000647", b" 2000125", b" 2000222", b" 2000624", b" 2000685"):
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


def test_trunk_endpoint_below_shelf_and_above_floor(camry: ModuleType) -> None:
    nodes, faces = {}, []
    for x, z in [(-0.1, 1.03), (0.1, 1.04), (0.0, 0.45)]:
        first = len(nodes)
        for dx, y in [(-0.02, -1), (0.02, -1), (0.02, 1), (-0.02, 1)]:
            nodes[len(nodes)] = x + dx, y, z
        faces.append(tuple(range(first, first + 4)))
    camry._check_shelf(faces[:2], faces[2:], nodes, 0.0, 0.0)
    for shelf, floor in [(faces[:1], faces[2:]), (faces, faces[2:]), (faces[:2], [])]:
        with pytest.raises(ValueError, match="shelf|trunk"):
            camry._check_shelf(shelf, floor, nodes, 0.0, 0.0)
    for i in range(8, 12):
        nodes[i] = (*nodes[i][:2], 0.75)
    with pytest.raises(ValueError, match="trunk"):
        camry._check_shelf(faces[:2], faces[2:], nodes, 0.0, 0.0)


@pytest.mark.parametrize("flags", [[], ["--openings"], ["--headrest-paths"]])
def test_reject_unverified_archive_before_parsing(tmp_path: Path, flags: list[str]) -> None:
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"invalid")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "check_vehicle_evidence.py"),
            "--camry",
            str(archive),
            *flags,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "SHA-384" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("option", ["--openings", "--headrest-paths"])
def test_comparisons_require_local_archive(option: str) -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_vehicle_evidence.py"), option],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert f"{option} requires --camry ZIP" in result.stderr
    assert not result.stdout
