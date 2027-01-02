"""Black-box checks for independent seats in the optional cabin builder."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from cabinrir.geometry import CabinSpec, InteriorSpec, load_cabin_spec

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
import numpy as np
import trimesh

from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import CabinShell
from cabinrir.geometry.spec import HEADREST_WIDTH_M
from cabinrir.geometry.verify import verify_shell
from cabinrir.materials import load_material_profile
from cabinrir.surfaces import SHELL_TAGS

pytestmark = pytest.mark.geometry

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PRESETS = ("coupe", "hatchback", "mpv_3row", "pickup", "sedan", "suv")


def _check_mesh(cabin: CabinShell, spec: CabinSpec) -> None:
    assert spec.interior is not None
    mesh, report = cabin.mesh, cabin.report
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.body_count == 1 and mesh.euler_number == 2
    assert 1.5 <= report.volume_m3 <= 7.0
    assert report.volume_m3 == pytest.approx(-mesh.volume)
    assert len(cabin.tags) == report.triangle_count == len(mesh.faces)
    assert set(cabin.tags) == SHELL_TAGS | {f"seat_{spec.interior.seat_trim_type}"}
    assert set(report.area_by_tag_m2) == set(cabin.tags)
    assert sum(report.area_by_tag_m2.values()) == pytest.approx(mesh.area)
    assert min(report.minimum_edge_m, report.minimum_altitude_m) >= spec.minimum_feature_size_m()


def _seat_patches(cabin: CabinShell, layout: InteriorSpec) -> list[trimesh.Trimesh]:
    """Recover the seat order from geometry alone, independent of triangle order."""
    mask = np.asarray(cabin.tags) == f"seat_{layout.seat_trim_type}"
    seats = cabin.mesh.submesh([mask], append=True, repair=False)
    patches = seats.split(only_watertight=False, repair=False)
    assert len(patches) == sum(layout.row_sizes)

    references = [layout.row1_x, layout.row2_x]
    if layout.row3_x is not None:
        references.append(layout.row3_x)
    rows: list[list[trimesh.Trimesh]] = [[] for _ in references]
    for patch in patches:
        x = patch.bounds[:, 0].mean()
        row = np.argmin(np.abs(np.asarray(references) - x))
        rows[row].append(patch)
    assert tuple(map(len, rows)) == layout.row_sizes
    for row in rows:
        row.sort(key=lambda patch: patch.bounds[:, 1].mean())
        if len(row) > 1:
            assert row[0].bounds[:, 1].mean() < 0 < row[-1].bounds[:, 1].mean()
    return [seat for row in rows for seat in row]


@pytest.mark.parametrize("preset", PRESETS)
def test_separate_floor_attached_seats(preset: str) -> None:
    spec = load_cabin_spec(CONFIGS / f"vehicles/{preset}.json")
    layout = spec.interior
    assert layout is not None
    cabin = build_cabin(spec, seats=True)
    _check_mesh(cabin, spec)
    fixed = build_cabin(spec).report
    count = sum(layout.row_sizes)
    assert cabin.report.volume_m3 < fixed.volume_m3
    for tag, area in fixed.area_by_tag_m2.items():
        contact = count * 0.16 * 0.20 if tag == "carpet" else 0
        assert cabin.report.area_by_tag_m2[tag] == pytest.approx(area - contact, abs=1e-9)
    profile = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")
    assert set(cabin.tags) <= profile.surfaces.keys()
    centers = (y for row in layout.seat_rows_y for y in row)
    for seat, center in zip(_seat_patches(cabin, layout), centers, strict=True):
        # Each seat has a single open rim, joined to the passenger floor.
        assert seat.euler_number == 1
        rim = seat.edges_unique[np.bincount(seat.edges_unique_inverse) == 1]
        assert len(rim) > 0
        np.testing.assert_allclose(seat.vertices[rim, 2], 0, atol=1e-10)
        assert np.all(seat.triangles_center[:, 2] > 0)

        # The top of the wider backrest is visible on both sides of the headrest.
        y, z = seat.vertices[:, 1:].T
        head = y[np.isclose(z, z.max())]
        assert head.max() - head.min() == pytest.approx(HEADREST_WIDTH_M)
        assert (head.min() + head.max()) / 2 == pytest.approx(center)
        shoulders = (y < head.min() - 1e-9) | (y > head.max() + 1e-9)
        assert z.max() - z[shoulders].max() == pytest.approx(layout.headrest_height)
        top = np.isclose(seat.triangles_center[:, 2], z.max())
        assert top.any() and np.allclose(seat.face_normals[top], [0, 0, 1])


def test_individual_headrest_widths_keep_the_seat_centers() -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/sedan.json")
    assert spec.interior is not None
    widths = (0.13, 0.16, 0.19, 0.21, 0.20)
    layout = replace(spec.interior, headrest_width=widths)
    varied = replace(spec, interior=layout)
    cabin = build_cabin(varied, seats=True)
    _check_mesh(cabin, varied)
    centers = (y for row in layout.seat_rows_y for y in row)
    for seat, center, width in zip(_seat_patches(cabin, layout), centers, widths, strict=True):
        y, z = seat.vertices[:, 1:].T
        top = y[np.isclose(z, z.max())]
        assert (top.min(), top.max()) == pytest.approx((center - width / 2, center + width / 2))


@pytest.mark.parametrize(("width", "target"), [(0.06, 1420), (0.253, 1420), (0.253, 1650)])
def test_headrest_top_and_backrest_ledges_must_resolve(width: float, target: int) -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/sedan.json")
    assert spec.interior is not None
    layout = replace(spec.interior, headrest_width=(0.18, width, 0.18, 0.18, 0.18))
    with pytest.raises(ValueError, match="seat 2 headrest_width.*altitude.*minimum feature size"):
        build_cabin(replace(spec, interior=layout, target_transition_hz=target), seats=True)


def test_occupant_panels_still_need_the_final_mesh_check() -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/sedan.json")
    assert spec.interior is not None
    narrow = replace(spec, interior=replace(spec.interior, headrest_width=0.10))
    _check_mesh(build_cabin(narrow, seats=True), narrow)
    with pytest.raises(ValueError, match="minimum feature size.*altitude.*occupant near"):
        build_cabin(narrow, occupants=True)


def test_seat_displacement_and_single_seat_rows() -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/hatchback.json")
    assert spec.interior is not None
    layout = replace(spec.interior, seats_per_row=(1, 1))
    spec = replace(spec, interior=layout, occupants=None)
    cabin = build_cabin(spec, seats=True)
    front, rear = _seat_patches(cabin, layout)
    assert front.bounds[:, 1].mean() < 0
    assert rear.bounds[:, 1].mean() == pytest.approx(0)

    # The mount area is quadratic in height. Integrate at bottom, middle and top.
    height = spec.envelope.cabin_height
    mount = (0.22 * height - 0.11) * (0.16 * 0.20 + 4 * 0.24 * 0.28 + 0.32 * 0.36) / 6
    cushion = 0.32 * 0.36 * 0.11
    back = 0.12 * 0.36 * 0.34 * height
    headrest = 0.12 * 0.18 * layout.headrest_height
    displaced = build_cabin(spec).report.volume_m3 - cabin.report.volume_m3
    assert displaced == pytest.approx(2 * (mount + cushion + back + headrest), abs=1e-9)


@pytest.mark.parametrize("index", [0, 1, 2, 3, 7])
def test_slide_moves_only_requested_seat(index: int) -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    layout = spec.interior
    assert layout is not None
    original = _seat_patches(build_cabin(spec, seats=True), layout)
    offsets = [0.0] * len(original)
    offsets[index] = 0.006
    moved = replace(layout, seat_fore_aft_offset=tuple(offsets))
    shifted = _seat_patches(build_cabin(replace(spec, interior=moved), seats=True), moved)
    for before, after, dx in zip(original, shifted, offsets, strict=True):
        # Compare the complete vertex sets without depending on tessellation order.
        expected = np.unique(np.round(before.vertices + [dx, 0, 0], 10), axis=0)
        actual = np.unique(np.round(after.vertices, 10), axis=0)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)


def test_pickup_seat_centers_move_only_transversely() -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/pickup.json")
    assert spec.interior is not None
    original = build_cabin(spec, seats=True)
    seats = _seat_patches(original, spec.interior)
    default = (-0.425, 0.425, -0.44, 0, 0.44)
    centers = (-0.455, 0.455, -0.455, 0, 0.455)
    layout = replace(spec.interior, seat_center_y=centers)
    moved = replace(spec, interior=layout)
    cabin = build_cabin(moved, seats=True)
    _check_mesh(cabin, moved)
    assert cabin.report.volume_m3 == pytest.approx(original.report.volume_m3, abs=1e-9)
    shifted = _seat_patches(cabin, layout)
    for before, after, y0, y1 in zip(seats, shifted, default, centers, strict=True):
        assert before.bounds[:, 1].mean() == pytest.approx(y0)
        np.testing.assert_allclose(
            after.bounds, before.bounds + [0, y1 - y0, 0], atol=1e-10, rtol=0
        )


def test_recline_and_headrest_height() -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/suv.json")
    layout = spec.interior
    assert layout is not None

    def tops(interior: InteriorSpec) -> np.ndarray:
        cabin = build_cabin(replace(spec, interior=interior), seats=True)
        points = []
        for seat in _seat_patches(cabin, interior):
            top = np.isclose(seat.vertices[:, 2], seat.bounds[1, 2])
            points.append(seat.vertices[top].mean(axis=0))
        return np.asarray(points)

    original = tops(layout)
    angles = layout.seatback_recline_deg
    assert isinstance(angles, tuple)
    reclined = tops(replace(layout, seatback_recline_deg=(angles[0] + 1, *angles[1:])))
    assert reclined[0, 0] > original[0, 0]
    np.testing.assert_allclose(reclined[1:], original[1:], atol=1e-10)
    taller = tops(replace(layout, headrest_height=layout.headrest_height + 0.004))
    np.testing.assert_allclose(taller[:, 2] - original[:, 2], 0.004, atol=1e-10)


def test_seat_tag_validation_and_repeatability() -> None:
    spec = load_cabin_spec(CONFIGS / "vehicles/hatchback.json")
    cabin = build_cabin(spec, seats=True, seed=42)
    repeated = build_cabin(spec, seats=True, seed=42)
    np.testing.assert_array_equal(cabin.mesh.vertices, repeated.mesh.vertices)
    np.testing.assert_array_equal(cabin.mesh.faces, repeated.mesh.faces)
    assert cabin.tags == repeated.tags
    verify_shell(cabin.mesh, cabin.tags, spec, seats=True)
    for replacement in ("seat_leather", "carpet"):
        tags = [replacement if tag == "seat_fabric" else tag for tag in cabin.tags]
        with pytest.raises(ValueError, match="tag"):
            verify_shell(cabin.mesh, tags, spec, seats=True)
    with pytest.raises(ValueError, match="tag"):
        verify_shell(cabin.mesh, cabin.tags[:-1], spec, seats=True)
    with pytest.raises(ValueError, match="tag"):
        verify_shell(cabin.mesh, cabin.tags, spec)
    with pytest.raises(ValueError, match="boolean"):
        build_cabin(spec, seats="false")
    with pytest.raises(ValueError, match="boolean"):
        verify_shell(cabin.mesh, cabin.tags, spec, seats=1)


@pytest.mark.parametrize(
    ("preset", "changes", "obstacle"),
    [
        # The 60.38 mm dashboard gap falls just below the unrounded 1420 Hz floor.
        ("pickup", {"seat_fore_aft_offset": -0.01962}, "dashboard_trim"),
        # The center seat is only 40 mm from its left neighbor.
        ("pickup", {"seat_center_y": (-0.455, 0.455, -0.4, 0, 0.455)}, "seat 3"),
        ("pickup", {"seat_center_y": (-0.38, 0.455, -0.455, 0, 0.455)}, "dashboard_trim"),
        ("hatchback", {"seats_per_row": (3, 3)}, "dashboard_trim"),
        ("hatchback", {"seat_fore_aft_offset": 0.08}, "carpet"),
        ("coupe", {"headrest_height": 0.28}, "glass_side_rear"),
        # An inward projection of 120 mm leaves only 52 mm to the first seat.
        ("coupe", {"b_pillar_depth": 0.12}, "door_panel"),
        # Slide the first seat 90 mm toward the pillar for actual contact.
        (
            "coupe",
            {"b_pillar_depth": 0.14, "seat_fore_aft_offset": (0.09, 0.02, 0, 0)},
            "door_panel",
        ),
        (
            "pickup",
            {
                "row1_x": 1.05,
                "row2_x": 1.60,
                "seat_fore_aft_offset": (0.12, 0.12, -0.12, -0.12, -0.12),
            },
            "seat 1",
        ),
    ],
)
def test_rejects_insufficient_gap(preset: str, changes: dict[str, object], obstacle: str) -> None:
    spec = load_cabin_spec(CONFIGS / f"vehicles/{preset}.json")
    assert spec.interior is not None
    spec = replace(spec, interior=replace(spec.interior, **changes), occupants=None)
    with pytest.raises(ValueError, match=f"clearance to {obstacle}"):
        build_cabin(spec, seats=True)


def test_seat_export(tmp_path: Path) -> None:
    obj = tmp_path / "pickup.obj"
    preset = CONFIGS / "vehicles/pickup.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cabinrir",
            "build-shell",
            str(preset),
            "--seats",
            "--output",
            str(obj),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "pickup with dashboard, console and seats" in result.stdout
    groups = {
        line[2:] for line in obj.read_text(encoding="utf-8").splitlines() if line.startswith("g ")
    }
    assert groups == SHELL_TAGS | {"seat_leather"}


@pytest.mark.parametrize("seed", range(100))
def test_seeded_seat_variations(seed: int) -> None:
    preset = PRESETS[seed % len(PRESETS)]
    spec = load_cabin_spec(CONFIGS / f"vehicles/{preset}.json")
    layout = spec.interior
    assert layout is not None
    rng = Random(seed)

    def vary(value: float | tuple[float, ...], delta: float) -> tuple[float, ...]:
        values = value if isinstance(value, tuple) else (value,) * sum(layout.row_sizes)
        return tuple(v + rng.uniform(-delta, delta) for v in values)

    varied = replace(
        layout,
        seat_trim_type=rng.choice(("fabric", "leather")),
        seat_fore_aft_offset=vary(layout.seat_fore_aft_offset, 0.015),
        seatback_recline_deg=vary(layout.seatback_recline_deg, 2),
        headrest_height=layout.headrest_height + rng.uniform(-0.008, 0.008),
    )
    spec = replace(spec, interior=varied)
    cabin = build_cabin(spec, seats=True, seed=seed)
    _check_mesh(cabin, spec)
    _seat_patches(cabin, varied)
