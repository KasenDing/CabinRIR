"""Checks for the dashboard, center console and optional pillar trim."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from cabinrir.geometry import load_cabin_spec

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
import cadquery as cq
import numpy as np

from cabinrir.geometry.clearance import OverheadGap, PointGap, inspect_overhead, inspect_points
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import _panels, build_shell
from cabinrir.geometry.verify import SHELL_TAGS, verify_shell
from cabinrir.materials import load_material_profile

pytestmark = pytest.mark.geometry

VEHICLES = Path(__file__).resolve().parents[1] / "configs/vehicles"
MINIMAL = VEHICLES.parent / "examples/sedan_envelope.json"
PRESETS = ("coupe", "hatchback", "mpv_3row", "pickup", "sedan", "suv")


def test_inspect_points_in_occupied_air_and_solids() -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    shell = build_cabin(spec, occupants=True, c0=343.2)
    above = [0.85, 0, 0.31]
    points = [above, [0.85, 0, 0.1], [0.785, -0.355, 0.9], [1.4, 0.735, 0.42], above]
    gaps = inspect_points(shell, spec=spec, positions=points, c0=343.2)
    assert isinstance(gaps, tuple) and isinstance(gaps[0], PointGap)
    assert gaps[0] == gaps[-1]
    assert [g.tag for g in gaps] == [
        "dashboard_trim",
        "dashboard_trim",
        "occupant",
        "door_panel",
        "dashboard_trim",
    ]
    assert [g.gap_m for g in gaps] == pytest.approx([0.02, -0.095, -0.07, -0.025, 0.02])
    assert gaps[0].closest_m == pytest.approx((0.85, 0, 0.29))
    assert gaps[3].closest_m == pytest.approx((1.4, 0.71, 0.42))


def test_inspect_points_surface_tolerance() -> None:
    spec = load_cabin_spec(MINIMAL)
    shell = build_shell(spec)
    points = [[1, 0, z] for z in (-2e-9, -1e-9, 0, 1e-9, 2e-9)]
    gaps = inspect_points(shell, spec=spec, positions=[*points, shell.mesh.vertices[0]])
    assert [g.gap_m for g in gaps] == pytest.approx([-2e-9, 0, 0, 0, 2e-9, 0], abs=1e-14)
    for g in gaps[:-1]:
        assert g.tag == "carpet"
        assert g.closest_m == pytest.approx((1, 0, 0))


def test_overhead_glass_seam_and_roof() -> None:
    spec = load_cabin_spec(MINIMAL)
    shell = build_shell(spec)
    env = spec.envelope
    eave = env.cabin_height - env.roof_arch_height
    rise = eave - env.sill_height
    front = rise / np.tan(np.deg2rad(env.windshield_rake_deg))
    rear = env.cabin_length - rise / np.tan(np.deg2rad(env.rear_glass_rake_deg))
    z = 0.5
    points = [[x, 0, z] for x in (front / 2, front, (front + rear) / 2, front / 2)]
    hits = inspect_overhead(shell, spec=spec, positions=points + [[1, 0, h] for h in (-1, 0, 1e-9)])
    glass, seam, roof, repeat = hits[:4]
    assert isinstance(glass, OverheadGap) and glass == repeat
    assert glass.tags == ("glass_windshield",)
    assert glass.gap_m == pytest.approx(env.sill_height + rise / 2 - z)
    assert glass.gap_m > inspect_points(shell, spec=spec, positions=points[:1])[0].gap_m
    assert seam is not None and seam.tags == ("glass_windshield", "headliner")
    assert seam.gap_m == pytest.approx(eave - z)
    assert roof is not None and roof.tags == ("headliner",)
    assert roof.gap_m == pytest.approx(env.cabin_height - z)
    assert hits[4:] == (None, None, None)


def test_overhead_stops_at_the_first_seat_surface() -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    shell = build_cabin(spec, seats=True, c0=343.2)
    points = [[0.64, -0.365, z] for z in (0.02, 0.21, 0.4)]
    under, inside, above = inspect_overhead(shell, spec=spec, positions=points, c0=343.2)
    # 20 mm behind the cushion front, the 80 mm taper meets the ray at 3/4 height.
    assert under is not None and under.tags == ("seat_fabric",)
    assert under.gap_m == pytest.approx(0.75 * (0.22 * spec.envelope.cabin_height - 0.11) - 0.02)
    assert inside is None
    assert above is not None and above.tags == ("glass_windshield",)


@pytest.mark.parametrize("inspect", [inspect_points, inspect_overhead])
def test_inspect_points_rechecks_coordinates_and_shell(inspect) -> None:
    spec = load_cabin_spec(MINIMAL)
    shell = build_shell(spec)
    valid = [[1, 0, 0.5]]
    for points in (
        [],
        [1, 0, 1],
        [[0, 0]],
        [[1, True, 1]],
        [[1, 1j, 0]],
        [[1, 0, np.nan]],
        [[1, np.inf, 0]],
        np.ma.array(valid, mask=True),
    ):
        with pytest.raises(ValueError):
            inspect(shell, spec=spec, positions=points)
    with pytest.raises(ValueError):
        inspect(shell, spec=spec, positions=valid, c0=0)
    with pytest.raises(ValueError, match="tag"):
        inspect(replace(shell, tags=shell.tags[:-1]), spec=spec, positions=valid)
    shell.mesh.apply_translation([0, 0, 0.1])
    report = verify_shell(shell.mesh, shell.tags, spec)
    with pytest.raises(ValueError, match="bounds"):
        inspect(replace(shell, report=report), spec=spec, positions=valid)


@pytest.mark.parametrize("preset", PRESETS)
def test_displaced_air_and_tags(preset: str) -> None:
    spec = load_cabin_spec(VEHICLES / f"{preset}.json")
    env, layout = spec.envelope, spec.interior
    assert layout is not None
    empty = build_shell(spec)
    cabin = build_cabin(spec)
    mesh, report = cabin.mesh, cabin.report
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.body_count == 1 and mesh.euler_number == 2
    assert 1.5 <= report.volume_m3 <= 7.0
    assert report.volume_m3 == pytest.approx(-mesh.volume)
    assert len(cabin.tags) == len(mesh.faces) and set(cabin.tags) == SHELL_TAGS
    profile = load_material_profile(VEHICLES.parent / "materials/illustrative_cabin.json")
    assert all(tag in profile.surfaces for tag in cabin.tags)
    assert min(report.minimum_edge_m, report.minimum_altitude_m) >= spec.minimum_feature_size_m()

    width, sill = env.cabin_width_shoulder, 0.55 * env.cabin_height
    depth = layout.dash_depth
    end = (layout.row1_x + layout.row2_x) / 2
    length = end - depth
    w, h = layout.console_width, layout.console_height
    expected = depth * width * sill + length * w * h
    assert empty.report.volume_m3 - report.volume_m3 == pytest.approx(expected, abs=1e-10)
    areas = report.area_by_tag_m2
    original = empty.report.area_by_tag_m2
    assert areas["carpet"] == pytest.approx(original["carpet"] - depth * width - length * w)
    assert areas["door_panel"] == pytest.approx(original["door_panel"] - 2 * depth * sill)
    for tag in ("glass_windshield", "glass_side_rear", "headliner"):
        assert areas[tag] == pytest.approx(original[tag])

    # The contact patch on the dashboard and the console end have equal area.
    assert areas["dashboard_trim"] == pytest.approx(width * (sill + depth) + length * (w + 2 * h))
    trim = np.array(cabin.tags) == "dashboard_trim"
    x, y, z = mesh.triangles_center[trim].T
    normals = mesh.face_normals[trim]
    for axis, value, direction in (
        (x, depth, [1, 0, 0]),
        (x, end, [1, 0, 0]),
        (z, sill, [0, 0, 1]),
        (z, h, [0, 0, 1]),
        (y, -w / 2, [0, -1, 0]),
        (y, w / 2, [0, 1, 0]),
    ):
        on_plane = np.isclose(axis, value)
        assert on_plane.any() and np.allclose(normals[on_plane], direction)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("with_b", [False, True])
@pytest.mark.parametrize("field", ["a_pillar_depth", "rear_pillar_depth"])
def test_glass_corner_trim(preset: str, with_b: bool, field: str) -> None:
    spec = load_cabin_spec(VEHICLES / f"{preset}.json")
    env, layout = spec.envelope, spec.interior
    assert layout is not None
    rear = field == "rear_pillar_depth"
    if with_b:
        layout = replace(layout, b_pillar_depth=0.09)
        if rear:
            layout = replace(layout, a_pillar_depth=0.09)
    occupied = with_b and preset == "coupe"
    original = build_cabin(replace(spec, interior=layout), occupants=occupied, c0=343.2).report
    width, depth = layout.pillar_width, 0.10 if with_b and not rear else 0.09
    trimmed = replace(spec, interior=replace(layout, **{field: depth}))
    cabin = build_cabin(trimmed, occupants=occupied, c0=343.2)
    mesh, report = cabin.mesh, cabin.report
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume < 0
    floor = spec.minimum_feature_size_m(c0=343.2)
    assert min(report.minimum_edge_m, report.minimum_altitude_m) >= floor

    # Each cut removes a tetrahedron with a right triangle at sill height.
    rise = env.cabin_height - env.sill_height - env.roof_arch_height
    rake = env.rear_glass_rake_deg if rear else env.windshield_rake_deg
    run = rise / np.tan(np.radians(rake))
    taper = (env.cabin_width_shoulder - env.cabin_width_roof) / 2
    inset = taper * rise / (env.cabin_height - env.sill_height)
    displaced = width * depth * rise / 3
    assert original.volume_m3 - report.volume_m3 == pytest.approx(displaced, abs=1e-9)
    expected = original.area_by_tag_m2.copy()
    if rear:
        x, _, z = mesh.triangles_center.T
        caps = (np.array(cabin.tags) == "door_panel") & np.isclose(z, env.sill_height)
        caps &= x > env.cabin_length - width
        np.testing.assert_allclose(mesh.face_normals[caps], [[0, 0, -1]] * 2, atol=1e-9)
        np.testing.assert_allclose(mesh.area_faces[caps], width * depth / 2)
        expected["door_panel"] += width * depth
        expected["glass_side_rear"] -= depth * np.hypot(run, rise)
    else:
        expected["dashboard_trim"] -= width * depth
        expected["glass_windshield"] -= depth * np.hypot(run, rise)
    expected["glass_side_rear"] -= width * np.hypot(inset, rise)
    expected["door_panel"] += np.linalg.norm(
        np.cross([width, depth, 0], [run, depth - inset, rise])
    )
    assert report.area_by_tag_m2 == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "field, depth",
    [("a_pillar_depth", 0.06), ("a_pillar_depth", 0.67), ("rear_pillar_depth", 0.67)],
)
def test_rejects_short_cut_or_narrow_glass(field: str, depth: float) -> None:
    spec = load_cabin_spec(VEHICLES / "coupe.json")
    assert spec.interior is not None
    layout = replace(spec.interior, **{field: depth})
    with pytest.raises(ValueError, match="(A-pillar|rear glass).*minimum feature size"):
        build_cabin(replace(spec, interior=layout), c0=343.2)


@pytest.mark.parametrize("preset, occupied", [(p, True) for p in PRESETS] + [("coupe", False)])
def test_b_pillar_trim(preset: str, occupied: bool) -> None:
    spec = load_cabin_spec(VEHICLES / f"{preset}.json")
    env, layout = spec.envelope, spec.interior
    assert layout is not None
    c0, depth = 343.2, 0.09
    original = build_cabin(spec, c0=c0, occupants=occupied).report
    trimmed = replace(spec, interior=replace(layout, b_pillar_depth=depth))
    cabin = build_cabin(trimmed, c0=c0, occupants=occupied)
    mesh, report = cabin.mesh, cabin.report
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.body_count == 1 and mesh.euler_number == 2 and mesh.volume < 0
    floor = spec.minimum_feature_size_m(c0=c0)
    assert min(report.minimum_edge_m, report.minimum_altitude_m) >= floor

    # Only the inward faces of the two posts have a Y normal above the sill.
    sill = env.sill_height
    _, yc, zc = mesh.triangles_center.T
    ny = mesh.face_normals[:, 1]
    inner = (np.array(cabin.tags) == "door_panel") & (zc > sill + 1e-9) & ~np.isclose(ny, 0)
    assert np.all(yc[inner] * ny[inner] < 0)
    left, right = inner & (yc < 0), inner & (yc > 0)
    reflected = mesh.triangles[left].reshape(-1, 3) * [1, -1, 1]
    points = np.unique(mesh.triangles[right].reshape(-1, 3), axis=0)
    assert points.shape == (4, 3)
    np.testing.assert_allclose(np.unique(reflected, axis=0), points, atol=1e-9)
    x, y, z = points.T
    taper = (env.cabin_width_shoulder - env.cabin_width_roof) / (env.cabin_height - sill)
    np.testing.assert_allclose(y, (env.cabin_width_shoulder - taper * (z - sill)) / 2 - depth)
    bottom = np.isclose(z, sill)
    center = (layout.row1_x + layout.row2_x) / 2
    np.testing.assert_allclose(x[bottom], center + np.array([-0.5, 0.5]) * layout.pillar_width)

    # Recover the actual roof attachment instead of repeating the chord selection.
    # The lateral extrusion sweeps the XZ projection, not the sloping glass area.
    projected = mesh.area_faces[right] @ -ny[right]
    assert projected > 0
    assert original.volume_m3 - report.volume_m3 == pytest.approx(2 * depth * projected, abs=1e-9)
    xz = points[:, [0, 2]]  # np.unique sorted the vertices by X
    top = xz[~bottom]
    returns = np.linalg.norm(top - xz[bottom], axis=1).sum() + layout.pillar_width
    glass = 2 * mesh.area_faces[right].sum()
    expected = original.area_by_tag_m2.copy()
    expected["glass_side_rear"] -= glass
    expected["headliner"] -= 2 * depth * np.linalg.norm(top[1] - top[0])
    expected["door_panel"] += glass + 2 * depth * returns
    assert report.area_by_tag_m2 == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("field", ["b_pillar_depth", "rear_pillar_depth"])
def test_pillar_trim_rejects_thin_sill_cap(field: str) -> None:
    spec = load_cabin_spec(VEHICLES / "coupe.json")
    assert spec.interior is not None
    layout = replace(spec.interior, **{field: 0.08})
    # Both edges pass the feature floor, but the altitude to the diagonal fails.
    floor = spec.minimum_feature_size_m(c0=343.2)
    width = layout.pillar_width
    assert width * 0.08 / np.hypot(width, 0.08) < floor < min(width, 0.08)
    with pytest.raises(ValueError, match="sill cap"):
        build_cabin(replace(spec, interior=layout), c0=343.2)


@pytest.mark.parametrize("dimension", ["dash_depth", "console_width", "console_height"])
def test_larger_trim_reduces_air_volume(dimension: str) -> None:
    spec = load_cabin_spec(VEHICLES / "suv.json")
    layout = spec.interior
    assert layout is not None
    larger = replace(layout, **{dimension: getattr(layout, dimension) + 0.01})
    assert (
        build_cabin(replace(spec, interior=larger)).report.volume_m3
        < build_cabin(spec).report.volume_m3
    )


def test_matches_independent_boolean_cut() -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    env, layout = spec.envelope, spec.interior
    assert layout is not None
    faces = [
        cq.Face.makeFromWires(cq.Wire.makePolygon(pts, close=True))
        for _, pts in _panels(env, spec.minimum_feature_size_m())
    ]
    solid = cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    width = env.cabin_width_shoulder
    dash = cq.Solid.makeBox(layout.dash_depth, width, 0.55 * env.cabin_height, (0, -width / 2, 0))
    console = cq.Solid.makeBox(
        (layout.row1_x + layout.row2_x) / 2 - layout.dash_depth,
        layout.console_width,
        layout.console_height,
        (layout.dash_depth, -layout.console_width / 2, 0),
    )
    cut = solid.cut(dash, console)
    cabin = build_cabin(spec)
    assert cut.isValid() and len(cut.Solids()) == 1
    assert cabin.report.volume_m3 == pytest.approx(cut.Volume(), abs=1e-10)
    assert cabin.mesh.area == pytest.approx(cut.Area(), abs=1e-10)


@pytest.mark.parametrize("seed", range(100))
def test_trim_dimensions(seed: int) -> None:
    spec = load_cabin_spec(VEHICLES / f"{PRESETS[seed % len(PRESETS)]}.json")
    assert spec.interior is not None
    rng = Random(seed)
    layout = replace(
        spec.interior,
        dash_depth=rng.uniform(0.45, 0.70),
        console_width=rng.uniform(0.18, 0.32),
        console_height=rng.uniform(0.25, 0.45),
    )
    cabin = build_cabin(replace(spec, interior=layout), seed=seed)
    assert cabin.mesh.is_watertight and set(cabin.tags) == SHELL_TAGS
    assert cabin.report.minimum_altitude_m >= spec.minimum_feature_size_m()


def test_narrow_tall_console_and_repeatability() -> None:
    spec = load_cabin_spec(VEHICLES / "coupe.json")
    assert spec.interior is not None
    layout = replace(spec.interior, console_width=0.18, console_height=0.45)
    spec = replace(spec, interior=layout)
    cabin = build_cabin(spec, seed=7)
    repeated = build_cabin(spec, seed=7)
    assert np.array_equal(cabin.mesh.vertices, repeated.mesh.vertices)
    assert np.array_equal(cabin.mesh.faces, repeated.mesh.faces)
    assert cabin.tags == repeated.tags
    assert cabin.report.minimum_altitude_m >= spec.minimum_feature_size_m()


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="interior"):
        build_cabin(load_cabin_spec(MINIMAL))
    spec = load_cabin_spec(VEHICLES / "coupe.json")
    with pytest.raises(ValueError, match="seed"):
        build_cabin(spec, seed=True)
    with pytest.raises(ValueError, match="roof_arch_height"):
        build_cabin(spec, c0=360.0)


@pytest.mark.parametrize("pillar", ["A", "B", "rear"])
def test_pillar_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], pillar: str
) -> None:
    from cabinrir.__main__ import main

    data = load_cabin_spec(VEHICLES / "hatchback.json").to_dict()
    data["interior"][f"{pillar.lower()}_pillar_depth"] = 0.09
    path = tmp_path / "trim.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["cabinrir", "build-shell", str(path), "--interior"])
    main()
    label = "rear pillar" if pillar == "rear" else f"{pillar}-pillar"
    assert f"hatchback with dashboard, console and {label} trim" in capsys.readouterr().out


def test_interior_cli(tmp_path: Path) -> None:
    preset = VEHICLES / "hatchback.json"
    obj = tmp_path / "cabin.obj"
    command = [sys.executable, "-m", "cabinrir", "build-shell", "--interior"]
    result = subprocess.run(
        [*command, str(preset), "--output", str(obj)], text=True, capture_output=True, check=True
    )
    cabin = build_cabin(load_cabin_spec(preset))
    assert "hatchback with dashboard and console" in result.stdout
    assert f"{cabin.report.volume_m3:.6f} m³" in result.stdout
    assert "g dashboard_trim" in obj.read_text(encoding="utf-8").splitlines()
    missing = subprocess.run([*command, str(MINIMAL)], text=True, capture_output=True, check=False)
    assert missing.returncode != 0
    assert "requires an interior" in missing.stderr
    assert "Traceback" not in missing.stderr
