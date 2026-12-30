"""Checks for the dashboard and center console in the optional geometry extra."""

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

from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import _panels, build_shell
from cabinrir.geometry.verify import SHELL_TAGS
from cabinrir.materials import load_material_profile

VEHICLES = Path(__file__).resolve().parents[1] / "configs/vehicles"
MINIMAL = VEHICLES.parent / "examples/sedan_envelope.json"
PRESETS = ("coupe", "hatchback", "mpv_3row", "pickup", "sedan", "suv")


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
