"""Tests for the optional CPU geometry extra."""

import subprocess
import sys
from dataclasses import replace
from itertools import cycle, islice
from pathlib import Path
from random import Random

import pytest

from cabinrir.geometry import CabinSpec, load_cabin_spec

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
import numpy as np
from mesh_fixture import touching_cavities

from cabinrir.geometry.shell import CabinShell, build_shell
from cabinrir.geometry.verify import SHELL_TAGS, verify_shell
from cabinrir.materials import load_material_profile

pytestmark = pytest.mark.geometry

VEHICLES = Path(__file__).resolve().parents[1] / "configs/vehicles"
SEDAN = VEHICLES / "sedan.json"
PRESETS = ("coupe", "hatchback", "mpv_3row", "pickup", "sedan", "suv")


@pytest.fixture(scope="module")
def spec() -> CabinSpec:
    return load_cabin_spec(SEDAN)


@pytest.fixture(scope="module")
def shell(spec: CabinSpec) -> CabinShell:
    return build_shell(spec, seed=42)


@pytest.mark.parametrize("preset", PRESETS)
def test_verified_cavity(preset: str) -> None:
    spec = load_cabin_spec(VEHICLES / f"{preset}.json")
    shell = build_shell(spec)
    env = spec.envelope
    mesh, report = shell.mesh, shell.report
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert np.allclose(mesh.extents, [env.cabin_length, env.cabin_width_shoulder, env.cabin_height])
    # Each normal should point towards a point inside this empty cabin.
    interior = [env.cabin_length / 2, 0, env.cabin_height / 3]
    assert np.all(((interior - mesh.triangles_center) * mesh.face_normals).sum(axis=1) > 0)
    assert 1.5 <= report.volume_m3 <= 7.0
    assert report.volume_m3 == pytest.approx(-mesh.volume)
    assert len(shell.tags) == report.triangle_count == len(mesh.faces)
    assert set(report.area_by_tag_m2) == SHELL_TAGS
    profile = load_material_profile(VEHICLES.parent / "materials/illustrative_cabin.json")
    assert all(tag in profile.surfaces for tag in shell.tags)
    assert sum(report.area_by_tag_m2.values()) == pytest.approx(mesh.area)
    deck = 0.2 * env.cabin_height if env.cargo_coupled else 0.0
    assert report.area_by_tag_m2["carpet"] == pytest.approx(
        (env.cabin_length + deck) * env.cabin_width_shoulder
    )
    assert report.minimum_edge_m >= spec.minimum_feature_size_m()
    assert report.minimum_altitude_m >= spec.minimum_feature_size_m()
    _check_semantics_and_rake(spec, shell)


def _check_semantics_and_rake(spec: CabinSpec, shell: CabinShell) -> None:
    mesh = shell.mesh
    tags = np.array(shell.tags)
    env = spec.envelope
    carpet = mesh.triangles[tags == "carpet"]
    if env.cargo_coupled:
        deck = 0.2 * env.cabin_height
        start = env.cabin_length - env.cargo_length
        # The vertical riser ends at the deck. No wall separates the air above it.
        riser = mesh.triangles[np.all(np.isclose(mesh.triangles[:, :, 0], start), axis=1)]
        assert len(riser) and riser[:, :, 2].max() == pytest.approx(deck)
        load_floor = carpet[np.all(np.isclose(carpet[:, :, 2], deck), axis=1)]
        assert np.ptp(load_floor[:, :, 0]) == pytest.approx(env.cargo_length)
    else:
        assert np.allclose(carpet[:, :, 2], 0)
    assert np.allclose(mesh.triangles[tags == "dashboard_trim", :, 0], 0)
    front = mesh.face_normals[tags == "glass_windshield"]
    rear = mesh.face_normals[(tags == "glass_side_rear") & (mesh.face_normals[:, 0] < -0.1)]
    assert len(front) and len(rear)
    assert np.all(front[:, 0] > 0)
    for normals, angle in [
        (front, spec.envelope.windshield_rake_deg),
        (rear, spec.envelope.rear_glass_rake_deg),
    ]:
        assert np.allclose(np.degrees(np.arccos(-normals[:, 2])), angle)
    roof = mesh.triangles[tags == "headliner", :, 2]
    assert roof.max() == pytest.approx(spec.envelope.cabin_height)
    assert np.ptp(roof) == pytest.approx(spec.envelope.roof_arch_height)


def test_short_coupe_roof() -> None:
    # Even with a sill vertex under the crown, a single unbroken pane
    # produced a 17 mm high triangle across the top of this side window.
    spec = load_cabin_spec(VEHICLES / "coupe.json")
    short = replace(spec.envelope, cabin_length=2.10, rear_glass_rake_deg=23.8)
    shell = build_shell(replace(spec, envelope=short))
    assert shell.report.minimum_altitude_m >= spec.minimum_feature_size_m()


@pytest.mark.parametrize("seed", range(100))
def test_nearby_envelopes(seed: int) -> None:
    # Exercise meshing around the six presets. Seeds 18 and 66 used to
    # produce a sliver at the coupe crown with a uniformly spaced sill.
    spec = load_cabin_spec(VEHICLES / f"{PRESETS[seed % len(PRESETS)]}.json")
    env = spec.envelope
    rng = Random(seed)
    nearby = replace(
        env,
        cabin_length=env.cabin_length + rng.uniform(-0.020, 0.020),
        cabin_height=env.cabin_height + rng.uniform(-0.004, 0.004),
        windshield_rake_deg=env.windshield_rake_deg + rng.uniform(-0.2, 0.2),
        rear_glass_rake_deg=env.rear_glass_rake_deg + rng.uniform(-0.2, 0.2),
        cargo_length=env.cargo_length + rng.uniform(-0.020, 0.020) if env.cargo_coupled else 0,
    )
    shell = build_shell(replace(spec, envelope=nearby), seed=seed)
    assert shell.mesh.is_watertight and set(shell.tags) == SHELL_TAGS
    assert shell.report.minimum_altitude_m >= spec.minimum_feature_size_m()


@pytest.mark.parametrize("preset", ["hatchback", "suv", "mpv_3row"])
def test_cargo_depth_and_volume(preset: str) -> None:
    spec = load_cabin_spec(VEHICLES / f"{preset}.json")
    env = spec.envelope
    passenger_length = env.cabin_length - env.cargo_length
    sealed = replace(env, cabin_length=passenger_length, cargo_coupled=False, cargo_length=0)
    passenger = build_shell(replace(spec, envelope=sealed))
    coupled = build_shell(spec)
    assert coupled.mesh.extents[0] - passenger.mesh.extents[0] == pytest.approx(env.cargo_length)
    assert coupled.report.volume_m3 > passenger.report.volume_m3

    # At fixed overall length the raised load floor displaces a rectangular
    # block of air. A longer bay moves the step forward by the same distance.
    shorter = replace(env, cargo_length=env.cargo_length - 0.1)
    changed = build_shell(replace(spec, envelope=shorter))
    assert changed.mesh.extents[0] == pytest.approx(env.cabin_length)
    floor = changed.mesh.vertices[np.isclose(changed.mesh.vertices[:, 2], 0)]
    assert floor[:, 0].max() == pytest.approx(passenger_length + 0.1)
    displaced = 0.1 * env.cabin_width_shoulder * 0.2 * env.cabin_height
    assert changed.report.volume_m3 - coupled.report.volume_m3 == pytest.approx(displaced)


def test_minimal_sedan_has_identical_empty_cavity(shell: CabinShell) -> None:
    minimal = build_shell(load_cabin_spec(VEHICLES.parent / "examples/sedan_envelope.json"))
    np.testing.assert_array_equal(minimal.mesh.vertices, shell.mesh.vertices)
    np.testing.assert_array_equal(minimal.mesh.faces, shell.mesh.faces)
    assert minimal.tags == shell.tags and minimal.report == shell.report


def test_reproducible_and_parametric(spec: CabinSpec, shell: CabinShell) -> None:
    again = build_shell(spec, seed=42)
    assert np.array_equal(again.mesh.vertices, shell.mesh.vertices)
    assert np.array_equal(again.mesh.faces, shell.mesh.faces)
    assert again.tags == shell.tags
    longer = replace(spec.envelope, cabin_length=spec.envelope.cabin_length + 0.1)
    changed = build_shell(replace(spec, envelope=longer), seed=42)
    assert changed.report.volume_m3 > shell.report.volume_m3
    assert changed.mesh.extents[0] == pytest.approx(longer.cabin_length)


def test_reject_vertex_only_contact(spec: CabinSpec) -> None:
    mesh = touching_cavities()
    # Identifying two pairs of tips reduces the combined Euler characteristic from 4 to 2.
    assert mesh.is_watertight and mesh.body_count == 1 and mesh.euler_number == 2
    assert mesh.is_winding_consistent and mesh.volume == pytest.approx(-1.8)
    tags = list(islice(cycle(sorted(SHELL_TAGS)), len(mesh.faces)))
    with pytest.raises(ValueError, match="shared edges"):
        verify_shell(mesh, tags, spec)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("hole", "watertight"),
        ("nonmanifold", "watertight"),
        ("unused_vertex", "unused vertices"),
        ("reversed", "inward"),
        ("mixed", "inward"),
        ("oversize", "volume"),
        ("undersize", "volume"),
        ("missing_tag", "tag"),
        ("unknown_tag", "tag"),
        ("short_edge", "minimum feature"),
    ],
)
def test_reject_damaged_mesh(spec: CabinSpec, shell: CabinShell, defect: str, message: str) -> None:
    mesh, tags = shell.mesh.copy(), list(shell.tags)
    if defect == "hole":
        mesh.faces = mesh.faces[1:]
        tags.pop(0)
    elif defect == "nonmanifold":
        mesh.faces = np.vstack([mesh.faces, mesh.faces[0]])
        tags.append(tags[0])
    elif defect == "unused_vertex":
        mesh.vertices = np.vstack([mesh.vertices, [0, 0, 0.5]])
    elif defect == "reversed":
        mesh.invert()
    elif defect == "mixed":
        mesh.faces[0] = mesh.faces[0, ::-1]
    elif defect in ("oversize", "undersize"):
        mesh.apply_scale(2 if defect == "oversize" else 0.5)
    elif defect == "missing_tag":
        tags.pop()
    elif defect == "unknown_tag":
        tags[0] = "unknown"
    elif defect == "short_edge":
        a, b = mesh.edges_unique[0]
        mesh.vertices[a] += 0.99 * (mesh.vertices[b] - mesh.vertices[a])
    with pytest.raises(ValueError, match=message):
        verify_shell(mesh, tags, spec)


def test_unrounded_feature_floor(spec: CabinSpec, shell: CabinShell) -> None:
    # This value rounds to the same five decimal places as the actual floor.
    floor = spec.minimum_feature_size_m()
    assert round(floor, 5) == round(floor - 1e-9, 5)
    low = replace(spec.envelope, roof_arch_height=floor - 1e-9)
    with pytest.raises(ValueError, match="roof_arch_height"):
        build_shell(replace(spec, envelope=low))
    verify_shell(shell.mesh, shell.tags, spec, c0=340)


def test_unsupported_inputs(spec: CabinSpec) -> None:
    shallow = replace(spec.envelope, cargo_coupled=True, cargo_length=0.01)
    with pytest.raises(ValueError, match="cargo_length"):
        build_shell(replace(spec, envelope=shallow))
    with pytest.raises(ValueError, match="roof arc"):
        build_shell(replace(spec, envelope=replace(spec.envelope, cabin_length=1.7)))
    with pytest.raises(ValueError, match="seed"):
        build_shell(spec, seed=True)


def test_cli_and_obj(tmp_path: Path, shell: CabinShell) -> None:
    path = tmp_path / "sedan.obj"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cabinrir",
            "build-shell",
            str(SEDAN),
            "--seed",
            "42",
            "--output",
            str(path),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert f"{shell.report.triangle_count} triangles" in result.stdout
    assert f"{shell.report.volume_m3:.6f} m³" in result.stdout
    assert all(tag in result.stdout for tag in SHELL_TAGS)
    lines = path.read_text(encoding="utf-8").splitlines()
    faces = []
    tags = []
    group = None
    for line in lines:
        kind, *values = line.split()
        if kind == "g":
            group = values[0]
        elif kind == "f":
            faces.append([int(v) - 1 for v in values])
            tags.append(group)
    assert tuple(tags) == shell.tags
    assert np.array_equal(faces, shell.mesh.faces)
    with pytest.raises(FileExistsError):
        shell.export_obj(path)
