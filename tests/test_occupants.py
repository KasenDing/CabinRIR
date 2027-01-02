"""Geometry checks for seated occupants, using the public builder and exported mesh."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from cabinrir.geometry import (
    CabinSpec,
    front_phone_pose,
    headrest_speakers,
    load_cabin_spec,
    pillar_microphones,
    resolve_transducers,
)

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import CabinShell
from cabinrir.geometry.verify import verify_shell
from cabinrir.solvers._cavity import _inside
from cabinrir.surfaces import SHELL_TAGS

pytestmark = pytest.mark.geometry

VEHICLES = Path(__file__).resolve().parents[1] / "configs/vehicles"
PRESETS = ("coupe", "hatchback", "mpv_3row", "pickup", "sedan", "suv")


def _people(cabin: CabinShell, spec: CabinSpec) -> list[trimesh.Trimesh]:
    assert spec.occupants and spec.interior
    mesh, report = cabin.mesh, cabin.report
    assert mesh.body_count == 1 and mesh.is_watertight and mesh.euler_number == 2
    assert mesh.is_winding_consistent and report.volume_m3 == pytest.approx(-mesh.volume)
    assert 1.5 <= report.volume_m3 <= 7.0
    assert min(report.minimum_altitude_m, report.minimum_edge_m) >= spec.minimum_feature_size_m()
    assert set(cabin.tags) == SHELL_TAGS | {f"seat_{spec.interior.seat_trim_type}", "occupant"}
    people = mesh.submesh([np.array(cabin.tags) == "occupant"], append=True, repair=False)
    patches = people.split(only_watertight=False, repair=False)
    assert len(patches) == sum(spec.occupants.occupant_mask)
    assert all(p.euler_number == 1 for p in patches)
    return list(patches)


@pytest.mark.parametrize("seed", range(100))
def test_occupied_variations(seed: int) -> None:
    preset = PRESETS[seed % len(PRESETS)]
    spec = load_cabin_spec(VEHICLES / f"{preset}.json")
    assert spec.occupants
    rng = Random(seed)
    count = len(spec.occupants.occupant_mask)
    # In the coupe only front occupants have headroom beneath the rear window.
    available = 2 if preset == "coupe" else count
    chosen = rng.sample(range(available), rng.randint(1, available))

    def vary(lo: float, hi: float) -> tuple[float, ...]:
        return tuple(rng.uniform(lo, hi) for _ in range(count))

    people = replace(
        spec.occupants,
        occupant_mask=tuple(i in chosen for i in range(count)),
        occupant_stature=vary(1.58, 1.62) if preset == "coupe" else vary(1.62, 1.78),
        head_yaw_deg=vary(-3, 3) if preset == "coupe" else vary(-20, 20),
        head_pitch_deg=vary(-2, 2) if preset == "coupe" else vary(-7, 7),
    )
    varied = replace(spec, occupants=people)
    _people(build_cabin(varied, occupants=True, seed=seed), varied)


@pytest.mark.parametrize("preset", PRESETS)
def test_occupied_presets(preset: str) -> None:
    spec = load_cabin_spec(VEHICLES / f"{preset}.json")
    assert spec.occupants and spec.interior
    seats = build_cabin(spec, seats=True)
    cabin = build_cabin(spec, occupants=True)
    _people(cabin, spec)
    # The schema checks the envelope only. Explicit devices must also clear the solids.
    devices = resolve_transducers(spec)
    # The longest count presets include every shorter layout as a prefix.
    counts = replace(devices, speaker_layout="12ch", mic_array_layout="8ch")
    full = resolve_transducers(replace(spec, transducers=counts))
    for group in (
        devices.speaker_layout,
        devices.mic_array_layout,
        devices.arbitrary_devices,
        full.speaker_layout,
        full.mic_array_layout,
    ):
        assert isinstance(group, tuple)
        for pose in group:
            for shell in (seats, cabin):
                assert _inside(shell.mesh, np.asarray(pose.position_m)), (preset, pose)
    speakers = [
        p
        for i in range(sum(spec.interior.row_sizes))
        for p in headrest_speakers(spec, seat_index=i)
    ]
    for shell in (seats, cabin):
        points = np.array([p.position_m for p in (*speakers, *pillar_microphones(spec))])
        assert all(_inside(shell.mesh, p) for p in points)
        _, gaps, _ = trimesh.proximity.closest_point_naive(shell.mesh, points)
        # Check every speaker against the actual headrest on the vacant seat mesh.
        if shell is seats:
            np.testing.assert_allclose(gaps[:-2], 0.05, atol=1e-8)
        assert gaps.min() > 0.047 and gaps[-2:].min() > 0.057
    for i in range(spec.interior.row_sizes[0]):
        for placement in ("dashboard", "handheld", "lap"):
            pose = front_phone_pose(spec, seat_index=i, placement=placement)
            # Verify the center and both microphones without the HDF5 extra.
            axis = Rotation.from_euler("xyz", pose.orientation_deg, degrees=True).apply(
                [0.06, 0, 0]
            )
            origin = np.array(pose.position_m)
            for shell in (seats, cabin):
                for point in (origin, origin - axis, origin + axis):
                    assert _inside(shell.mesh, point), (preset, i, placement, point)
    assert cabin.report.volume_m3 < seats.report.volume_m3
    for tag in SHELL_TAGS:
        assert cabin.report.area_by_tag_m2[tag] == pytest.approx(seats.report.area_by_tag_m2[tag])
    tag = f"seat_{spec.interior.seat_trim_type}"
    assert cabin.report.area_by_tag_m2[tag] < seats.report.area_by_tag_m2[tag]
    verify_shell(cabin.mesh, cabin.tags, spec, occupants=True)
    with pytest.raises(ValueError, match="tag"):
        verify_shell(seats.mesh, seats.tags, spec, occupants=True)
    with pytest.raises(ValueError, match="tag"):
        verify_shell(cabin.mesh, cabin.tags, spec, seats=True)


def test_driver_contact_and_vacant_mask() -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    assert spec.occupants and spec.interior
    seats = build_cabin(spec, seats=True)
    driver = build_cabin(spec, occupants=True)
    (person,) = _people(driver, spec)
    assert person.bounds[1, 1] < 0
    assert person.bounds[1, 0] < spec.interior.row2_x
    assert person.bounds[0, 2] == pytest.approx(0.22 * spec.envelope.cabin_height)
    # Each person replaces the complete exposed cushion and inclined back.
    contact = 0.36 * (0.20 + 0.34 * spec.envelope.cabin_height / np.cos(np.deg2rad(22)))
    fabric = seats.report.area_by_tag_m2["seat_fabric"]
    assert driver.report.area_by_tag_m2["seat_fabric"] == pytest.approx(fabric - contact)
    vacant = replace(spec.occupants, occupant_mask=(False,) * 5)
    shell = build_cabin(replace(spec, occupants=vacant), occupants=True)
    np.testing.assert_array_equal(seats.mesh.vertices, shell.mesh.vertices)
    np.testing.assert_array_equal(seats.mesh.faces, shell.mesh.faces)
    assert seats.tags == shell.tags


@pytest.mark.parametrize(
    ("index", "row", "side"), [(0, 1, -1), (1, 1, 1), (3, 2, 0), (5, 3, -1), (7, 3, 1)]
)
def test_mpv_mask_order(index: int, row: int, side: int) -> None:
    spec = load_cabin_spec(VEHICLES / "mpv_3row.json")
    assert spec.occupants and spec.interior
    pose = replace(spec.occupants, occupant_mask=tuple(i == index for i in range(8)))
    spec = replace(spec, occupants=pose)
    (person,) = _people(build_cabin(spec, occupants=True), spec)
    x, y, _ = person.bounds.mean(axis=0)
    assert abs(x - getattr(spec.interior, f"row{row}_x")) < 0.25
    assert y == pytest.approx(side * (0.395 if row == 1 else 0.44))


def test_pickup_occupants_follow_selected_seat_centers() -> None:
    spec = load_cabin_spec(VEHICLES / "pickup.json")
    assert spec.occupants and spec.interior
    centers = (-0.455, 0.455, -0.455, 0, 0.455)
    layout = replace(spec.interior, seat_center_y=centers)
    pose = replace(spec.occupants, occupant_mask=(False, True, True, False, False))
    spec = replace(spec, interior=layout, occupants=pose)
    people = _people(build_cabin(spec, occupants=True), spec)
    front, rear = sorted(people, key=lambda patch: patch.bounds[0, 0])
    for person, x, y in ((front, layout.row1_x, centers[1]), (rear, layout.row2_x, centers[2])):
        assert abs(person.bounds[:, 0].mean() - x) < 0.25
        crown = np.isclose(person.vertices[:, 2], person.bounds[1, 2])
        assert person.vertices[crown, 1].mean() == pytest.approx(y)


def test_stature_and_head_rotation() -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    assert spec.occupants

    def pose(height: float, yaw: float, pitch: float) -> trimesh.Trimesh:
        people = replace(
            spec.occupants, occupant_stature=height, head_yaw_deg=yaw, head_pitch_deg=pitch
        )
        config = replace(spec, occupants=people)
        (patch,) = _people(build_cabin(config, occupants=True), config)
        return patch

    small = pose(1.60, 0, 0)
    tall = pose(1.83, 0, 0)
    assert tall.bounds[1, 2] > small.bounds[1, 2]
    assert np.ptp(tall.vertices[:, 1]) > np.ptp(small.vertices[:, 1])
    turned = pose(1.71, 15, -8)
    # The crown normal follows Rz(yaw) Ry(pitch) +Z.
    y, p = np.deg2rad([15, -8])
    normal = np.array([np.cos(y) * np.sin(p), np.sin(y) * np.sin(p), np.cos(p)])
    assert np.count_nonzero(np.all(np.isclose(turned.face_normals, normal), axis=1)) == 2
    left = pose(1.71, -1e-7, 12)
    right = pose(1.71, 1e-7, 12)
    assert left.area == pytest.approx(right.area, abs=1e-8)
    # Coplanar quads can change diagonals without moving the surface.
    _, distances, _ = trimesh.proximity.closest_point_naive(right, left.triangles_center)
    assert distances.max() < 1e-8


def test_reject_collisions_and_invalid_mode() -> None:
    spec = load_cabin_spec(VEHICLES / "coupe.json")
    assert spec.occupants
    original = replace(spec.occupants, occupant_mask=(True, False, False, True))
    with pytest.raises(ValueError, match="seat 4 clearance to glass_side_rear"):
        build_cabin(replace(spec, occupants=original), occupants=True)
    with pytest.raises(ValueError, match="occupants section"):
        build_cabin(replace(spec, occupants=None), occupants=True)
    with pytest.raises(ValueError, match="boolean"):
        build_cabin(spec, occupants="false")


def test_repeatable_occupant_export(tmp_path: Path) -> None:
    preset = VEHICLES / "hatchback.json"
    config = load_cabin_spec(preset)
    path = tmp_path / "people.obj"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cabinrir",
            "build-shell",
            str(preset),
            "--occupants",
            "--seed",
            "14",
            "--output",
            str(path),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    repeat = tmp_path / "again.obj"
    build_cabin(config, occupants=True, seed=14).export_obj(repeat)
    assert "occupant " in result.stdout and "g occupant" in path.read_text().splitlines()
    assert path.read_bytes() == repeat.read_bytes()
