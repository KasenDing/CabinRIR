"""Round-trip generated cabin surfaces through the PFFDTD scene format offline."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from cabinrir.geometry import CabinSpec, load_cabin_spec

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
import numpy as np
import trimesh

from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import CabinShell, build_shell
from cabinrir.solvers.pffdtd_scene import export_scene

pytestmark = pytest.mark.geometry

VEHICLES = Path(__file__).resolve().parents[1] / "configs/vehicles"
SOURCES = [[1.32, -0.55, 0.90], [0.785, -0.55, 0.90]]
RECEIVERS = [[1.32, 0.55, 0.90], [0.785, 0.0, 0.90]]


@pytest.fixture(scope="module")
def occupied() -> tuple[CabinSpec, CabinShell]:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    return spec, build_cabin(spec, occupants=True)


@pytest.mark.parametrize("preset", ["sedan", "hatchback"])
def test_scene(tmp_path: Path, preset: str, occupied: tuple[CabinSpec, CabinShell]) -> None:
    if preset == "sedan":
        spec = load_cabin_spec(VEHICLES / "sedan.json")
        shell = build_shell(spec)
    else:
        spec, shell = occupied
    path, repeat = tmp_path / "scene.json", tmp_path / "repeat.json"
    for output in (path, repeat):
        export_scene(
            output, shell, spec=spec, source_positions=SOURCES, receiver_positions=RECEIVERS
        )
    assert path.read_bytes() == repeat.read_bytes()
    scene = json.loads(path.read_text(encoding="utf-8"))
    assert set(scene) == {"mats_hash", "sources", "receivers"}
    assert scene["sources"] == [{"xyz": p} for p in SOURCES]
    assert scene["receivers"] == [{"xyz": p} for p in RECEIVERS]
    assert list(scene["mats_hash"]) == sorted(set(shell.tags))
    volume = 0.0
    for tag, data in scene["mats_hash"].items():
        assert set(data) == {"pts", "tris", "sides", "color"}
        assert len(data["color"]) == 3 and all(0 <= c <= 255 for c in data["color"])
        mask = np.array(shell.tags) == tag
        assert data["sides"] == [2] * int(mask.sum())
        faces = np.asarray(data["tris"])
        assert faces.dtype.kind in "iu"
        np.testing.assert_array_equal(np.unique(faces), np.arange(len(data["pts"])))
        # Keep the exported winding and vertex order, including at material seams.
        patch = trimesh.Trimesh(data["pts"], faces, process=False)
        np.testing.assert_array_equal(patch.triangles, shell.mesh.triangles[mask])
        np.testing.assert_allclose(patch.face_normals, shell.mesh.face_normals[mask])
        assert patch.area == pytest.approx(shell.report.area_by_tag_m2[tag])
        # Each open patch contributes oriented tetrahedra to the closed cavity.
        a, b, c = patch.triangles.transpose(1, 0, 2)
        volume += np.sum(a * np.cross(b, c)) / 6
    assert volume == pytest.approx(-shell.report.volume_m3)


@pytest.mark.parametrize(
    "point",
    [
        "vertex",
        "centroid",
        [-1, 0, 0.45],
        [0.785, -0.355, 0.90],  # Inside the driver's head
        [0.85, 0.0, 0.10],  # Inside the console
        [True, 0, 0.90],
        [np.nan, 0, 0.90],
        [1, 0, np.inf],
        [0.785, 0.0],
    ],
)
def test_invalid_position(
    tmp_path: Path, occupied: tuple[CabinSpec, CabinShell], point: str | list[float]
) -> None:
    spec, shell = occupied
    path = tmp_path / "bad.json"
    if point == "vertex":
        point = shell.mesh.triangles[shell.tags.index("occupant"), 0].tolist()
    elif point == "centroid":
        point = shell.mesh.triangles_center[shell.tags.index("glass_windshield")].tolist()
    for sources, receivers in [([point], RECEIVERS), (SOURCES, [point])]:
        with pytest.raises(ValueError):
            export_scene(
                path, shell, spec=spec, source_positions=sources, receiver_positions=receivers
            )
        assert not path.exists()


def test_recheck_inputs_before_writing(
    tmp_path: Path, occupied: tuple[CabinSpec, CabinShell]
) -> None:
    spec, shell = occupied
    path = tmp_path / "scene.json"
    channels = {"source_positions": SOURCES, "receiver_positions": RECEIVERS}
    flipped = shell.mesh.copy()
    flipped.invert()
    relabeled = tuple("seat_fabric" if tag == "occupant" else tag for tag in shell.tags)
    for bad in (
        replace(shell, mesh=flipped),
        replace(shell, tags=shell.tags[:-1]),
        replace(shell, tags=relabeled),
    ):
        with pytest.raises(ValueError):
            export_scene(path, bad, spec=spec, **channels)
    with pytest.raises(ValueError):
        export_scene(path.with_suffix(".obj"), shell, spec=spec, **channels)
    with pytest.raises(ValueError):
        export_scene(path, shell, spec=spec, c0=410.0, **channels)
    with pytest.raises(ValueError):
        export_scene(
            path, shell, spec=spec, source_positions=SOURCES, receiver_positions=SOURCES[1:]
        )
    assert not path.exists()
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        export_scene(path, shell, spec=spec, **channels)
    assert path.read_bytes() == b"existing"


def test_b_pillar_excludes_receivers_on_both_sides(tmp_path: Path) -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    assert spec.interior is not None
    trimmed = replace(spec, interior=replace(spec.interior, b_pillar_depth=0.09))
    source = [[1.26, 0, 0.74]]
    # The nominal half-width at this height is about 0.70 m. The new inner
    # face lies near |Y| = 0.61 m, on both sides of the fixed sill midpoint.
    mics = [[1.26, -0.655, 0.74], [1.26, 0.655, 0.74]]
    export_scene(
        tmp_path / "original.json",
        build_cabin(spec),
        spec=spec,
        source_positions=source,
        receiver_positions=mics,
    )
    cabin = build_cabin(trimmed)
    for mic in mics:
        with pytest.raises(ValueError, match="receiver 0 must lie strictly inside"):
            export_scene(
                tmp_path / "blocked.json",
                cabin,
                spec=trimmed,
                source_positions=source,
                receiver_positions=[mic],
            )
    export_scene(
        tmp_path / "inside.json",
        cabin,
        spec=trimmed,
        source_positions=source,
        receiver_positions=[[1.26, -0.55, 0.74], [1.26, 0.55, 0.74]],
    )
