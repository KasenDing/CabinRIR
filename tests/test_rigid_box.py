"""Offline geometry, material and link checks for the isolated floor experiments."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
import numpy as np

BOX = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/_rigid_box.py"))
A = BOX["A"]
check_floor = BOX["check_floor"]


def test_closed_inward_rigid_box() -> None:
    data = BOX["room_data"]()
    assert data["sources"] == [{"xyz": [0, 0, 0.12]}]
    assert data["receivers"] == [{"xyz": [0, 0, 0.21]}, {"xyz": [0.16, 0, 0.13]}]
    assert set(data["mats_hash"]) == {"_RIGID"}
    material = data["mats_hash"]["_RIGID"]
    assert material["sides"] == [0] * 12
    faces = np.array(material["tris"])
    edges = {(i, j) for tri in faces for i, j in zip(tri, np.roll(tri, -1))}
    assert len(edges) == 36 and all((j, i) in edges for i, j in edges)
    a, b, c = np.array(material["pts"])[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    assert (np.sum(normal * ([0, 0, A / 2] - a), axis=1) > 0).all()
    assert np.sum(normal * a) / 6 == pytest.approx(-4 * A**3)


def test_only_the_inward_floor_changes_material() -> None:
    original = BOX["room_data"]()
    data = BOX["room_data"](resistive=True)
    assert data["sources"] == original["sources"] and data["receivers"] == original["receivers"]
    materials = data["mats_hash"]
    assert set(materials) == {"_RIGID", "floor"}

    def triangles(material: dict) -> np.ndarray:
        return np.array(material["pts"])[material["tris"]]

    faces = triangles(original["mats_hash"]["_RIGID"])
    bottom = (faces[:, :, 2] == 0).all(axis=1)
    np.testing.assert_array_equal(triangles(materials["_RIGID"]), faces[~bottom])
    np.testing.assert_array_equal(triangles(materials["floor"]), faces[bottom])
    assert materials["_RIGID"]["sides"] == [0] * 10
    assert materials["floor"]["sides"] == [2, 2]


def _case(fcc: bool) -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    h = A / 24
    v = (np.arange(56) - 27.5) * h
    shape = (56, 56, 56)
    grid = SimpleNamespace(Nxyz=shape, h=h, xv=v, yv=v, zv=v)
    corners = np.indices((2, 2, 2)).reshape(3, 8) * (2 if fcc else 1)

    def stencil(x: int, z: int) -> np.ndarray:
        return np.ravel_multi_index(corners + np.array([[x], [28], [z]]), shape)

    com = SimpleNamespace(
        in_ixyz=stencil(28, 30),
        out_ixyz=np.stack([stencil(28, 32), stencil(32, 30), stencil(28, 22), stencil(32, 24)]),
    )
    # Form a finite horizontal patch. A link hits it when both ends are on
    # the patch's two layers at different heights, including diagonal links.
    xyz = np.mgrid[4:52, 4:52, 27:29].reshape(3, -1).T
    pairs = np.eye(3, dtype=int)
    if fcc:
        xyz = xyz[xyz.sum(axis=1) % 2 == 0]
        pairs = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1], [1, -1, 0], [0, 1, -1], [1, 0, -1]])
    directions = np.stack((pairs, -pairs), axis=1).reshape(-1, 3)
    end = xyz[:, None] + directions
    on_patch = ((end >= [4, 4, 27]) & (end < [52, 52, 29])).all(axis=2)
    blocked = on_patch & (end[..., 2] != xyz[:, 2, None])
    scene = SimpleNamespace(
        VV=directions,
        bn_ixyz=np.ravel_multi_index(xyz.T, shape),
        adj_bn=~blocked,
        mat_bn=np.full(len(xyz), -1, dtype=np.int8),
        saf_bn=blocked.sum(axis=1) / (np.sqrt(2) if fcc else 1),
    )
    return grid, scene, com


@pytest.mark.parametrize("fcc", [False, True])
def test_floor_location_and_time_limit(fcc: bool) -> None:
    grid, scene, com = _case(fcc)
    # The next step brings the halo beyond the ceiling at z = 24h.
    last = 34 if fcc else 36
    assert check_floor(grid, scene, com, last, fcc) == 28
    with pytest.raises(ValueError, match="non-floor"):
        check_floor(grid, scene, com, last + 1, fcc)
    com.out_ixyz[[0, 2]] = com.out_ixyz[[2, 0]]
    with pytest.raises(ValueError, match="side"):
        check_floor(grid, scene, com, 20, fcc)
    com.out_ixyz[[0, 2]] = com.out_ixyz[[2, 0]]
    grid.zv = grid.zv + 0.1 * grid.h
    with pytest.raises(ValueError, match="half-cell"):
        check_floor(grid, scene, com, 20, fcc)


@pytest.mark.parametrize("fraction", [-0.25, 0.25])
def test_rigid_cartesian_midpoint_tracks_both_floor_layers(fraction: float) -> None:
    grid, scene, com = _case(False)
    offset = fraction * grid.h
    grid.zv = grid.zv + offset
    assert check_floor(grid, scene, com, 20, False, midpoint_m=offset) == 28
    with pytest.raises(ValueError):
        check_floor(grid, scene, com, 20, False, midpoint_m=-offset)
    # Keep the midpoint but change both nodes' distances to the true floor.
    grid.zv[27:29] += [-0.1 * grid.h, 0.1 * grid.h]
    with pytest.raises(ValueError):
        check_floor(grid, scene, com, 20, False, midpoint_m=offset)


@pytest.mark.parametrize(
    "fraction, fcc, resistive",
    [
        (0.25, True, False),
        (-0.25, False, True),
        (-0.5, False, False),
        (0.5, False, False),
        (0.75, False, False),
    ],
)
def test_offset_requires_straddling_rigid_cartesian_links(
    fraction: float, fcc: bool, resistive: bool
) -> None:
    grid, scene, com = _case(fcc)
    if resistive:
        z = np.unravel_index(scene.bn_ixyz, grid.Nxyz)[2]
        scene.mat_bn[z == 28] = 0
    offset = fraction * grid.h
    grid.zv = grid.zv + offset
    with pytest.raises(ValueError):
        check_floor(grid, scene, com, 20, fcc, resistive=resistive, midpoint_m=offset)


def test_floor_cannot_touch_a_layer_within_midpoint_tolerance() -> None:
    grid, scene, com = _case(False)
    grid.zv = grid.zv - grid.h / 2
    assert grid.zv[28] == 0
    with pytest.raises(ValueError):
        check_floor(grid, scene, com, 20, False, midpoint_m=-grid.h / 2 + 1e-13)


@pytest.mark.parametrize("fcc", [False, True])
@pytest.mark.parametrize("hole", [False, True])
def test_symmetric_errors_survive_a_reciprocity_check(fcc: bool, hole: bool) -> None:
    grid, scene, com = _case(fcc)
    # Open one crossing or block a tangential link, in both directions.
    j = (3 if fcc else 5) if hole else 0
    start = np.array([28, 28, 28])
    ids = np.ravel_multi_index(np.stack([start, start + scene.VV[j]]).T, grid.Nxyz)
    p, q = np.searchsorted(scene.bn_ixyz, ids)
    scene.adj_bn[p, j] = scene.adj_bn[q, j ^ 1] = hole
    # An open Cartesian link removes both boundary nodes entirely.
    keep = ~scene.adj_bn.all(axis=1)
    for key in ("bn_ixyz", "mat_bn", "saf_bn", "adj_bn"):
        setattr(scene, key, getattr(scene, key)[keep])
    with pytest.raises(ValueError, match="floor nodes|floor-crossing"):
        check_floor(grid, scene, com, 20, fcc)


def test_fcc_parity_stencil_order_and_material() -> None:
    grid, scene, com = _case(True)
    scene.bn_ixyz += grid.Nxyz[1] * grid.Nxyz[2]
    with pytest.raises(ValueError, match="floor nodes"):
        check_floor(grid, scene, com, 20, True)
    scene.bn_ixyz -= grid.Nxyz[1] * grid.Nxyz[2]
    scene.mat_bn[0] = 0
    with pytest.raises(ValueError, match="rigid"):
        check_floor(grid, scene, com, 20, True)
    scene.mat_bn[0] = -1
    scene.VV = scene.VV[::-1]
    with pytest.raises(ValueError, match="directions"):
        check_floor(grid, scene, com, 20, True)


@pytest.mark.parametrize("fcc", [False, True])
@pytest.mark.parametrize("above", [False, True])
def test_resistive_floor_side_and_projected_area(fcc: bool, above: bool) -> None:
    grid, scene, com = _case(fcc)
    z = np.unravel_index(scene.bn_ixyz, grid.Nxyz)[2]
    scene.mat_bn[z == 28] = 0
    assert check_floor(grid, scene, com, 20, fcc, resistive=True) == 28
    # Corrupt one central node on either side, respecting even FCC parity.
    point = (28, 28, 28) if above else (28, 29, 27)
    i = np.searchsorted(scene.bn_ixyz, np.ravel_multi_index(point, grid.Nxyz))
    scene.mat_bn[i] = -1 if above else 0
    with pytest.raises(ValueError, match="material"):
        check_floor(grid, scene, com, 20, fcc, resistive=True)
    scene.mat_bn[i] = 0 if above else -1
    scene.saf_bn[i] *= 1.000001
    with pytest.raises(ValueError, match="area factor"):
        check_floor(grid, scene, com, 20, fcc, resistive=True)
