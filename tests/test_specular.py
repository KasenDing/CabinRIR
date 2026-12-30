"""Specular image geometry, independent of pressure and material models."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("trimesh")
import numpy as np
import trimesh

from cabinrir.solvers._specular import trace, trace_pairs


def _cube() -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=[2, 2, 2])
    mesh.invert()
    return mesh


def test_six_box_images_and_reciprocity() -> None:
    mesh = _cube()
    source = np.array([-0.4, 0.2, 0.3])
    receiver = np.array([0.1, -0.1, -0.4])
    tags = ["wall"] * len(mesh.faces)
    clear, paths = trace(mesh, tags, source, receiver)
    assert clear and len(paths) == 6
    assert trace(mesh, tags, receiver, source) == (clear, paths)
    for axis in range(3):
        for wall in (-1, 1):
            image = source.copy()
            image[axis] = 2 * wall - source[axis]
            ray = image - receiver
            expected = receiver + ray * ((wall - receiver[axis]) / ray[axis])
            (path,) = [p for p in paths if np.isclose(p.point_m[axis], wall)]
            np.testing.assert_allclose(path.point_m, expected, atol=1e-14)
            assert path.incidence_cosine == pytest.approx(abs(ray[axis]) / np.linalg.norm(ray))
            assert path.tag == "wall"


def test_same_tag_seam_counts_once_and_material_boundary_is_omitted() -> None:
    mesh = _cube()
    tags = ["wall"] * len(mesh.faces)
    s, r = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
    # All six image points lie on the diagonals of the tessellated walls.
    _, paths = trace(mesh, tags, s, r)
    assert len(paths) == 6
    assert {p.point_m for p in paths} == {tuple(row) for row in np.vstack([np.eye(3), -np.eye(3)])}
    floor = np.flatnonzero((mesh.triangles[:, :, 2] == -1).all(axis=1))
    tags[floor[0]] = "carpet"
    _, paths = trace(mesh, tags, s, r)
    assert len(paths) == 5 and all(p.point_m[2] != -1 for p in paths)


def test_omit_grazing_incidence() -> None:
    s, r = np.array([-0.75, 0.0, 1 - 2e-9]), np.array([0.75, 0.0, 1 - 2e-9])
    clear, paths = trace(_cube(), ["wall"] * 12, s, r)
    assert clear and len(paths) == 5
    assert all(p.point_m[2] < 1 for p in paths)


def _elbow() -> trimesh.Trimesh:
    # Extrude the L-shaped footprint [0,2]² minus the upper right unit square.
    ring = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    vertices = [[x, y, z] for z in (0, 1.2) for x, y in ring]
    floor = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])
    sides = []
    for i in range(6):
        j = (i + 1) % 6
        sides.extend([(i, i + 6, j), (i + 6, j + 6, j)])
    return trimesh.Trimesh(vertices, np.vstack([floor, floor[:, ::-1] + 6, sides]), process=False)


@pytest.mark.parametrize(("y", "visible"), [(1.0, True), (1.1, False), (1.25, False)])
def test_second_leg_clear_tangent_or_blocked(y: float, visible: bool) -> None:
    mesh = _elbow()
    tags = ["wall"] * len(mesh.faces)
    s, r = np.array([0.5, 0.5, 0.6]), np.array([0.5, y, 0.6])
    clear, paths = trace(mesh, tags, s, r)
    assert clear
    # The image point on x=2 exists in all three cases. Its receiver leg passes
    # through the reflex edge (1, 1) exactly for y=1.1 and exits the air above it.
    assert any(p.point_m[0] == pytest.approx(2) for p in paths) == visible
    assert trace(mesh, tags, r, s) == (clear, paths)


def test_reflex_edge_is_neither_a_mirror_nor_a_clear_line_of_sight() -> None:
    mesh = _elbow()
    tags = ["wall"] * len(mesh.faces)
    r = np.array([0.5, 1.5, 0.6])
    clear, paths = trace(mesh, tags, np.array([0.5, 0.5, 0.6]), r)
    assert clear and all(p.point_m != pytest.approx((1, 1, 0.6)) for p in paths)
    for x in (1.5, 1.8):  # Tangent at the edge, then blocked by the missing quadrant.
        clear, paths = trace(mesh, tags, np.array([x, 0.5, 0.6]), r)
        assert not clear and paths


def test_eighteen_two_bounce_box_images_and_reciprocity() -> None:
    mesh = _cube()
    half = np.array([1.0, 0.75, 0.6])
    mesh.apply_scale(half)
    tags = ["xyz"[np.argmax(abs(c / half))] for c in mesh.triangles_center]
    # Work in units of half the side lengths, restoring meters for points and angles.
    s, r = np.array([-0.37, 0.19, 0.32]), np.array([0.16, -0.14, -0.43])
    forward = trace_pairs(mesh, tags, s * half, r * half)
    reverse = [(b, a) for a, b in trace_pairs(mesh, tags, r * half, s * half)]
    assert len(forward) == len(reverse) == 18
    # Tile space with reflected boxes. A cell two walls away has one receiver image.
    for index in np.ndindex(5, 5, 5):
        cell = np.array(index) - 2
        if np.sum(abs(cell)) != 2:
            continue
        ray = 2 * cell + (-1.0) ** cell * r - s
        crossings = sorted(
            ((np.sign(k) * (2 * j + 1) - s[i]) / ray[i], i)
            for i, k in enumerate(cell)
            for j in range(abs(k))
        )
        # Fold each crossing back into [-1, 1] along all three axes.
        unfolded = np.array([s + u * ray for u, _ in crossings])
        expected = half * (1 - abs((unfolded + 1) % 4 - 2))
        cosines = abs(ray * half) / np.linalg.norm(ray * half)
        for paths in (forward, reverse):
            (pair,) = [
                pair
                for pair in paths
                if np.allclose([p.point_m for p in pair], expected, atol=1e-13, rtol=0)
            ]
            for p, (_, axis) in zip(pair, crossings, strict=True):
                assert p.tag == "xyz"[axis]
                assert p.incidence_cosine == pytest.approx(cosines[axis])


def test_two_bounces_at_coplanar_seams_and_simultaneous_walls() -> None:
    mesh = _cube()
    tags = ["wall"] * len(mesh.faces)
    s, r = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
    # Four Y/Z images hit a crease. Both X/X paths hit two triangulation seams.
    pairs = trace_pairs(mesh, tags, s, r)
    assert len(pairs) == 14
    assert sum(a.incidence_cosine == b.incidence_cosine == 1 for a, b in pairs) == 2
    left = np.flatnonzero((mesh.triangles[:, :, 0] == -1).all(axis=1))
    tags[left[0]] = "glass"
    assert len(trace_pairs(mesh, tags, s, r)) == 12


@pytest.mark.parametrize(("offset", "count"), [(0.3, 2), (0.5, 0), (0.7, 0)])
def test_floor_ceiling_middle_leg_clear_tangent_or_blocked(offset: float, count: int) -> None:
    mesh = _elbow()
    tags = ["floor"] * 4 + ["ceiling"] * 4 + ["wall"] * 12
    s, r = np.array([1.5, offset, 0.6]), np.array([offset, 1.5, 0.6])
    # The outer legs stay in their arms. Only the middle leg can touch or cross
    # the missing quadrant, along x + y = 1.5 + offset.
    pairs = trace_pairs(mesh, tags, s, r)
    assert sum({a.tag, b.tag} == {"floor", "ceiling"} for a, b in pairs) == count
