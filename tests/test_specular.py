"""Specular image geometry, independent of pressure and material models."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("trimesh")
import numpy as np
import trimesh

from cabinrir.solvers._specular import _clear, _planes, trace, trace_pairs, trace_triples
from cabinrir.solvers.visibility import _stable

pytestmark = pytest.mark.geometry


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


@pytest.mark.parametrize(
    ("x", "visible", "stable"),
    [(1.2, True, True), (1.5, False, False), (1.8, False, True)],
)
def test_visibility_stability_at_reflex_edge(x: float, visible: bool, stable: bool) -> None:
    planes, offsets = _planes(_elbow())
    a = planes @ [x, 0.5, 0.6] - offsets
    b = planes @ [0.5, 1.5, 0.6] - offsets
    assert _clear(a, b) == visible
    # At x=1.5 the segment touches the edge exactly. Arbitrarily small
    # shifts can open that path, but a fixed tangent is always blocked.
    assert _stable(a, b, 0.0, 0.0, visible)
    assert _stable(a, b, 0.01, 0.02, visible) == stable
    assert _stable(b, a, 0.02, 0.01, visible) == stable


def test_visibility_leaves_a_roundoff_guard_near_the_contact_threshold() -> None:
    planes, offsets = _planes(_cube())
    a = planes @ [0.99, 0.0, 0.0] - offsets
    b = planes @ [0.0, 0.0, 0.0] - offsets
    assert _clear(a, b)
    # Leave another 1 nm beyond the nominal contact tolerance before
    # declaring the entire ball clear of the wall at X = 1 m.
    assert not _stable(a, b, 0.01 - 1.5e-9, 0.0, True)
    assert _stable(a, b, 0.01 - 3e-9, 0.0, True)


@pytest.mark.parametrize(("x", "dz", "visible"), [(-0.4, -0.08, False), (-0.6, 0.08, True)])
def test_visibility_depends_on_which_endpoint_moves(x: float, dz: float, visible: bool) -> None:
    mesh = trimesh.Trimesh([[0, 0, 0], [4, 0, 0], [0, 4, 0]], [[0, 1, 2]], process=False)
    planes, offsets = _planes(mesh)
    source = np.array([x, 1, 0.25])
    receiver = np.array([x + 2, 1, -0.75])
    a, b = planes @ source - offsets, planes @ receiver - offsets
    assert _clear(a, b) == visible
    # At t=1/4 the ray crosses Z=0 at X=±0.1 m. Even with 80 mm motion
    # at the source the shift at that fixed t is only 60 mm. A vertical
    # shift changes t itself, taking the crossing past the X=0 edge.
    moved = planes @ (source + [0, 0, dz]) - offsets
    assert _clear(moved, b) != visible
    assert not _stable(a, b, 0.08, 0.0, visible)
    assert not _stable(b, a, 0.0, 0.08, visible)
    # With only the far endpoint free, t stays between 0.25/1.08 and
    # 0.25/0.92. The crossing stays on the original side of the edge.
    assert _stable(a, b, 0.0, 0.08, visible)
    assert _stable(b, a, 0.08, 0.0, visible)


@pytest.mark.parametrize(("order", "count"), [(2, 18), (3, 38)])
def test_tiled_box_images_and_reciprocity(order: int, count: int) -> None:
    mesh = _cube()
    half = np.array([1.0, 0.75, 0.6])
    mesh.apply_scale(half)
    tags = ["xyz"[np.argmax(abs(c / half))] for c in mesh.triangles_center]
    # Work in units of half the side lengths, restoring meters for points and angles.
    s, r = np.array([-0.37, 0.19, 0.32]), np.array([0.16, -0.14, -0.43])
    solve = trace_pairs if order == 2 else trace_triples
    forward = solve(mesh, tags, s * half, r * half)
    reverse = [path[::-1] for path in solve(mesh, tags, r * half, s * half)]
    assert len(forward) == len(reverse) == count
    # Tile space with reflected boxes. Each cell has one receiver image.
    for index in np.ndindex((2 * order + 1,) * 3):
        cell = np.array(index) - order
        if np.sum(abs(cell)) != order:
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
            (match,) = [
                path
                for path in paths
                if np.allclose([p.point_m for p in path], expected, atol=1e-13, rtol=0)
            ]
            for p, (_, axis) in zip(match, crossings, strict=True):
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


def test_three_bounces_can_return_to_the_same_seam() -> None:
    mesh = _cube()
    tags = ["wall"] * len(mesh.faces)
    s, r = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
    # Eight XYZ and eight XYY/XZZ images have simultaneous wall crossings.
    paths = trace_triples(mesh, tags, s, r)
    assert len(paths) == 38 - 16
    axial = [path for path in paths if all(p.incidence_cosine == 1 for p in path)]
    x = sorted(tuple(p.point_m[0] for p in path) for path in axial)
    np.testing.assert_allclose(x, [(-1, 1, -1), (1, -1, 1)], atol=1e-14, rtol=0)
    # A material change at x = -1 invalidates either the middle or both outer hits.
    left = np.flatnonzero((mesh.triangles[:, :, 0] == -1).all(axis=1))
    tags[left[0]] = "glass"
    remaining = trace_triples(mesh, tags, s, r)
    assert len(remaining) == len(paths) - 2
    assert all(path not in remaining for path in axial)


def test_three_bounces_with_sloping_side_walls() -> None:
    mesh = _cube()
    tags = [
        "roof" if z == 1 else "right" if x == 1 else "left" if x == -1 else "other"
        for x, _, z in mesh.triangles_center
    ]
    mesh.vertices[:, 0] += 0.5 * mesh.vertices[:, 2]
    # Launch along (3, 0, 4). After the roof, x - z/2 = 1 redirects the
    # reflected ray along -X until it hits the parallel wall x - z/2 = -1.
    paths = trace_triples(mesh, tags, np.zeros(3), np.array([-0.5, 0.0, 0.0]))
    (path,) = [p for p in paths if [hit.tag for hit in p] == ["roof", "right", "left"]]
    expected = [[0.75, 0, 1], [1.2, 0, 0.4], [-0.8, 0, 0.4]]
    np.testing.assert_allclose([p.point_m for p in path], expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        [p.incidence_cosine for p in path], [0.8, 2 / np.sqrt(5), 2 / np.sqrt(5)]
    )


@pytest.mark.parametrize("t", [0.1, 0.3])
@pytest.mark.parametrize(("offset", "count"), [(-0.02, 2), (0.0, 0), (0.02, 0)])
def test_all_four_legs_clear_tangent_or_blocked(t: float, offset: float, count: int) -> None:
    mesh = _elbow()
    tags = ["floor"] * 4 + ["ceiling"] * 4 + ["wall"] * 12
    s = np.array([1 + t, 1 - t + offset, 0.6])
    r = np.array([t, 2 - t + offset, 0.6])
    # Horizontal mirrors give hits at fractions 1/6, 1/2 and 5/6. At fraction t
    # the ray passes (1, 1 + offset) on leg one or two, then four or three in reverse.
    for a, b in ((s, r), (r, s)):
        paths = trace_triples(mesh, tags, a, b)
        assert sum(all(p.tag != "wall" for p in path) for path in paths) == count
