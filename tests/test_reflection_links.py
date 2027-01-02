"""Synthetic tilted plane with no dependency on a CAD kernel or wave engine."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("numpy")
import numpy as np

H = 0.020
NORMAL = np.array([0.6, 0, 0.8])
POINT = H * np.array([0.05, 0, -0.01])
Plane = tuple[SimpleNamespace, SimpleNamespace]


@pytest.fixture
def links(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import check_reflection_links

    return check_reflection_links


@pytest.fixture
def plane() -> Plane:
    axis = H * (np.arange(12) - 5.5)
    x, _, z = np.meshgrid(axis, axis, axis, indexing="ij")
    air = 3 * (x - POINT[0]) + 4 * (z - POINT[2]) > 0
    # Install paired flags wherever two neighboring cell labels differ.
    adjacent = np.ones((*air.shape, 6), dtype=bool)
    for i in range(3):
        match = np.diff(air, axis=i) == 0
        np.moveaxis(adjacent[..., 2 * i], i, 0)[:-1] = np.moveaxis(match, i, 0)
        np.moveaxis(adjacent[..., 2 * i + 1], i, 0)[1:] = np.moveaxis(match, i, 0)
    nodes = np.flatnonzero(~adjacent.all(axis=-1))[::-1]
    flags = adjacent.reshape(-1, 6)[nodes]
    grid = SimpleNamespace(xv=axis, yv=axis, zv=axis, Nxyz=air.shape, h=H)
    scene = SimpleNamespace(
        VV=np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]),
        bn_ixyz=nodes,
        adj_bn=flags,
        mat_bn=np.where(air.flat[nodes], 3, -1),
        saf_bn=(~flags) @ np.array([0.6, 0.6, 0, 0, 0.8, 0.8]),
    )
    return grid, scene


def test_projected_midpoints(links: ModuleType, plane: Plane) -> None:
    result = links.inspect_patch(*plane, 3, POINT, NORMAL, 0.1)
    # A disk of radius 2h cuts eight X and ten Z links. Selecting midpoints
    # instead of intersections would include two extra Z links.
    np.testing.assert_array_equal(result.counts, [8, 0, 10])
    delta = H * np.array([-0.222, 0.178, -0.322, 0.278, 0.078])
    weights = np.array([4 * 0.6, 4 * 0.6, 4 * 0.8, 4 * 0.8, 2 * 0.8])
    assert result.area_m2 == pytest.approx(weights.sum() * H**2)
    assert result.mean_m == pytest.approx(np.average(delta, weights=weights))
    assert result.rms_m == pytest.approx(np.sqrt(np.average(delta**2, weights=weights)))
    assert (result.min_m, result.max_m) == pytest.approx((delta.min(), delta.max()))


@pytest.mark.parametrize("damage", ["reverse", "hole", "extra", "material", "back", "area"])
def test_damaged_panel(links: ModuleType, plane: Plane, damage: str) -> None:
    grid, scene = plane
    rows = np.full(grid.Nxyz, -1)
    rows.flat[scene.bn_ixyz] = np.arange(len(scene.bn_ixyz))
    front, back, neighbor = rows[5, 5, 6], rows[5, 5, 5], rows[5, 6, 6]
    assert min(front, back, neighbor) >= 0
    if damage in {"reverse", "hole"}:
        scene.adj_bn[back, 4] = True
        if damage == "hole":
            scene.adj_bn[front, 5] = True
    elif damage == "extra":
        scene.adj_bn[front, 2] = scene.adj_bn[neighbor, 3] = False
    elif damage == "material":
        scene.mat_bn[front] = 2
    elif damage == "back":
        scene.mat_bn[back] = 3
    else:
        scene.saf_bn[front] = 1
    with pytest.raises(ValueError, match="link|material|area"):
        links.inspect_patch(*plane, 3, POINT, NORMAL, 0.1)


def test_ambiguous_plane(links: ModuleType, plane: Plane) -> None:
    with pytest.raises(ValueError, match="halo"):
        links.inspect_patch(*plane, 3, POINT, NORMAL, 0.08)
    with pytest.raises(ValueError, match="ambiguous"):
        links.inspect_patch(*plane, 3, np.full(3, H / 2), NORMAL, 0.1)


def test_endpoints_match_free_field_corner_sum(links: ModuleType) -> None:
    from archive import check_free_field as free

    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    weights = np.prod(np.where(corners, 0.25, 0.75), axis=1)
    s = POINT + H / 4
    xyz = POINT + H * corners
    vector = H * np.array([12, -7, 4])
    ratio = links.endpoint_ratio(s, s + vector, xyz, xyz + vector, weights, weights)
    assert ratio.shape == (601,) and np.iscomplexobj(ratio)
    expected = free.corner_ratio(vector[None, :], H, 0.25)[0]
    # The two grids share every 25 Hz from 1200 to 1800 Hz.
    np.testing.assert_allclose(
        ratio[::25], expected[free.FREQUENCIES >= 1200][::2], atol=1e-13, rtol=0
    )


def test_tilted_image_and_reversed_endpoints(links: ModuleType) -> None:
    corners = H * np.indices((2, 2, 2)).reshape(3, -1).T
    a = POINT + H * np.array([3, 0, 4]) + corners
    b = POINT + H * np.array([6, 5, 8]) + corners
    ws, wr = np.zeros(8), np.zeros(8)
    ws[[0, 4]] = [0.75, 0.25]  # source lies on an X edge
    wr[[0, 1]] = [0.4, 0.6]  # receiver lies on a Z edge
    s, r = ws @ a, wr @ b
    plane = (POINT, NORMAL)
    ratio = links.endpoint_ratio(s, r, a, b, ws, wr, plane=plane)
    reverse = links.endpoint_ratio(r, s, b, a, wr, ws, plane=plane)
    np.testing.assert_allclose(ratio, reverse, atol=1e-13, rtol=0)

    def green(x: float, z: float) -> np.ndarray:
        # Heights add across the image plane. Tangent axes are Y and (0.8, 0, -0.6).
        d = H * np.sqrt((15 + 0.6 * x + 0.8 * z) ** 2 + 5**2 + (0.8 * x + 0.6 * z) ** 2)
        return np.exp(-2j * np.pi * np.array([1200, 1524, 1800]) * d / 343.2) / d

    total = 0.30 * green(0, 0) + 0.45 * green(0, 1) + 0.10 * green(1, 0) + 0.15 * green(1, 1)
    np.testing.assert_allclose(ratio[[0, 324, 600]], total / green(0.25, 0.6), atol=1e-13, rtol=0)


def test_singular_endpoints_and_invalid_plane(links: ModuleType) -> None:
    a = H * np.indices((2, 2, 2)).reshape(3, -1).T + H
    b = a + 5 * H
    w = np.full(8, 0.125)
    with pytest.raises(ValueError):
        links.endpoint_ratio(w @ a, w @ a, a, a, w, w)
    with pytest.raises(ValueError):  # distinct points sharing corners
        links.endpoint_ratio(w @ a, a[0], a, a, w, np.eye(8)[0])
    with pytest.raises(ValueError):  # normalized weights for the wrong physical endpoint
        links.endpoint_ratio(a[0], w @ b, a, b, w, w)
    for normal in (-NORMAL, np.zeros(3), 2 * NORMAL, np.full(3, np.nan)):
        with pytest.raises(ValueError):
            links.endpoint_ratio(w @ a, w @ b, a, b, w, w, plane=(POINT, normal))


def test_image_intersections_stay_in_the_checked_disk(links: ModuleType) -> None:
    # Normal distances 1 and 3 put the hit a quarter of the way along the tangent.
    a = (POINT + H * NORMAL)[None]
    b = POINT + H * (3 * NORMAL + np.array([[0, 2, 0], [0, -6, 0]]))
    assert links.hit_radius(a, b, POINT, NORMAL) == pytest.approx(1.5 * H)
    with pytest.raises(ValueError, match="disk"):
        links.hit_radius(a, b - [0, 3 * H, 0], POINT, NORMAL)
