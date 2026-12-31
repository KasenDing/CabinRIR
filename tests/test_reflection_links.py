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
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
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
