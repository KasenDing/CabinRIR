"""Rigid Cartesian modes from synthetic voxel links, without a wave engine."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

CELLS = (9, 7, 5)
DIRECTIONS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
H = 343.2 / 4000
DT = 0.999 / (4000 * np.sqrt(3))


@pytest.fixture
def modes(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_cabin_modes

    return check_cabin_modes


def _box(split: bool = False) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    labels = np.pad(np.ones(CELLS, dtype=int), 3)
    if split:
        labels[3:7, 3:-3, 3:-3] = 2
    # A change of region blocks both directions of a link.
    links = [labels == np.roll(labels, s, axis=i) for i in range(3) for s in (-1, 1)]
    adjacent = np.stack(links, axis=-1).reshape(-1, 6)
    nodes = np.flatnonzero(~adjacent.all(axis=1))
    return labels.shape, nodes, adjacent[nodes], DIRECTIONS.copy()


def test_rigid_box_cosine_modes_and_clock(modes: ModuleType) -> None:
    operator = modes.interior_operator(*_box())
    n = np.prod(CELLS)
    assert operator.format == "csr" and operator.shape == (n, n)
    assert (operator - operator.T).nnz == 0
    indices = np.indices(CELLS).reshape(3, -1).T
    angles = np.pi * indices / CELLS
    eigenvalues = 2 * (1 - np.cos(angles)).sum(axis=1)
    selected = np.argsort(eigenvalues)[:11]
    # Include the constant mode in this check of C order and half-cell walls.
    fields = np.cos((indices[:, None, :] + 0.5) * angles[selected]).prod(axis=-1)
    values = eigenvalues[selected]
    np.testing.assert_allclose(operator @ fields, fields * values, atol=1e-13, rtol=0)
    hz, residual = modes.frequencies(operator, H, DT, 10)
    courant = 343.2 * DT / H
    expected = np.arccos(1 - 0.5 * courant**2 * values[1:]) / (2 * np.pi * DT)
    np.testing.assert_allclose(hz, expected, rtol=1e-9, atol=0)
    assert 0 <= residual < 1e-8


def test_reject_leak_or_partition(modes: ModuleType) -> None:
    shape, nodes, adjacent, directions = _box()
    # Remove both sides of a face-center link. All remaining cuts are reciprocal.
    pair = np.ravel_multi_index(([2, 3], [5, 5], [5, 5]), shape)
    keep = ~np.isin(nodes, pair)
    assert np.count_nonzero(~keep) == 2
    with pytest.raises(ValueError):
        modes.interior_operator(shape, nodes[keep], adjacent[keep], directions)
    with pytest.raises(ValueError):
        modes.interior_operator(*_box(split=True))


def test_two_components_without_an_enclosure(modes: ModuleType) -> None:
    # A plane across the entire grid leaves both regions exposed at the edges.
    nodes = np.arange(np.prod(CELLS)).reshape(CELLS)[2:4].ravel()
    adjacent = np.ones((nodes.size, 6), dtype=bool)
    adjacent[: nodes.size // 2, 0] = False
    adjacent[nodes.size // 2 :, 1] = False
    with pytest.raises(ValueError):
        modes.interior_operator(CELLS, nodes, adjacent, DIRECTIONS)


def test_reject_damaged_boundary_links(modes: ModuleType) -> None:
    shape, nodes, adjacent, directions = _box()
    with pytest.raises(ValueError):
        modes.interior_operator(shape, nodes[1:], adjacent[1:], directions)
    with pytest.raises(ValueError):
        modes.interior_operator(shape, nodes, adjacent.astype(int), directions)
    with pytest.raises(ValueError):
        modes.interior_operator(shape, nodes, adjacent, directions[[2, 3, 0, 1, 4, 5]])


def test_reject_bad_grid_clock_or_mode_count(modes: ModuleType) -> None:
    operator = modes.interior_operator(*_box())
    for h, dt in ((0, DT), (np.inf, DT), (H, 0), (H, np.nan), (H, 2 * DT)):
        with pytest.raises(ValueError):
            modes.frequencies(operator, h, dt, 5)
    for count in (0, True, operator.shape[0]):
        with pytest.raises(ValueError):
            modes.frequencies(operator, H, DT, count)
