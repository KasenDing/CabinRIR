"""Rigid Cartesian modes from synthetic voxel links, without a wave engine."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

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
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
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
    operator, inside = modes.interior_operator(*_box())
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
    hz, shapes, residual = modes.eigenmodes(operator, H, DT, 10)
    courant = 343.2 * DT / H
    expected = np.arccos(1 - 0.5 * courant**2 * values[1:]) / (2 * np.pi * DT)
    np.testing.assert_allclose(hz, expected, rtol=1e-9, atol=0)
    assert 0 <= residual < 1e-8
    np.testing.assert_array_equal(np.argwhere(inside) - 3, indices)
    np.testing.assert_allclose(shapes.T @ shapes / n, np.eye(10), atol=1e-12)
    # The seventh and eighth shapes are (0,1,1) and (2,1,0), up to sign.
    pair = shapes[:, 6:8]
    pair *= np.sign((pair * fields[:, 7:9]).sum(axis=0))
    coords = tuple((np.arange(n) + 0.5) * H for n in CELLS)
    points = np.array([[1.7, 2.1, 2.4], [6.4, 3.6, 1.7]]) * H
    actual = modes.ModeFields(coords, pair.reshape(*CELLS, 2)).sample(points)

    def cosine(axis: int, order: int) -> np.ndarray:
        x = coords[axis]
        values = np.cos(np.pi * order * x / (H * CELLS[axis]))
        return np.interp(points[:, axis], x, values)

    expected_pair = 2 * np.column_stack([cosine(1, 1) * cosine(2, 1), cosine(0, 2) * cosine(1, 1)])
    np.testing.assert_allclose(actual, expected_pair, atol=1e-8, rtol=0)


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
    operator, _ = modes.interior_operator(*_box())
    for h, dt in ((0, DT), (np.inf, DT), (H, 0), (H, np.nan), (H, 2 * DT)):
        with pytest.raises(ValueError):
            modes.eigenmodes(operator, h, dt, 5)
    for count in (0, True, operator.shape[0]):
        with pytest.raises(ValueError):
            modes.eigenmodes(operator, H, DT, count)


def test_shared_physical_points_exclude_incomplete_cubes(modes: ModuleType) -> None:
    def fields(h: float) -> Any:
        axes = tuple(np.arange(start, start + 2 + h, h) for start in (-1, 2, 3))
        x, y, z = np.meshgrid(*axes, indexing="ij")
        return modes.ModeFields(axes, np.stack([x * y * z, x + y * z], axis=-1))

    coarse, fine = fields(1.0), fields(0.5)
    # The first cube center lies exactly on a fine node. Its zero-weight lower
    # corner must still be regular. Remove the last coarse cube separately.
    fine.values[0, 0, 0] = np.nan
    coarse.values[-1, -1, -1] = np.nan
    points, samples = modes.common_samples([coarse, fine])
    centers = np.indices((2, 2, 2)).reshape(3, -1).T + [-0.5, 2.5, 3.5]
    np.testing.assert_array_equal(points, centers[1:-1])
    x, y, z = points.T
    np.testing.assert_allclose(samples[0], np.column_stack([x * y * z, x + y * z]))
    assert samples.shape == (2, 6, 2)
    np.testing.assert_allclose(samples[0], samples[1])
    with pytest.raises(ValueError, match="eight"):
        modes.participation(fine, None, None, np.array([[-0.5, 2.5, 3.5], [0.5, 3.5, 4.5]]))
    for point in ([2, 3, 4], [0, np.nan, 4], [0, 3]):
        with pytest.raises(ValueError):
            coarse.sample(np.array([point]))
    fine.values[:] = np.nan
    with pytest.raises(ValueError, match="common"):
        modes.common_samples([coarse, fine])


def test_longitudinal_scores_ignore_sign_and_scale_in_reordered_modes(modes: ModuleType) -> None:
    # Rigid-box cosines have equal norms and are orthogonal at the cell centers.
    phase = np.pi * (np.arange(8) + 0.5) / 8
    a, b, c, d = np.cos(np.outer([1, 2, 3, 4], phase))
    reference = np.column_stack([a, b])
    fields = np.column_stack([-2 * c, -3 * b, 3 * a + 4 * d, 5 * a])
    expected = np.array([[0, 0, 9 / 25, 1], [0, 1, 0, 0]])
    np.testing.assert_allclose(modes.modal_assurance(reference, fields), expected, atol=1e-14)
    np.testing.assert_allclose(modes.modal_assurance(fields, reference), expected.T, atol=1e-14)


def test_modal_assurance_requires_independent_shapes_on_shared_samples(modes: ModuleType) -> None:
    x = np.eye(6, 2)
    for invalid in (x[:-1], x[:, 0], x[:, :0], x[:, [0, 0]], x * np.nan, x * 1j):
        with pytest.raises(ValueError):
            modes.modal_assurance(x, invalid)
        with pytest.raises(ValueError):
            modes.modal_assurance(invalid, x)


def test_mpv_comparison_rejects_swapped_scenes_and_shifted_origin(modes: ModuleType) -> None:
    length = modes.load_cabin_spec(modes.MPV).envelope.cabin_length
    tags = ["dashboard_trim", "seat_fabric"]
    modes.check_state("seats", tags, (0, length))
    for state in ("occupied", "fixed_trim"):
        with pytest.raises(ValueError, match="tags"):
            modes.check_state(state, tags, (0, length))
    with pytest.raises(ValueError, match="longitudinal"):
        modes.check_state("seats", tags, (0.1, length + 0.1))


def test_seat_removal_tracks_a_reordered_longitudinal_mode(
    modes: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # One line of eight cube centers. Linear interpolation scales each cosine uniformly.
    x = np.linspace(0, modes.load_cabin_spec(modes.MPV).envelope.cabin_length, 9)
    axes = (x, np.arange(2), np.arange(2))
    waves = np.cos(np.outer(np.pi * x / x[-1], [1, 2, 3, 4]))
    values = np.broadcast_to(waves[:, None, None, :], (9, 2, 2, 4))
    scenes = {
        "fixed_trim": modes.ModeFields(axes, values),
        "seats": modes.ModeFields(axes, values[..., [0, 2, 3, 1]]),
    }

    def prepare(path: Path, ppw: int, *, modes: slice) -> SimpleNamespace:
        assert range(12)[modes] == range(4)
        return SimpleNamespace(hz=np.arange(1, 5) * ppw, modes=scenes[path.stem])

    monkeypatch.setattr(modes, "prepare", prepare)
    report = modes.seat_removal(tmp_path)
    assert "| fixed_trim | 12 | 1 | 12.000 | 1.00000 | 0.00000 |" in report
    assert "| fixed_trim | 12 | 2 | 24.000 | 0.00000 | 1.00000 |" in report
    assert "| seats | 12 | 4 | 48.000 | 0.00000 | 1.00000 |" in report
    assert "| 12 | 2 | 0.00000 | 0.00000 | 0.00000 | 1.00000 |" in report


def test_rotations_and_swaps_preserve_the_subspace_and_pair_sum(modes: ModuleType) -> None:
    x = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
    for rotation in (np.array([[0.0, 1.0], [-1.0, 0.0]]), np.array([[0.6, -0.8], [0.8, 0.6]])):
        y = x @ rotation
        mac, cosines = modes.overlap(x, y)
        np.testing.assert_allclose(mac, rotation**2, atol=1e-14)
        np.testing.assert_allclose(cosines, [1, 1], atol=1e-14)
        assert not np.allclose(x[0] * x[1], y[0] * y[1])
        np.testing.assert_allclose(y @ y.T, x @ x.T, atol=1e-14)
    different = np.column_stack([x[:, 1], [1, -1, -1, 1]])
    np.testing.assert_allclose(modes.overlap(x, different)[1], [1, 0], atol=1e-14)
    for invalid in (x[:2], x * np.nan, x * [0, 1], x[:, 0], x * 1j):
        with pytest.raises(ValueError):
            modes.overlap(x, invalid)


def test_both_endpoint_roles_are_checked(
    modes: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    axes = (np.arange(4), np.arange(2), np.arange(2))
    x, y, z = np.meshgrid(*axes, indexing="ij")
    pair = modes.ModeFields(axes, np.stack([x - 1, y + 2 * z], axis=-1))
    points = np.array([[0.5, 0.5, 0.5], [2.5, 0.5, 0.5]])
    ids = np.arange(16).reshape(2, 8)
    damage = False

    def prepare(
        grid: Any, scene: Any, source: np.ndarray, receivers: np.ndarray, *, fcc: bool
    ) -> SimpleNamespace:
        reverse = int(source[0] > 1)
        assert not fcc and np.array_equal(receivers, points[[1 - reverse]])
        return SimpleNamespace(
            in_ixyz=ids[reverse],
            in_alpha=np.full(8, 1 / 8),
            out_ixyz=ids[[1 - reverse]],
            out_alpha=np.full((1, 8), -1 / 8 if reverse and damage else 1 / 8),
        )

    monkeypatch.setattr(modes.cpu, "prepare_points", prepare)
    values = modes.participation(pair, None, None, points)
    np.testing.assert_allclose(values, [[-0.5, 1.5], [1.5, 1.5]])
    np.testing.assert_allclose(values.prod(axis=0), [-0.75, 2.25])
    damage = True
    with pytest.raises(ValueError, match="disagree"):
        modes.participation(pair, None, None, points)
