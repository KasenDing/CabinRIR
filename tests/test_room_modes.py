"""Independent checks of the rigid cavity fixture and modal frequency inference."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("numpy")
import numpy as np


@pytest.fixture
def modes(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import check_room_modes

    return check_room_modes


def test_six_half_cell_walls_and_no_holes(modes: ModuleType) -> None:
    cells = np.array([25, 17, 13])
    shape = cells + 8
    x, y, z = [
        start + 0.0858 * (np.arange(n) - 3.5)
        for start, n in zip([0, -0.7293, 0], shape, strict=True)
    ]
    grid = SimpleNamespace(Nxyz=shape, h=0.0858, xv=x, yv=y, zv=z)
    interior = np.zeros(shape, dtype=bool)
    interior[4:-4, 4:-4, 4:-4] = True
    neighbors = [np.roll(interior, s, axis=i) for i in range(3) for s in (-1, 1)]
    open_links = np.stack(neighbors, axis=-1) == interior[..., None]
    ids = np.flatnonzero(~open_links.all(axis=-1))
    scene = SimpleNamespace(
        bn_ixyz=ids,
        adj_bn=open_links.reshape(-1, 6)[ids],
        mat_bn=np.full(len(ids), -1),
        VV=np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]),
    )
    np.testing.assert_array_equal(modes.check_walls(grid, scene), cells)
    grid.zv[-4] += 0.001
    with pytest.raises(ValueError, match="half-cell"):
        modes.check_walls(grid, scene)
    grid.zv[-4] -= 0.001

    # Remove both nodes of a central through-wall link. The remaining reverse
    # links are consistent, so only the complete surface check detects the hole.
    hole = np.ravel_multi_index(([3, 4], [8, 8], [8, 8]), shape)
    keep = ~np.isin(ids, hole)
    scene.bn_ixyz, scene.adj_bn, scene.mat_bn = ids[keep], scene.adj_bn[keep], scene.mat_bn[keep]
    with pytest.raises(ValueError, match="wall links"):
        modes.check_walls(grid, scene)


@pytest.mark.parametrize("factor", [1, 2])
def test_cartesian_update_and_orthogonality(modes: ModuleType, factor: int) -> None:
    cells = factor * np.array([25, 17, 13])
    fields = modes.basis(cells)
    np.testing.assert_allclose(fields @ fields.T, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(fields.sum(axis=1), 0, atol=1e-12)

    # Apply the six-neighbor Laplacian directly with one mirrored cell on each face.
    field = fields.reshape(6, *cells)
    lap = np.zeros_like(field)
    for i in (1, 2, 3):
        pad = [(0, 0)] * 4
        pad[i] = (1, 1)
        lap += np.diff(np.pad(field, pad, mode="edge"), n=2, axis=i)
    eigenvalues = np.sum(lap.reshape(fields.shape) * fields, axis=1)
    np.testing.assert_allclose(lap.reshape(fields.shape), fields * eigenvalues[:, None], atol=1e-14)
    courant = 0.999 / np.sqrt(3)
    dt = courant / (4000 * factor)
    hz = np.arccos(1 + 0.5 * courant**2 * eigenvalues) / (2 * np.pi * dt)
    t = np.arange(200) * dt
    traces = np.cos(2 * np.pi * hz[:, None] * t + 0.3)
    traces[:, 0] = 0  # The initial forced update is outside the fit.
    measured, residual = modes.measure(traces, dt)
    assert residual < 1e-12
    both = np.stack([measured, hz])
    expected, mismatch = modes.check_frequencies(both, cells, courant, dt)
    assert mismatch < 1e-9
    np.testing.assert_allclose(modes.CONTINUUM_HZ[:3], 343.2 / (2 * modes.LENGTHS_M))
    assert np.all(expected < modes.CONTINUUM_HZ)
    both[1, 3] += 0.01
    with pytest.raises(ValueError, match="frequency"):
        modes.check_frequencies(both, cells, courant, dt)


def test_reject_silent_nonfinite_and_mixed_modes(modes: ModuleType) -> None:
    traces = np.cos(np.arange(1, 7)[:, None] * np.arange(100) * 0.05)
    for invalid in (0, np.nan, traces[2] + 0.01 * traces[3]):
        bad = traces.copy()
        bad[2] = invalid
        with pytest.raises(ValueError):
            modes.measure(bad, 0.001)


def test_lossless_requires_more_than_balance(modes: ModuleType) -> None:
    engine = SimpleNamespace(
        H_tot=np.array([0, 1.0, 2, 2, 2]), E_in=np.array([0, 1, 2, 2, 2, 2]), E_lost=np.zeros(6)
    )
    assert modes.check_lossless(engine) == 0
    engine.H_tot[-1] -= 0.25
    engine.E_lost[-2:] = 0.25
    with pytest.raises(ValueError, match="lossless"):
        modes.check_lossless(engine)


def test_pressure_trace_against_explicit_time_steps(modes: ModuleType) -> None:
    cells = np.array([6, 5, 4])
    points = np.array([[0.61, 1.73, 2.49], [4.21, 3.38, 0.93]])
    h, courant, count = 0.047, 0.57, 75
    # Evaluate each point's tent weights at every node, independently of the expansion.
    xyz = np.moveaxis(np.indices(cells), 0, -1) + 0.5
    src, mic = [np.maximum(1 - np.abs(xyz - p), 0).prod(axis=-1) for p in points]
    old, field = np.zeros(cells), np.zeros(cells)
    record = np.zeros(count)
    for n, drive in enumerate([1, -1] + [0] * (count - 2)):
        record[n] = np.sum(field * mic)
        lap = np.zeros_like(field)
        for axis in range(3):
            pad = [(0, 0)] * 3
            pad[axis] = (1, 1)
            lap += np.diff(np.pad(field, pad, mode="edge"), n=2, axis=axis)
        old, field = field, 2 * field - old + courant**2 * (lap + drive * src / h)

    full, mean, kept = modes.bipolar_response(cells, points, h, courant, count, 0.01)
    assert kept == 1 and mean[0] == 0
    np.testing.assert_allclose(mean[1:], courant**2 / (h * cells.prod()))
    reverse, all_modes, kept = modes.bipolar_response(cells, points[::-1], h, courant, count, np.pi)
    assert kept == cells.prod()
    for trace in (full, reverse, all_modes):
        assert modes.check_trace(record, trace) < 1e-12
    for corrupt in (np.roll(record, 1), record * 1.01, record * np.nan, record[1:]):
        with pytest.raises(ValueError):
            modes.check_trace(full, corrupt)
    with pytest.raises(ValueError, match="nonzero"):
        modes.check_trace(record * 0, record)


def test_window_error_preserves_phase_and_excludes_end_point(modes: ModuleType) -> None:
    full, delayed = np.eye(40)[[0, 15]]
    assert modes.window_error(full, delayed, 0.001, 0.015) == pytest.approx(1)
    f = np.arange(40, 401, 10)
    expected = np.sqrt(np.mean(4 * np.sin(np.pi * f * 0.015) ** 2))
    assert modes.window_error(full, delayed, 0.001, 0.030) == pytest.approx(expected)
    for dt, duration in [(0.002, 0.030), (0.001, 0.05), (0.001, 0.0)]:
        with pytest.raises(ValueError):
            modes.window_error(full, delayed, dt, duration)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("cells", np.array([3, 1, 4])),
        ("points_cells", np.ones((2, 2))),
        ("points_cells", np.full((2, 3), 0.49)),
        ("points_cells", np.full((2, 3), np.nan)),
        ("h", 0.0),
        ("courant", 0.58),
        ("samples", 2),
        ("cutoff_rad", np.inf),
    ],
)
def test_invalid_pressure_reference(modes: ModuleType, key: str, bad: object) -> None:
    args = dict(
        cells=np.array([3, 4, 5]),
        points_cells=np.ones((2, 3)),
        h=0.05,
        courant=0.57,
        samples=10,
        cutoff_rad=np.pi,
    )
    args[key] = bad
    with pytest.raises(ValueError):
        modes.bipolar_response(**args)
