"""Check the driven-mode diagnostic with a cell-centered Neumann box."""

from math import prod
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

SHAPE = (9, 7, 5)
CELLS = prod(SHAPE)
H = 0.10
COURANT = 0.53
DT = COURANT * H / 343.2


@pytest.fixture
def modes(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _driven_modes

    return _driven_modes


def _box(reverse: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz = np.indices(SHAPE).reshape(3, -1).T + 0.5
    points = np.array([[1.3, 1.8, 1.6], [6.3, 4.2, 3.1]])
    if reverse:
        points = points[::-1]
    src, mic = [np.maximum(1 - abs(xyz - p), 0).prod(axis=1) for p in points]

    # Nonconstant modes 7, 8, 9 of this box. Each nonzero order doubles
    # the mean-square normalization factor in the point product.
    orders = np.array([[0, 1, 1], [2, 1, 0], [1, 1, 1]])
    angles = np.pi * orders / SHAPE
    eigenvalues = 2 * (1 - np.cos(angles)).sum(axis=1)
    hz = np.arccos(1 - COURANT**2 * eigenvalues / 2) / (2 * np.pi * DT)
    waves = np.cos(angles[:, None] * xyz).prod(axis=2)
    coupling = (waves @ src) * (waves @ mic) * np.array([4, 4, 8])
    basis = waves / np.linalg.norm(waves, axis=1, keepdims=True)

    # Step every cell, imposing zero flux at the outer faces. Project the
    # field before each update with an orthonormal basis, then read the mic.
    old, field = np.zeros(SHAPE), np.zeros(SHAPE)
    traces = np.empty((3, 96))
    readout = basis @ mic
    for n, drive in enumerate([1, -1] + [0] * (traces.shape[1] - 2)):
        traces[:, n] = (basis @ field.ravel()) * readout
        lap = np.zeros_like(field)
        for axis in range(3):
            flux = np.diff(field.swapaxes(0, axis), axis=0)
            view = lap.swapaxes(0, axis)
            view[:-1] += flux
            view[1:] -= flux
        old, field = field, 2 * field - old + COURANT**2 * (lap + drive * src.reshape(SHAPE) / H)
    return traces, hz, coupling


def test_bipolar_drive_and_reciprocal_projections(modes: ModuleType) -> None:
    forward, hz, coupling = _box()
    reverse, _, _ = _box(reverse=True)
    np.testing.assert_allclose(forward, reverse, atol=1e-14, rtol=0)
    assert coupling[2] < 0 < min(coupling[:2])
    for traces in (forward, reverse):
        error, residual, relative = modes.check_projection(traces, hz, coupling, DT, H, CELLS)
        assert 0 <= error < 1e-8
        assert 0 <= residual < 1e-10
        assert 0 <= relative < 1e-10


def test_reject_corrupt_projection(modes: ModuleType) -> None:
    traces, hz, coupling = _box()
    for row in (
        1.02 * traces[0],
        np.roll(traces[0], 1),
        np.r_[traces[0, 1], traces[0, 1:]],  # The recurrence omits the initial sample.
        traces[0] + 0.01 * traces[1],
        np.zeros_like(traces[0]),
        np.full_like(traces[0], np.nan),
    ):
        bad = traces.copy()
        bad[0] = row
        with pytest.raises(ValueError):
            modes.check_projection(bad, hz, coupling, DT, H, CELLS)


def test_reject_wrong_reference(modes: ModuleType) -> None:
    traces, hz, coupling = _box()
    for ref in (
        (hz[:2], coupling, DT, H, CELLS),
        (hz + 0.01, coupling, DT, H, CELLS),
        (hz, np.zeros(3), DT, H, CELLS),
        (hz, abs(coupling), DT, H, CELLS),
        (hz, coupling, 1.01 * DT, H, CELLS),
        (hz, coupling, DT, H, CELLS + 1),
    ):
        with pytest.raises(ValueError):
            modes.check_projection(traces, *ref)


def test_native_peak_grid_and_window_end(modes: ModuleType) -> None:
    signal = np.zeros(85)
    signal[0] = 1
    # An echo exactly at 60 ms has a maximum at 150 Hz (its ninth period).
    signal[60] = 0.5
    assert modes.peak_list(signal, 0.001, 60) == "none"
    assert modes.peak_list(signal, 0.001, 85) == "150.00"
    with pytest.raises(ValueError):
        modes.peak_list(signal[:-1], 0.001, 85)
