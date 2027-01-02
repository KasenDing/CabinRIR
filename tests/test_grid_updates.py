"""Offline probes of receiver ordering and the two interior updates."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
import numpy as np

IDS = np.array([[19, 5, 11, 2, 13, 23, 7, 3], [8, 17, 6, 18, 4, 16, 12, 9]])


@pytest.fixture
def updates(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import check_grid_updates

    return check_grid_updates


class Engine:
    def __init__(self) -> None:
        self.u1 = np.ones((3, 3, 3))
        self.u_out = np.zeros((16, 18))
        self.out_ixyz = np.sort(IDS.ravel())
        self.out_reorder = np.searchsorted(self.out_ixyz, IDS.ravel())
        self.out_alpha = np.arange(1.0, 17).reshape(2, 8)
        self.out_alpha /= self.out_alpha.sum(axis=1, keepdims=True)
        self.leak = False

    def run_steps(self, step: int, count: int) -> None:
        assert count == 1 and step >= 2
        self.u_out[:, step] = self.u1.flat[self.out_ixyz]
        if self.leak:
            self.u_out[self.out_reorder[8], step] += self.u1.flat[IDS[0, 0]]
        self.u1.fill(-1)  # Each new probe must discard the previous field.


def test_samples_every_physical_corner_before_updating(updates: ModuleType) -> None:
    eng = Engine()
    expected = eng.out_alpha.copy()
    np.testing.assert_array_equal(updates.sample_corners(eng, IDS.copy()), expected)
    np.testing.assert_array_equal(eng.u_out[eng.out_reorder, 2:], np.eye(16))


@pytest.mark.parametrize("fault", ["swap", "skip", "overlap", "crosstalk"])
def test_rejects_corrupt_corner_probes(updates: ModuleType, fault: str) -> None:
    eng = Engine()
    ids = IDS.copy()
    if fault == "swap":
        eng.out_reorder[[9, 14]] = eng.out_reorder[[14, 9]]
    elif fault == "skip":
        eng.out_reorder[6] = eng.out_reorder[5]
    elif fault == "overlap":
        ids[1, 7] = ids[0, 7]
    else:
        eng.leak = True  # Intended response stays correct, but leaks into the other row.
    with pytest.raises(ValueError):
        updates.sample_corners(eng, ids)


def test_update_checks_complex_injection_and_each_frequency(updates: ModuleType) -> None:
    verify = updates.verify_update
    dt = 0.999 / 16000
    scale = 0.999**2 / (2 * 343.2 / 16000)
    gain = np.full((3, 49), 0.85 + 0.025j)
    first = gain * scale
    target = 2 * np.cos(2 * np.pi * np.linspace(1200, 1800, 49) * dt)
    second = first * target
    second[2, -1] += 1e-14j * first[2, -1]
    error = verify(first, second, gain, scale, dt)
    assert error == pytest.approx(np.max(abs(second / first - target)), abs=1e-16)
    with pytest.raises(ValueError):  # Both updates have the right ratio and wrong source phase.
        verify(first.conj(), second.conj(), gain, scale, dt)
    for bad in (np.nan, 1j):
        corrupted = second.copy()
        corrupted[1, 17] *= bad
        with pytest.raises(ValueError):
            verify(first, corrupted, gain, scale, dt)
    first[0, 0] = second[0, 0] = gain[0, 0] = 0
    with pytest.raises(ValueError):
        verify(first, second, gain, scale, dt)
