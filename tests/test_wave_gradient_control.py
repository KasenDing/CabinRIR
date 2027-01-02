"""Offline spherical-wave checks for the native pressure-gradient diagnostic."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


def test_signed_near_field_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from archive.check_wave_gradients import compare

    # 20² + 99² = 101² makes every propagation delay an integer sample.
    # The receiver is on negative Y, so +Y is the nearer probe.
    t = np.arange(1400) / 400_000
    drive = np.zeros_like(t)
    drive[19:21] = [0.75, 0.25]
    dx = 343.2 / 400_000
    r, h = 99 * dx, 20 * dx
    vectors = np.array([[0, -r, 0]])
    delays = (99, 101, 101, 79, 119, 101, 101)
    pressure = np.stack([np.roll(drive, n) / (4 * np.pi * n * dx) for n in delays])
    error, stencil, transverse, tail = compare(t, drive, pressure, vectors, h)
    # Divide by the radial point derivative before taking the complex error.
    k = 2 * np.pi * np.linspace(400, 1800, 113) / 343.2
    far = np.exp(-1j * k * h) * r / (r + h)
    near = np.exp(1j * k * h) * r / (r - h)
    expected = abs((near - far) / (2 * h * (1 / r + 1j * k)) - 1).max()
    assert error == pytest.approx(expected, abs=1e-12)
    assert stencil == pytest.approx(expected, abs=1e-12)
    assert transverse == tail == 0

    swapped = pressure.copy()
    swapped[[3, 4]] = swapped[[4, 3]]
    cross = pressure.copy()
    cross[1] += 0.02 * pressure[0]
    late = pressure.copy()
    late[3, -1] = 1e-4
    for bad in (swapped, cross, late):
        with pytest.raises(ValueError, match="gradient"):
            compare(t, drive, bad, vectors, h)
    with pytest.raises(ValueError, match="seven"):
        compare(t, drive, pressure[:-1], vectors, h)
