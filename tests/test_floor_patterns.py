"""Offline axial point and image controls for the rigid-floor pattern experiment."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np


@pytest.mark.parametrize(
    ("endpoint", "steps", "bearing"),
    [("source", 11, 1), ("receiver", 11, -1), ("source", 39, -1), ("receiver", 39, -1)],
)
def test_integer_delay_spherical_wave(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, steps: int, bearing: int
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _floor_patterns import compare

    # Heights 14 and 25 sample distances give 11 direct and 39 via the floor.
    t = np.arange(140) / 40_000
    drive = np.zeros_like(t)
    drive[2:4] = 0.75, 0.25
    dx = 343.2 * t[1]
    h, r = 2 * dx, steps * dx
    vectors = np.array([[0, 0, bearing * r]])
    # Only +/-Z probes enter the pattern. Their delays include the distance change.
    delays = np.array([steps] * 5 + [steps - 2 * bearing, steps + 2 * bearing])
    records = np.array([np.roll(drive, n) / (4 * np.pi * n * dx) for n in delays])[None]
    errors, rear, change = compare(t, drive, records, vectors, h, endpoint)

    k = 2 * np.pi * np.arange(400, 1801, 12.5) / 343.2
    near = np.exp(1j * k * h) * r / (r - h)
    far = np.exp(-1j * k * h) * r / (r + h)
    centered = (near - far) / (2j * k * h)
    error = np.max(abs(centered - (1 + 1 / (1j * k * r))))
    np.testing.assert_allclose(errors, [error, 0.5 * error, 0], atol=1e-13, rtol=0)
    assert rear == pytest.approx(abs(1 - centered[0]) / 2, abs=1e-13)
    assert change == 0

    with pytest.raises(ValueError, match="pattern"):
        compare(t, drive, records, -vectors, h, endpoint)
    records[0, 0, -1] += 0.01
    with pytest.raises(ValueError, match="pattern"):
        compare(t, drive, records, vectors, h, endpoint)
