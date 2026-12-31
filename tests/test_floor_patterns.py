"""Offline point and image controls for the rigid-floor pattern experiment."""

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


@pytest.mark.parametrize("floor", [False, True])
@pytest.mark.parametrize(
    ("ppw", "direct", "image"),
    [
        (8, (1.353157, 0.341520), (0.151288, 0.077910)),
        (10, (0.783095, 0.197956), (0.098975, 0.050613)),
        (12, (0.516926, 0.130787), (0.069558, 0.035436)),
        (None, None, None),
    ],
)
def test_paired_spherical_pulses(
    monkeypatch: pytest.MonkeyPatch,
    floor: bool,
    ppw: int | None,
    direct: tuple[float, float] | None,
    image: tuple[float, float] | None,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _floor_patterns import compare_pair

    # Generate each scalar pressure from its own path length, independent of
    # the derivative formulas. For a floor bounce mirror the moving microphone.
    source = np.array([0, 0, 0.12])
    receivers = np.array([[0, 0, 0.21], [0.16, 0, 0.13]])
    h = 343.2 / (2000 * ppw) if ppw else 0.0001
    offsets = h * np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    )
    points = receivers[:, None] + offsets
    if floor:
        points[..., 2] *= -1
    distance = np.linalg.norm(points[:, None] - (source + offsets)[:, None], axis=-1, keepdims=True)
    t = np.arange(140) / 40_000

    def pulse(time: np.ndarray) -> np.ndarray:
        return np.where(time < 0.002, np.exp(-0.5 * ((time - 0.001) / 0.0001) ** 2), 0)

    drive = pulse(t)
    records = pulse(t - distance / 343.2) / (4 * np.pi * distance)
    dipole, cardioid, tail = compare_pair(t, drive, records, source, receivers, h, floor=floor)
    assert tail == 0
    if ppw:
        # Error from finite differencing alone at the actual grid spacing.
        assert (dipole, cardioid) == pytest.approx(image if floor else direct, abs=1e-6)
        return
    assert dipole < 4e-5 and cardioid < 1e-5
    # A single late corner perturbs only the mixed derivative.
    records[0, 1, 1, -1] += 5e-7
    with pytest.raises(ValueError, match="paired pattern"):
        compare_pair(t, drive, records, source, receivers, h, floor=floor)
