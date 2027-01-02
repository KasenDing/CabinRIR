"""Check the reduced plane calculation against explicit Cartesian updates."""

import runpy
from itertools import product
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/_rigid_plane.py"
records = runpy.run_path(str(SCRIPT))["records"]
H = 0.01716
ORIGIN = np.array([0.41, -0.23, 0.16])
SOURCE = ORIGIN + H * np.array([0.3, 0.4, 3.2])
RECEIVER = ORIGIN + H * np.array([2.7, -1.8, 5.8])
POINT = ORIGIN + H * np.array([0.0, 0.0, 0.13])
UP = np.array([0.0, 0.0, 1.0])


def direct(receiver: np.ndarray, drive: np.ndarray, normal: np.ndarray | None) -> np.ndarray:
    # Even the shortest route across an outer face takes more than 23 steps.
    shape = (35, 35, 35)
    center = np.array(shape) // 2

    def stencil(point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        local = (point - ORIGIN) / H + center
        offsets = np.array(list(product((0, 1), repeat=3)))
        base = np.floor(local).astype(int)
        fraction = local - base
        weights = np.prod(np.where(offsets, fraction, 1 - fraction), axis=1)
        return np.ravel_multi_index((base + offsets).T, shape), weights

    src, sw = stencil(SOURCE)
    recv, rw = stencil(receiver)
    air = np.ones(shape, dtype=bool)
    if normal is not None:
        xyz = ORIGIN + H * (np.moveaxis(np.indices(shape), 0, -1) - center)
        air = (xyz - POINT) @ normal > 0
    links = [
        (axis, sign, air == np.roll(air, sign, axis)) for axis, sign in product(range(3), (-1, 1))
    ]
    c2 = 0.999**2 / 3
    u, old = np.zeros(shape), np.zeros(shape)
    output = np.empty_like(drive)
    for k, value in enumerate(drive):
        output[k] = rw @ u.ravel()[recv]
        lap = np.zeros_like(u)
        for axis, sign, keep in links:
            lap += keep * (np.roll(u, sign, axis) - u)
        old, u = u, 2 * u - old + c2 * lap
        u.ravel()[src] += c2 / H * value * sw
    return output


@pytest.mark.parametrize(
    ("normal", "pulse"),
    [(np.array([0, 0.6, 0.8]), [1.0]), (np.array([-0.8, 0, 0.6]), [0.4, -0.2, 0.7])],
)
def test_full_records_and_reciprocity(normal: np.ndarray, pulse: list[float]) -> None:
    drive = np.zeros(23)
    drive[: len(pulse)] = pulse
    expected = np.stack([direct(RECEIVER, drive, n) for n in (None, normal)])
    assert np.linalg.norm(expected[1] - expected[0]) > 0.01
    for s, r in ((SOURCE, RECEIVER), (RECEIVER, SOURCE)):
        actual = records(s, r, ORIGIN, H, POINT, normal, drive)
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)


def test_half_cell_floor_reflects_the_whole_interpolation_stencil() -> None:
    floor = ORIGIN + 0.5 * H * UP
    image = RECEIVER - 2 * (RECEIVER - floor).dot(UP) * UP
    drive = np.zeros(23)
    drive[0] = 1
    air, wall = records(SOURCE, RECEIVER, ORIGIN, H, floor, UP, drive)
    np.testing.assert_allclose(wall - air, direct(image, drive, None), atol=1e-13, rtol=0)


def test_invalid_or_ambiguous_plane_and_unexcited_run() -> None:
    pulse = np.eye(1, 23)[0]
    for point, normal in (
        (ORIGIN, UP),  # passes through grid nodes
        (POINT, 2 * UP),
        (POINT, np.ones(3) / np.sqrt(3)),
        (ORIGIN + 3.1 * H * UP, UP),  # one source face behind the plane
    ):
        with pytest.raises(ValueError):
            records(SOURCE, RECEIVER, ORIGIN, H, point, normal, pulse)
    with pytest.raises(ValueError):
        records(SOURCE, RECEIVER, ORIGIN, H, POINT, UP, np.zeros_like(pulse))


def test_spectrum_uses_the_drive_clock_and_checks_late_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from archive.check_plane_returns import C0, DIP, OVERLAP_HZ, pulse, spectrum_ratio

    rate = 40000
    t = np.arange(720) / rate
    drive = pulse(t)
    distance = C0 * 40 / rate
    pressure = np.roll(drive, 40) / (4 * np.pi * distance)
    coupling = np.ones_like(OVERLAP_HZ)
    ratio, change, phase = spectrum_ratio(t, drive, pressure, distance, coupling)
    np.testing.assert_allclose(ratio, 1, rtol=0, atol=1e-13)
    assert change == 0
    np.testing.assert_allclose(phase, 0, atol=1e-13)

    # A negative copy starts at 15 ms and fits inside the 18 ms record.
    pressure -= 0.1 * np.roll(pressure, 560)
    ratio, change, phase = spectrum_ratio(t, drive, pressure, distance, coupling)
    expected = 1 - 0.1 * np.exp(-2j * np.pi * OVERLAP_HZ * 560 / rate)
    np.testing.assert_allclose(ratio, expected, rtol=0, atol=1e-13)
    assert change >= 0.1 - 1e-13
    cuts = np.arange(560, len(t) + 1)
    kernel = np.exp(-2j * np.pi * OVERLAP_HZ[DIP] * t)
    ref = (np.roll(drive, 40) @ kernel) / (4 * np.pi * distance)
    angles = [np.angle(pressure[:k] @ kernel[:k] / ref) for k in cuts]
    np.testing.assert_allclose(phase, [min(angles), max(angles)], atol=1e-13, rtol=0)
    with pytest.raises(ValueError, match="capture length"):
        spectrum_ratio(t[:560], drive[:560], pressure[:560], distance, coupling)


def test_free_leg_can_use_any_invariant_axis() -> None:
    free_record = runpy.run_path(str(SCRIPT))["free_record"]
    x = np.zeros(23)
    x[:2] = [0.4, 0.6]
    expected = direct(RECEIVER, x, None)
    for axis in range(3):
        s, r, origin = (np.roll(p, axis) for p in (SOURCE, RECEIVER, ORIGIN))
        for a, b in ((s, r), (r, s)):
            np.testing.assert_allclose(
                free_record(a, b, origin, H, x), expected, rtol=0, atol=1e-13
            )


def test_ray_velocity_and_phase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from archive.check_plane_returns import C0, COURANT, OVERLAP_HZ, propagation_phase, ray_step
    from check_wave_grid import FREQUENCIES_HZ, wave_vectors

    for ppw in (10, 12):
        h = C0 / (2000 * ppw)
        kh = 2 * np.pi * FREQUENCIES_HZ * h / C0
        for d, k in zip(np.tri(3), wave_vectors(ppw, fcc=False), strict=True):
            q = ray_step(d / np.linalg.norm(d), kh)
            np.testing.assert_allclose(q, h * k, rtol=0, atol=2e-15)

    # The group direction for a general ray follows sin(q), not q.
    d = np.array([-2, 3, -6]) / 7
    kh = 2 * np.pi * OVERLAP_HZ * H / C0
    q = ray_step(d, kh)
    assert np.max(abs(np.cross(q, d))) > 1e-3
    np.testing.assert_allclose(np.cross(np.sin(q), d), 0, rtol=0, atol=1e-15)
    symbol = 2 + 2 * COURANT**2 * np.sum(np.cos(q) - 1, axis=1)
    np.testing.assert_allclose(symbol, 2 * np.cos(COURANT * kh), rtol=0, atol=1e-15)
    lag = propagation_phase(d, H)
    assert np.all(lag < 0)
    np.testing.assert_allclose(propagation_phase(-2 * d, H), 2 * lag, rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="branch"):
        ray_step(UP, np.array([1.9]))
    with pytest.raises(ValueError, match="unit ray"):
        ray_step(2 * d, kh)
    with pytest.raises(ValueError, match="distance"):
        propagation_phase(np.zeros(3), H)


def test_signed_phase_report_checks_the_entire_band(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from archive.check_plane_returns import DIP, OVERLAP_HZ, phase_row

    prediction = np.full_like(OVERLAP_HZ, -0.25, dtype=float)
    ratio = np.exp(1j * (prediction + 0.02))
    ratio[DIP] = np.exp(-0.26j)
    limits = (-0.28, -0.24)
    row = phase_row(10, "test", "return", prediction, ratio, limits)
    assert row.endswith("| -0.2500 | -0.2600 | -0.0100 | -0.0300 to +0.0100 | 0.0200 |")
    ratio[0] = 0
    with pytest.raises(ValueError, match="overlap band"):
        phase_row(10, "test", "return", prediction, ratio, limits)
