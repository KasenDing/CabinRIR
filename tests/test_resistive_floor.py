"""Offline checks of pressure reflected by a locally reacting resistive plane."""

import runpy
from collections.abc import Callable
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

C = 343.2
SIGMA = 0.00016
# Native Cartesian clock at 10 points per wavelength and 2 kHz.
T = np.arange(0, 0.0035, 0.999 / (20_000 * np.sqrt(3)))


@pytest.fixture
def image_response(monkeypatch: pytest.MonkeyPatch) -> Callable:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / "_resistive_floor.py"))["image_response"]


def _gaussian(t: np.ndarray) -> np.ndarray:
    return np.where((t >= 0) & (t <= 12 * SIGMA), np.exp(-0.5 * (t / SIGMA - 6) ** 2), 0)


def _simpson(y: np.ndarray, step: float | np.ndarray) -> np.ndarray:
    return step / 3 * (y[0] + y[-1] + 4 * y[1::2].sum(axis=0) + 2 * y[2:-1:2].sum(axis=0))


def _image(distance: float) -> np.ndarray:
    return _gaussian(T - distance / C) / (_gaussian(T).sum() * 4 * np.pi * distance)


def test_rigid_pressure_image_at_fractional_delay(image_response: Callable) -> None:
    distance = np.hypot(0.16, 0.25)
    finite, plane = image_response(T, 0.16, 0.25, 0)
    for samples in (finite, plane):
        np.testing.assert_allclose(samples, _image(distance), rtol=1e-12, atol=1e-16)


@pytest.mark.parametrize(
    "horizontal, height, beta", [(0, 0.33, 1), (0, 0.33, 0.5), (0.16, 0.25, 1)]
)
def test_tail_by_composite_simpson(
    image_response: Callable, horizontal: float, height: float, beta: float
) -> None:
    distance = np.hypot(horizontal, height)
    finite, plane = image_response(T, horizontal, height, beta)
    # At unit admittance the image term cancels at normal incidence only.
    expected_plane = (height - beta * distance) / (height + beta * distance) * _image(distance)
    np.testing.assert_allclose(plane, expected_plane, atol=1e-15)
    assert not finite[T < distance / C].any()

    # At normal incidence or beta=1 the kernel reduces to an inverse square.
    # Integrate over emission time, keeping the original sampled pulse normalization.
    stop = np.clip(T - distance / C, 0, 12 * SIGMA)
    s = np.linspace(0, stop, 2049)
    y = _gaussian(s) / (C * (T - s) + beta * height) ** 2
    integral = _simpson(y, stop / 2048)
    tail = beta * C * integral / (2 * np.pi * _gaussian(T).sum())
    np.testing.assert_allclose(finite, expected_plane + tail, rtol=1e-9, atol=1e-13)
    assert finite[-1] > 0 and plane[-1] == 0


def test_oblique_plane_angle_and_quadrature_convergence(image_response: Callable) -> None:
    # A 3:4:5 triangle gives cos(theta) = 4/5 and pressure ratio 1/3 at beta=0.4.
    finite, plane = image_response(T, 0.18, 0.24, 0.4)
    np.testing.assert_allclose(plane, _image(0.30) / 3, atol=1e-15)
    assert np.linalg.norm(finite - plane) > 0.01 * np.linalg.norm(plane)
    refined, _ = image_response(T, 0.18, 0.24, 0.4, order=96)
    np.testing.assert_allclose(finite, refined, rtol=1e-10, atol=1e-14)


def test_oblique_resistive_tail_against_image_line(image_response: Callable) -> None:
    # Integrate over the *vertical* displacement u of virtual sources. At
    # oblique incidence the Jacobian differs from the one for total delay.
    a, h, beta = 0.16, 0.25, 0.5
    finite, plane = image_response(T, a, h, beta)
    u = np.linspace(0, C * T[-1], 8193)
    r = np.hypot(a, h + u)
    kernel = (1 + beta * (h + u) / r) / (h + u + beta * r) ** 2
    emitted = T[:, None] - (r + beta * u) / C
    values = _gaussian(emitted) * kernel
    integral = _simpson(values.T, u[1])
    expected = beta * integral / (2 * np.pi * _gaussian(T).sum())
    np.testing.assert_allclose(finite - plane, expected, rtol=0, atol=1e-11)


def test_same_window_for_all_three_transfers(monkeypatch: pytest.MonkeyPatch) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import _resistive_floor as floor

    source = np.array([0.0, 0.0, 0.12])
    receivers = np.array([[0.0, 0.0, 0.21], [0.16, 0.0, 0.13]])
    exact, plane = np.stack(
        [floor.image_response(T, a, h + 0.12, 0.5) for a, _, h in receivers], axis=1
    )
    observed = exact.copy()
    observed[0, -1] += 0.0001
    observed[1] = plane[1]
    wave, ray, tail = floor.errors(T, source, receivers, observed).T
    assert wave[0] == pytest.approx(tail[0])
    assert wave[1] == pytest.approx(ray[1])
    assert np.all(ray > 0.1) and wave[0] < 0.01
