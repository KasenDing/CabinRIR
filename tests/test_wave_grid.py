"""Plane-wave checks of the interior stencil and point interpolation without PFFDTD."""

import runpy
from itertools import product
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_wave_grid.py"))
wave_vectors = SCRIPT["wave_vectors"]
coupling = SCRIPT["coupling"]


@pytest.mark.parametrize("ppw", [8, 10, 12])
@pytest.mark.parametrize("fcc", [False, True])
def test_plane_wave_satisfies_interior_update(ppw: int, fcc: bool) -> None:
    f = SCRIPT["FREQUENCIES_HZ"]
    assert f.dtype == np.float64
    np.testing.assert_array_equal(f, np.linspace(1200, 1800, 49))
    k = wave_vectors(ppw, fcc=fcc)
    assert k.shape == (3, 49, 3)
    h = 343.2 / (2000 * ppw)
    assert np.all(k[..., 0] > 0) and np.all(np.linalg.norm(k, axis=-1) * h < np.pi / 2)
    directions = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]])
    np.testing.assert_allclose(k, k[..., :1] * directions[:, None, :], rtol=0, atol=1e-13)

    # Evaluate the field at the six axial or twelve face-diagonal neighbors in meters.
    steps = np.array(list(product((-1, 0, 1), repeat=3)))
    neighbors = h * steps[np.sum(steps**2, axis=1) == (2 if fcc else 1)]
    courant = 0.999 if fcc else 0.999 / np.sqrt(3)
    dt = h * courant / 343.2
    differences = np.exp(1j * (k @ neighbors.T)) - 1
    update = 2 + courant**2 * differences.sum(axis=-1) / (4 if fcc else 1)
    expected = 2 * np.cos(2 * np.pi * f * dt)
    np.testing.assert_allclose(update, np.broadcast_to(expected, update.shape), rtol=0, atol=1e-13)


@pytest.mark.parametrize("fcc", [False, True])
def test_point_coupling_level_phase_and_reciprocity(fcc: bool) -> None:
    k = wave_vectors(8, fcc=fcc)
    spacing = (2 if fcc else 1) * 343.2 / 16000
    node = np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(coupling(k, node, spacing), 1, rtol=0, atol=1e-14)
    half = k * spacing / 2
    midpoint = coupling(k, np.full(3, 0.5), spacing)
    np.testing.assert_allclose(midpoint, np.cos(half).prod(axis=-1), rtol=0, atol=1e-14)

    # Per-axis interpolation about the midpoint, then shift phase to the physical point.
    src = np.array([0.21, 0.63, 0.87])
    mic = np.array([0.79, 0.35, 0.16])
    a = 2 * src - 1
    expected = (np.cos(half) + 1j * a * np.sin(half)) * np.exp(-1j * a * half)
    gain = coupling(k, src, spacing)
    assert gain.shape == (3, 49) and np.iscomplexobj(gain)
    np.testing.assert_allclose(gain, expected.prod(axis=-1), rtol=0, atol=1e-14)
    forward = gain * coupling(k, mic, spacing).conj()
    reverse = coupling(-k, mic, spacing) * coupling(-k, src, spacing).conj()
    np.testing.assert_allclose(forward, reverse, rtol=0, atol=1e-14)


def test_invalid_grid_and_interpolation_inputs() -> None:
    for ppw, fcc in ((9, False), (8.0, True), (True, True), (10, 1), (12, "cartesian")):
        with pytest.raises(ValueError):
            wave_vectors(ppw, fcc=fcc)
    k = wave_vectors(8, fcc=False)
    for offset in ([0, 0], [0, -0.01, 0], [1.01, 0, 1], [0, 0, np.nan]):
        with pytest.raises(ValueError):
            coupling(k, np.array(offset), 0.02)
    for spacing in (0, -0.02, np.inf, np.nan, True):
        with pytest.raises(ValueError):
            coupling(k, np.zeros(3), spacing)
    for vectors in (k[..., :2], np.empty((0, 3)), [0, np.inf, 0]):
        with pytest.raises(ValueError):
            coupling(vectors, np.zeros(3), 0.02)


def test_report_matches_documented_examples() -> None:
    report = SCRIPT["report"]
    assert len(report(all_bins=True).splitlines()) == 2 + 6 * 3 * 49
    lines = report().splitlines()
    assert len(lines) == 2 + 6 * 3
    example = "\n".join(line for line in lines if " | 10 | " not in line and " | 12 | " not in line)
    guide = Path(__file__).resolve().parents[1] / "docs/specs/wave_grid.md"
    assert example in guide.read_text(encoding="utf-8")
