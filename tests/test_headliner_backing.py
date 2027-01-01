"""Check the headliner bounds with traveling waves and explicit rear loads."""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import Air, JCAModel, PorousStack

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = runpy.run_path(str(ROOT / "scripts/_material_checks/laminate.py"))
LAYERS = SCRIPT["LAYERS"]
F = SCRIPT["FREQUENCIES_HZ"]


def test_headliner_inputs_and_rigid_backing() -> None:
    # Andrä et al. (2009), Table 2, from blanket to rear foam in SI units.
    assert LAYERS == (
        JCAModel(0.98, 34_000, 1.18, 60e-6, 87e-6, 0.004),
        JCAModel(0.80, 3_200_000, 2.56, 6e-6, 24e-6, 0.0008),
        JCAModel(0.97, 87_000, 2.52, 37e-6, 119e-6, 0.005),
        JCAModel(0.99, 65_000, 1.98, 37e-6, 121e-6, 0.016),
    )
    np.testing.assert_array_equal(F, [500, 700, 800, 1000, 2000])
    alpha = PorousStack(LAYERS).absorption(F)
    low, high = SCRIPT["absorption_bounds"](LAYERS[:2])
    rear_low, rear_high = SCRIPT["absorption_bounds"](LAYERS)
    assert np.all((low < rear_low) & (rear_high < high))
    assert np.all((rear_low <= alpha) & (alpha <= rear_high))
    assert alpha[2] == pytest.approx(0.389619, abs=1e-6)
    assert high[2] == pytest.approx(0.473151, abs=1e-6)


@pytest.mark.parametrize("count", [2, 4])
def test_reactive_extrema_and_dissipative_loads(count: int) -> None:
    air = Air()
    # Space pure reactances uniformly in reflection phase, avoiding the pole.
    n = 8192
    reactive = 1j * np.tan(np.pi * (np.arange(n) + 0.5) / n)
    load = air.z0 * np.append(reactive, [0.1 - 2j, 1, 10 + 3j])[:, None]
    for layer in reversed(LAYERS[:count]):
        zc, k = layer._waves(F, air)
        rear = (load - zc) / (load + zc)
        front = rear * np.exp(-2j * k * layer.thickness)
        load = zc * (1 + front) / (1 - front)
    alpha = 1 - abs((load - air.z0) / (load + air.z0)) ** 2
    low, high = SCRIPT["absorption_bounds"](LAYERS[:count])
    assert np.all((low - 1e-12 <= alpha) & (alpha <= high + 1e-12))
    np.testing.assert_allclose(alpha[:n].min(axis=0), low, atol=1e-6)
    np.testing.assert_allclose(alpha[:n].max(axis=0), high, atol=1e-6)


def test_blanket_alone_can_be_matched() -> None:
    # Start with a matched front and propagate back to the required load.
    air = Air()
    blanket = LAYERS[0]
    zc, k = blanket._waves(F, air)
    rear = (air.z0 - zc) / (air.z0 + zc) * np.exp(2j * k * blanket.thickness)
    load = zc * (1 + rear) / (1 - rear)
    assert np.all(load.real > 0)
    _, high = SCRIPT["absorption_bounds"](LAYERS[:1])
    np.testing.assert_array_equal(high, np.ones_like(F))


def test_headliner_report() -> None:
    report = SCRIPT["headliner_comparison"]()
    assert "| 800 | 0.3896 | 0.0228–0.4732 | 0.2765–0.3901 |" in report
    assert report in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
