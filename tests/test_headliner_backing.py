"""Check the headliner bounds with traveling waves and explicit rear loads."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.materials import (
    Air,
    JCAModel,
    PorousStack,
    compose_material_profile,
    load_material_profile,
)
from cabinrir.materials._backing import absorption_limits

ROOT = Path(__file__).resolve().parents[1]
ZONE = ROOT / "configs/examples/layered_headliner.json"
F = np.array([500, 700, 800, 1000, 2000], dtype=float)
BASE = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
PROFILE = compose_material_profile(BASE, ZONE, zones=["headliner"], frequencies_hz=F)
STACK = PROFILE.surfaces["headliner"].model
assert isinstance(STACK, PorousStack)
LAYERS = STACK.layers


def test_headliner_inputs_and_rigid_backing() -> None:
    # Andrä et al. (2009), Table 2, from blanket to rear foam in SI units.
    assert LAYERS == (
        JCAModel(0.98, 34_000, 1.18, 60e-6, 87e-6, 0.004),
        JCAModel(0.80, 3_200_000, 2.56, 6e-6, 24e-6, 0.0008),
        JCAModel(0.97, 87_000, 2.52, 37e-6, 119e-6, 0.005),
        JCAModel(0.99, 65_000, 1.98, 37e-6, 121e-6, 0.016),
    )
    assert PROFILE.sources["p1.headliner"].frequency_range_hz == (500, 2000)
    assert STACK.air_gap == 0 and STACK.termination is None
    alpha = STACK.absorption(F)
    low, high = absorption_limits(LAYERS[:2], F, air=Air(), incidence="normal").T
    rear_low, rear_high = absorption_limits(LAYERS, F, air=Air(), incidence="normal").T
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
    low, high = absorption_limits(LAYERS[:count], F, air=air, incidence="normal").T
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
    _, high = absorption_limits(LAYERS[:1], F, air=air, incidence="normal").T
    np.testing.assert_array_equal(high, np.ones_like(F))


def test_headliner_report() -> None:
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(ROOT / "scripts"))
        from _material_checks.roof import headliner_comparison

    report = headliner_comparison()
    assert "| 800 | 0.3896 | 0.0228–0.4732 | 0.2765–0.3901 |" in report
    assert report in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")


def test_headliner_zone_against_plotted_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Figure 6, with ±0.01 plot reading allowance. No reflection phase was measured here.
    path = tmp_path / "peak.csv"
    path.write_text("Hz,alpha_min,alpha_max\n800,0.96,0.98\n")
    cmd = ["cabinrir", "check-materials", str(ZONE), "--response", "headliner"]
    args = ["--compare-absorption", str(path), "--air", "1.204", "343", "--fixed-layers", "2"]
    monkeypatch.setattr(sys, "argv", [*cmd, *args])
    main()
    report = capsys.readouterr().out
    assert "Andrä" in report and "Phase unknown" in report
    assert "Saved model | Peak |ΔR| lower bound 0.58126" in report
    assert "Passive load after layer 2" in report and "lower bound 0.52584" in report
    monkeypatch.setattr(sys, "argv", [*cmd, "--frequencies", "800", "2001"])
    with pytest.raises(SystemExit, match="2"):
        main()
    result = capsys.readouterr()
    assert not result.out and "2001 Hz outside [500, 2000]" in result.err
