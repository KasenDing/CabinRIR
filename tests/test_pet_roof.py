"""Independent traveling-wave checks for the rigid-backed PET roof reference."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def roof(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from _material_checks import pet_roof

    return pet_roof


@pytest.mark.parametrize("gap_m", [0, 0.04, 0.08, 0.12, 0.16, 0.20])
def test_rear_reflection_and_surface_phase(roof: ModuleType, gap_m: float) -> None:
    # Sum the incident and returning pressure waves analytically, starting
    # with +1 reflection at the rigid wall. Normalize by the air impedance.
    f = np.arange(630, 4001)
    x = 50_000 / (1.205 * f)
    z = 1 + 0.0571 * x**0.754 - 0.087j * x**0.732
    k = 2 * np.pi * f / 340
    q = k * (1 + 0.0978 * x**0.7 - 0.189j * x**0.595)
    wall = np.exp(-2j * k * gap_m)
    interface = (1 - z) / (1 + z)
    rear = (interface + wall) / (1 + interface * wall)
    front = rear * np.exp(-2j * q * 0.009)
    expected = 1.205 * 340 * z * (1 + front) / (1 - front)
    impedance = roof.reference_impedance(gap_m)
    assert np.all(impedance.real > 0)
    np.testing.assert_allclose(impedance, expected, rtol=1e-11)


def test_search_brackets_dip_and_omits_flush_mount(roof: ModuleType) -> None:
    f = roof.FREQUENCIES_HZ
    synthetic = ((f - 1330) / 4000) ** 2
    # A deeper dip from a later harmonic must not replace the first.
    synthetic[f == 1330] = 1e-8
    synthetic[f == 2700] = 0
    assert roof._trough(synthetic, 0.12) == "1330 / 0.000"
    assert roof._trough(synthetic, 0) == "—"
    with pytest.raises(ValueError, match="outside"):
        roof._trough(synthetic, 0.20)


def test_both_roof_models_and_all_six_mountings(roof: ModuleType) -> None:
    report = roof.roof_comparison()
    assert report.count("Eqs. 3–9") == report.count("Miki") == 6
    assert "| 0.000 | Eqs. 3–9 | 0.027 | 0.090 | — |" in report
    assert "| 0.120 | Miki | 0.999 | 0.790 | 1349 / 0.109 |" in report
    assert "| 0.200 | Eqs. 3–9 | 0.747 | 0.786 | 826 / 0.028 |" in report
    assert report in (ROOT / "docs/context/MATERIAL_CHECKS.md").read_text(encoding="utf-8")
