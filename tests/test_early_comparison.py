"""Offline regression for the three-monitor comparison. Never launch PFFDTD here."""

import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry.shell import CabinShell
from cabinrir.solvers import pffdtd_adapter

pytestmark = pytest.mark.solvers_cpu

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/archive/compare_early_paths.py"


@pytest.mark.parametrize("rate", [16000, 48000])
def test_full_overlap_and_phase(rate: int) -> None:
    module = runpy.run_path(str(SCRIPT))
    weights = np.zeros((1, 3, round(rate * 0.080)))
    weights[0, :, 7] = [1, 2, 3]
    spectrum = module["overlap"](weights, rate)
    f = np.arange(1200, 1801, 12.5)
    expected = np.arange(1, 4)[:, None] * np.exp(-2j * np.pi * 7 * f / rate)
    np.testing.assert_allclose(spectrum, expected, rtol=0, atol=1e-14)
    a, b, _ = spectrum
    assert module["change_db"](a, b) == "+6.02"
    assert module["change_db"](a * 0, b) == "silent"
    assert module["residual"](-a, a) == "2.0000"
    assert module["residual"](a, b) == "0.5000"
    assert module["residual"](a, b * 0) == "undefined"
    with pytest.raises(ValueError, match="80 ms"):
        module["overlap"](weights[:, :, :-1], rate)


def test_hatchback_and_explicit_wave_option(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    def simulate(shell: CabinShell, **settings: Any) -> SimpleNamespace:
        assert settings["ppw"] == 8 and settings["direction"] == "forward"
        assert settings["pffdtd_root"] == tmp_path / "pffdtd"
        assert settings["python_executable"] == tmp_path / "env/bin/python"
        driver = "occupant" in shell.tags
        calls.append((driver, settings["fcc"]))

        def at_rate(rate: int) -> np.ndarray:
            y = np.zeros((1, 3, round(rate * 0.080)))
            levels = [1, 2, 0.5] if settings["fcc"] else [2, 0.5, 1]
            y[0, :, 100] = levels if driver else 1
            return y

        return SimpleNamespace(latency_s=0.015, passband_hz=(400, 1800), at_rate=at_rate)

    monkeypatch.setattr(pffdtd_adapter, "simulate_wave_band", simulate)
    monkeypatch.setenv("CABINRIR_PFFDTD_TRIAL", str(tmp_path))
    compare = runpy.run_path(str(SCRIPT))["compare"]
    report = compare(16000)
    assert not calls and "Cartesian" not in report
    assert "| far | 1/5/7 | 0/0/2 | silent | -8.54 |" in report
    report = compare(48000, tmp_path)
    assert calls == [(False, False), (False, True), (True, False), (True, True)]
    assert "| center | 1/6/13 | 0/3/5 | -8.46 | -9.63 | +6.02 | +0.00 |" in report
    assert "| rear | 1/5/7 | 1/4/6 | -0.11 | -0.39 | -6.02 | +6.02 |" in report
    assert "| far | 1/5/7 | 0/0/2 | silent | -8.54 | +0.00 | -6.02 |" in report
    assert "| FCC | driver | far | 1.0000 |" in report
