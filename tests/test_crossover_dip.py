"""Offline pressure checks for the occupied S4/M1 diagnostic."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.rendering import EarlyBandResponse
from cabinrir.solvers.crossover import crossover_filters

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def dip(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/archive"))
    import check_crossover_dip

    return check_crossover_dip


@pytest.mark.parametrize(("option", "status"), [("--help", 0), ("--unknown", 2)])
def test_cli_before_simulation(
    dip: ModuleType, option: str, status: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No installed packages or trusted worker should be needed to inspect this replay.
    monkeypatch.setenv("CABINRIR_PFFDTD_TRIAL", str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-I", "-S", dip.__file__, option], capture_output=True, text=True
    )
    assert result.returncode == status, result.stderr
    if status == 0:
        assert "S4/M1" in result.stdout and "CABINRIR_PFFDTD_TRIAL" in result.stdout
    else:
        assert option in result.stderr


def test_signed_delayed_orders(dip: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    wave = np.zeros((1, 1, 3840))
    wave[0, 0, 720] = 1
    paths = np.zeros((1, 1, 4, 3840))
    paths[0, 0, range(4), [720, 815, 1234, 3839]] = [-1, 0.4, -0.2, -0.15]
    early = EarlyBandResponse(paths, np.ones((1, 1, 4), dtype=int), 48000)
    terms = dip.components(wave, early)
    assert terms.shape == (5, 601)
    low, high = crossover_filters(sample_rate_hz=48000, crossover_hz=1500)
    for f in (1200, 1500, 1524, 1800):
        # Direct evaluation, including the last impulse's tail beyond sample 3839.
        w = -2j * np.pi * f / 48000
        a, b = np.stack((low, high)) @ np.exp(w * np.arange(low.size))
        expected = np.array([a, -b, 0.4 * b, -0.2 * b, -0.15 * b]) * np.exp(
            w * np.array([720, 720, 815, 1234, 3839])
        )
        np.testing.assert_allclose(terms[:, f - 1200], expected, atol=1e-13)
    dip.report(10, terms)
    lines = capsys.readouterr().out.splitlines()
    rows = [line.split(" | ") for line in lines if line.partition(" | ")[0].isdigit()]
    assert [row[0] for row in rows] == ["0", "1", "2", "3"]
    assert rows[0][-1] == "1500"
    assert float(rows[0][-2]) < 1e-4
    for order, row in enumerate(rows):
        pressure = terms[: order + 2, 1524 - 1200].sum()
        assert float(row[4]) == pytest.approx(abs(pressure), abs=5e-7)
    with pytest.raises(ValueError, match="both filtered"):
        dip.report(10, np.zeros_like(terms))
    with pytest.raises(ValueError, match="48 kHz"):
        dip.components(wave[..., :-1], early)
    with pytest.raises(ValueError, match="48 kHz"):
        dip.components(wave, EarlyBandResponse(paths, early.path_counts, 16000))
    paths[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        dip.components(wave, early)


def test_check_reciprocity_before_comparing_grids(dip: ModuleType) -> None:
    wave = np.ones((1, 1, 3840))
    early = EarlyBandResponse(np.zeros((1, 1, 4, 3840)), np.zeros((1, 1, 4), dtype=int), 48000)
    common = dict(native_time_step_s=1e-5, latency_s=0.015, energy_fraction=np.array([0.001]))
    a = SimpleNamespace(direction="reciprocal", at_rate=lambda rate: wave, **common)
    b = SimpleNamespace(direction="forward", at_rate=lambda rate: wave * 1.02, **common)
    with pytest.raises(ValueError, match="opposite"):
        dip.analyze(a, a, early)
    with pytest.raises(ValueError, match="reciprocity"):
        dip.analyze(a, b, early)
    b.at_rate = lambda rate: wave * 1.001
    np.testing.assert_array_equal(dip.analyze(a, b, early), dip.components(wave, early))
    b.native_time_step_s *= 1.2
    with pytest.raises(ValueError, match="shared clock"):
        dip.analyze(a, b, early)
