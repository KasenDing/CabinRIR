"""Fixed-face carpet sensitivity for the forward hatchback array."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.solvers_cpu

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "scripts/archive/compare_carpet_mountings.py"


def test_replay_help_needs_no_optional_packages(tmp_path: Path) -> None:
    command = [sys.executable, "-I", "-S", str(REPLAY)]
    help_text = subprocess.run(
        [*command, "--help"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout
    assert "--rate {16000,48000}" in help_text
    bad = subprocess.run(
        [*command, "--rate", "24000"], cwd=tmp_path, capture_output=True, text=True
    )
    assert bad.returncode == 2 and "invalid choice" in bad.stderr


@pytest.mark.parametrize("rate", [16000, 48000])
def test_complex_difference_includes_both_edges_and_all_channels(
    monkeypatch: pytest.MonkeyPatch, rate: int
) -> None:
    np = pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.archive import compare_carpet_mountings as experiment

    samples = np.zeros((1, 2, round(rate * 0.080)), dtype=np.float32)
    samples[0, :, 7] = [3, 4]
    x = experiment.passband(samples, rate)
    f = np.arange(1700, 3801, 12.5)
    phase = np.exp(-2j * np.pi * f * 7 / rate)
    np.testing.assert_allclose(x[0], np.array([[3], [4]]) * phase, rtol=0, atol=2e-14)
    y = x.copy()
    y[0, 0] *= -1
    assert experiment.difference(x, y, np.array([[True, False]])) == pytest.approx(6 / 5)
    with pytest.raises(ValueError, match="channels"):
        experiment.difference(x, y, np.array([[False, True]]))
    with pytest.raises(ValueError, match="silent"):
        experiment.difference(0 * x, y, np.array([[True, True]]))
    with pytest.raises(ValueError, match="80 ms"):
        experiment.passband(samples[..., :-1], rate)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_six_mountings_on_the_occupied_hatchback(
    monkeypatch: pytest.MonkeyPatch, rate: int
) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from cabinrir.geometry import interior

    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.archive import compare_carpet_mountings as experiment

    with patch.object(interior, "build_cabin", wraps=interior.build_cabin) as build:
        report = experiment.compare(rate)
    build.assert_called_once()
    assert f"{rate} Hz output, 1700–3800 Hz, direct and first-order responses unchanged" in report
    assert "4 / 29 / 69" in report
    assert "3 carpet → dashboard_trim, 2 headliner → carpet" in report
    assert "S1M2, S2M1, S2M2, S3M2, S4M1" in report
    spec = ROOT / "docs/specs/material_impedance_spec.md"
    table = report.split("\n\n")[-1]
    assert "| C3 0.000 m | C3 0.030 m | 0.19207 |" in table
    assert "| C3 0.030 m | C5 0.030 m | 0.05107 |" in table
    assert table in spec.read_text(encoding="utf-8")
