"""Exercise the tube repeat check with synthetic acquisitions only."""

import hashlib
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def tube(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "archive"))
    import check_tube_repeats

    return check_tube_repeats


def _sweep(level: float, edge: complex | None = None) -> np.ndarray:
    f = np.arange(50, 1601, 2)
    r = np.full(f.shape, level, dtype=complex)
    r[f == 134] = -1.1  # Outside the usable band.
    if edge is not None:
        r[-1] = edge
    z = (1 + r) / (1 - r)
    y = 1 / z
    return np.column_stack((f, 1 - abs(r) ** 2, r.real, r.imag, z.real, z.imag, y.real, y.imag))


def _write(archive: ZipFile, name: str, *runs: np.ndarray) -> None:
    header = "frequency_Hz,alpha,R_real,R_imag,Z_real,Z_imag,Y_real,Y_imag"
    for i, rows in enumerate(runs, 1):
        with archive.open(f"data/replicates/{name}_r{i}.csv", "w") as stream:
            np.savetxt(stream, rows, fmt="%.17g", delimiter=",", header=header, comments="")


def test_frozen_fit_detects_phase_change_at_band_edge(tube: ModuleType, tmp_path: Path) -> None:
    # The last reflection has the same magnitude as r1, with different phase.
    with ZipFile(tmp_path / "runs.zip", "w") as archive:
        _write(archive, "A1-P", _sweep(0.125), _sweep(0.16), _sweep(0.125, -0.075 + 0.1j))
        runs = tube.read_runs(archive, "A1-P")
    np.testing.assert_array_equal(tube.F, np.arange(340, 1601, 2))
    assert runs[2, -1] == -0.075 + 0.1j
    train, held, errors = tube.score(runs, 0, 0.15)
    assert max(train, held) < 1e-12
    np.testing.assert_allclose(errors[1], 0.035, atol=1e-12)
    assert errors[2, -1] == pytest.approx(abs(-0.2 + 0.1j))
    assert np.argwhere(errors > 0.15).tolist() == [[2, 630]]


@pytest.mark.parametrize("failure", ["frequency grid", "inconsistent complex", "identical"])
def test_reject_corrupt_or_duplicate_runs(tube: ModuleType, tmp_path: Path, failure: str) -> None:
    third = _sweep(0.2)
    if failure == "frequency grid":
        third[0, 0] += 1
    elif failure == "inconsistent complex":
        third[-1, 5] += 0.1
    else:
        third = _sweep(0.1)
    with ZipFile(tmp_path / "runs.zip", "w") as archive:
        _write(archive, "A1-G", _sweep(0), _sweep(0.1), third)
        with pytest.raises(ValueError, match=failure):
            tube.read_runs(archive, "A1-G")


def test_report_excludes_whole_triplet_and_rotates_primary(
    tube: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "runs.zip"
    # At 0.15 only the middle acquisition predicts both others within budget.
    with ZipFile(path, "w") as archive:
        for i in range(1, 9):
            for core in "PGD":
                name = f"A{i}-{core}"
                third = _sweep(0.18, -1.1) if name == "A2-G" else _sweep(0.18)
                _write(archive, name, _sweep(0), _sweep(0.11), third)
    with pytest.raises(ValueError, match="published release"):
        tube.report(path)
    monkeypatch.setattr(tube, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    report = tube.report(path)
    assert "A2-G excluded, 1 " in report
    assert "0.10 | 0 / 0 / 0 | 0 of 23" in report
    assert "0.15 | 0 / 23 / 0 | 0 of 23" in report
    assert "0.20 | 23 / 23 / 23 | 23 of 23" in report

    angles = tube.report(path, all_angles=True)
    assert "A2-G excluded" in angles
    assert "A1-P |" in angles
    assert "23 / 0 of 23" in angles


def test_frozen_and_refitted_angle_limits(tube: ModuleType) -> None:
    # The r2 normalized impedance drops from 100 to 25. The peak occurs
    # at cosine 0.02, or 0.5 if incidence is limited to 60 degrees.
    samples = np.array([100, 25, 80])
    r = (samples - 1) / (samples + 1)
    runs = np.broadcast_to(r[:, None], (3, len(tube.F))).astype(complex)
    rows = tube.angle_report({"test": runs})
    at_60 = 49 / 51 - 11.5 / 13.5
    assert f"test | {at_60:.6f} | 0.666667 | 0.000000 | 0.666667" in rows
