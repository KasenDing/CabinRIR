"""Check the constant scattering assumption against paired energy measurements."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from cabinrir.__main__ import main

BASE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"


def _check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: str,
    budget: str,
    profile: Path = BASE,
) -> None:
    path = tmp_path / "loss.csv"
    path.write_bytes(rows.encode())
    command = ["cabinrir", "check-scattering", str(profile), "seat_fabric", str(path)]
    monkeypatch.setattr(sys, "argv", [*command, "--max-specular-error", budget])
    main()


def test_partition_and_source_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(BASE.read_text())
    data["sources"]["car_simulation"]["frequency_range_hz"] = [125, 2000]
    data["sources"]["trim"]["frequency_range_hz"] = [500, 1000]
    path = tmp_path / "test.json"
    path.write_text(json.dumps(data))
    # 125 Hz is outside the foam model and its source band. This comparison
    # uses only the measured total loss and the declared scattering fraction.
    rows = "\ufeff125,0.5,0.55\r\n2000,0.9,0.92\r\n"
    _check(tmp_path, monkeypatch, rows, "0.01", path)
    report = capsys.readouterr().out
    assert "seat_fabric" in report and "car_simulation" in report
    assert "[125, 2000] Hz" in report and "Pinardi" in report and "Uniform scattering" in report
    assert sha256(rows.encode()).hexdigest() in report
    assert "125 | 0.5 | 0.55 | 0.1 | 0" in report
    assert "2000 | 0.9 | 0.92 | 0.2 | 0.01" in report
    assert "Allowed constant s | [0.1, 0.12]" in report
    assert "Peak error 0.01 at 2000 Hz" in report
    assert json.loads(path.read_text()) == data
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, rows + "2000.01,0.2,0.28\n", "0.01", path)
    assert "car_simulation" in capsys.readouterr().err


def test_miss_with_and_without_a_feasible_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The first two constraints touch at s=0.4. A third rules out every constant.
    rows = "500,0.5,0.65\n1000,0.75,0.9\n"
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, rows, "0.05")
    report = capsys.readouterr().err
    assert "Allowed constant s | [0.4, 0.4]" in report
    assert "Peak error 0.125 at 1000 Hz" in report
    assert "unknown (unchecked)" in report
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, rows + "3000,0,0.8\n", "0.05")
    report = capsys.readouterr().err
    assert "No allowed constant" in report
    assert "0.75 at 3000 Hz" in report and "0.4 at 500 Hz" in report


def test_low_scattering_and_total_absorption_are_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = "500,0.8,0.81\n1000,1,1\n"
    _check(tmp_path, monkeypatch, rows, "0.01")
    report = capsys.readouterr().out
    assert "0.05 | -0.01" in report and "below profile minimum" in report
    assert "1000 | 1 | 1 | unidentifiable" in report
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, rows, "0")
    report = capsys.readouterr().err
    assert "No allowed constant" in report and "profile minimum" in report
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, "500,1,1\n", "0.01")
    assert "no reflected energy" in capsys.readouterr().err


def test_decimal_thresholds_remain_distinguishable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, "500,0,0.089999999999", "0.01")
    report = capsys.readouterr().err
    assert "upper 0.099999999999 at 500 Hz" in report
    assert "Peak error 0.010000000001 at 500 Hz" in report
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, "500,0,0.10000000000000001", "0")
    assert "exceeds 0" in capsys.readouterr().err
    _check(tmp_path, monkeypatch, "500,0.99999999999999999,1", "1e-17")
    assert "500 | 0.99999999999999999 | 1 | 1 |" in capsys.readouterr().out


@pytest.mark.parametrize(
    "rows",
    [
        "",
        "Hz,alpha,alpha_spec",
        "1000,0.4",
        "1000,0.4,0.5,0.8",
        "0,0,0",
        "inf,0,0",
        "500,0,0\n500,0,0",
        "500,0,0\n490,0,0",
        "500,nan,0",
        "500,0,inf",
        "500,0.4,0.39",
        "500,-0.1,0.4",
        "500,0.8,1.01",
        "500,0,1.00000000000000001",
        "500,0.40000000000000001,0.4",
        "500,1e-999999999,1",
    ],
)
def test_invalid_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], rows: str
) -> None:
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, rows, "0.05")
    result = capsys.readouterr()
    assert not result.out and "loss.csv" in result.err and "Traceback" not in result.err


@pytest.mark.parametrize("budget", ["-0.01", "nan", "inf", "1.001", "1.00000000000000001", "x"])
def test_invalid_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], budget: str
) -> None:
    with pytest.raises(SystemExit):
        _check(tmp_path, monkeypatch, "200,0,0.1\n", budget)
    assert "--max-specular-error" in capsys.readouterr().err
