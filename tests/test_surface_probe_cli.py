"""Check the free-field reference and the separate simulated surface probe."""

import sys
from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.materials import Air, load_material_profile
from cabinrir.materials._report import SweepReference

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "configs/materials"
CABIN = PROFILES / "illustrative_cabin.json"


def _reference(monkeypatch: pytest.MonkeyPatch, path: Path, *options: str) -> None:
    args = ["cabinrir", "check-probe", str(path), "--air", "1.2", "340", *options]
    monkeypatch.setattr(sys, "argv", args)
    main()


def test_free_field_reference_from_pressure_gradient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Compute outward velocity independently from the radial pressure gradient.
    f = np.array([100, 500, 2000, 4000])
    omega = 2 * np.pi * f
    d, step = 0.26, 1e-6
    drive = np.array([1e-180, -2j, 1 + 3j, 1e180])

    def pressure(r: float) -> np.ndarray:
        return drive * np.exp(-1j * omega * r / 340) / r

    p = pressure(d)
    u = -(pressure(d + step) - pressure(d - step)) / (2 * step * 1j * omega * 1.2)
    path = tmp_path / "probe.csv"
    for lag in (0, 1 / 48000):
        measured = u * np.exp(-1j * omega * lag)
        rows = np.column_stack((f, p.real, p.imag, measured.real, measured.imag))
        np.savetxt(path, rows, delimiter=",", encoding="utf-8-sig", newline="\r\n")
        raw = path.read_bytes()
        _reference(monkeypatch, path, "--distance-m", str(d))
        report = capsys.readouterr().out
        assert sha256(raw).hexdigest() in report and path.read_bytes() == raw
        assert "0.26 m" in report and "1.2 kg/m³" in report and "340.0 m/s" in report
        table = np.array([row.split(" | ") for row in report.splitlines() if row[0].isdigit()])
        hz, real, imag, gain, phase, error = table.astype(float).T
        expected = np.exp(1j * omega * lag)
        np.testing.assert_array_equal(hz, f)
        np.testing.assert_allclose(real + 1j * imag, expected, rtol=0, atol=2e-9)
        np.testing.assert_allclose(gain, 0, atol=1e-8)
        np.testing.assert_allclose(phase, np.degrees(omega * lag), atol=1e-7)
        np.testing.assert_allclose(error, abs(expected - 1), atol=2e-9)
        if lag:
            assert "at 4000 Hz" in report and phase[-1] == pytest.approx(30)
            with pytest.raises(SystemExit, match="2"):
                _reference(monkeypatch, path, "--distance-m", str(d), "--max-deviation", "0.1")
            result = capsys.readouterr()
            assert not result.out and "0.517638" in result.err and "exceeds" in result.err


def test_free_field_gain_and_reversed_polarity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # k*d = 1. Half the velocity gives +6.02 dB and reversed polarity gives ±180°.
    path = tmp_path / "reference.csv"
    for velocity, gain, degrees, deviation in (("0.5,-0.5", 6.0206, 0, 1), ("-1,1", 0, 180, 2)):
        path.write_text(f"340,408,0,{velocity}\n")
        _reference(monkeypatch, path, "--distance-m", str(1 / (2 * np.pi)), "--max-deviation", "2")
        row = next(r for r in capsys.readouterr().out.splitlines() if r.startswith("340 |"))
        db, phase, error = map(float, row.split(" | ")[-3:])
        assert db == pytest.approx(gain, abs=1e-5)
        assert abs(phase) == pytest.approx(degrees)
        assert error == pytest.approx(deviation)
    # The same reversed channels remain invalid for boundary fitting.
    with pytest.raises(ValueError, match="positive resistance"):
        SweepReference(Air(), "pressure-velocity").read(path)


def test_free_field_rejects_bad_inputs_without_partial_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "reference.csv"

    def reject(*args: str) -> str:
        with pytest.raises(SystemExit, match="2"):
            _reference(monkeypatch, path, *args)
        result = capsys.readouterr()
        assert not result.out and "Traceback" not in result.err
        return result.err

    distance = ("--distance-m", "0.26")
    path.write_text("500,408,0,1,0\n")
    for bad in ("0", "-1", "inf", "nan"):
        assert "--distance-m" in reject("--distance-m", bad)
    assert "only once" in reject(*distance, *distance)
    for bad in ("-1", "inf", "nan"):
        assert "--max-deviation" in reject(*distance, "--max-deviation", bad)
    path.write_bytes(b"")
    assert "empty" in reject(*distance)
    for row in (
        "800,1,0",
        "800,0,0,1,0",
        "800,1,0,0,0",
        "800,nan,0,1,0",
        "800,1,0,0,inf",
        "500,1,0,1,0",
        "400,1,0,1,0",
        "inf,1,0,1,0",
        "800,1e308,0,1e-30,0",
    ):
        path.write_text(f"500,408,0,1,0\n{row}\n")
        assert "reference.csv line 2" in reject(*distance)


def _run(monkeypatch: pytest.MonkeyPatch, args: str, profile: Path = CABIN) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts/archive"))
    import check_surface_probe

    monkeypatch.setattr(sys, "argv", ["check_surface_probe.py", str(profile), *args.split()])
    check_surface_probe.main()


@pytest.mark.parametrize(
    "args, air",
    [
        ("headliner --heights-m 0.30 0.010 --frequencies 500 1000", Air()),
        (
            "door_panel --heights-m 0.30 0 --frequencies 500 --frequencies 1000 --air 1.25 300",
            Air(rho0=1.25, c0=300),
        ),
    ],
)
def test_probe_report_uses_material_and_air(
    args: str, air: Air, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(monkeypatch, args)
    result = capsys.readouterr()
    assert not result.err and "Simulation only" in result.out
    header = (
        "Hz | Re R | Im R | Re plane | Im plane | Plane error | Re image | Im image | Image error"
    )
    rows = result.out.split(header + "\n")[1].splitlines()
    table = np.array([row.split(" | ") for row in rows], dtype=float)
    assert table.shape == (2, 9) and np.isfinite(table).all()
    np.testing.assert_array_equal(table[:, 0], [500, 1000])
    model = load_material_profile(CABIN).surfaces[args.split()[0]].model
    z = model.surface_impedance(table[:, 0], air=air)
    target = (z - air.z0) / (z + air.z0)
    np.testing.assert_allclose(table[:, 1] + 1j * table[:, 2], target, atol=1e-8)
    for i in (3, 6):
        estimate = table[:, i] + 1j * table[:, i + 1]
        np.testing.assert_allclose(table[:, i + 2], abs(estimate - target), atol=1e-8)


def test_bad_inputs_leave_no_table(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def reject(args: str, profile: Path = CABIN) -> str:
        with pytest.raises(SystemExit) as exc:
            _run(monkeypatch, args, profile)
        result = capsys.readouterr()
        assert exc.value.code == 2 and not result.out and "error:" in result.err
        return result.err

    for options in (
        "0 0",
        "0.01 0.01",
        "0.01 0.02",
        "0.30 -0.01",
        "nan 0",
        "0.30 inf",
        "0.30 0 --air 1.25 nan",
        "0.30 0 --frequencies inf",
        "0.30 0 --heights-m 0.40 0.01",
        "0.30 0 --air 1.25 300 --air 1.204 343",
    ):
        reject(f"headliner --frequencies 500 --heights-m {options}")

    assert "Miki" in reject("headliner --heights-m 0.3 0.01 --frequencies 500 16000")
    assert "lupescu" in reject(
        "carpet --heights-m 0.3 0.01 --frequencies 1000 1500", PROFILES / "trim_comparison.json"
    )
