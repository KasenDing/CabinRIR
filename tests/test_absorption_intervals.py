"""Check pointwise tube readings without assigning a phase to the measurements."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from cabinrir.__main__ import main

np = pytest.importorskip("numpy")

CONFIG = Path(__file__).resolve().parents[1] / "configs/materials"
HEADER = "Hz,alpha_min,alpha_max\n"


def _run(monkeypatch: pytest.MonkeyPatch, profile: Path, tag: str, path: Path, *args: str) -> None:
    command = ["cabinrir", "check-materials", str(profile), "--response", tag]
    monkeypatch.setattr(sys, "argv", [*command, "--compare-absorption", str(path), *args])
    main()


def test_absorption_can_rule_out_a_model_but_cannot_verify_its_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = CONFIG / "illustrative_cabin.json"
    path = tmp_path / "intervals.csv"
    # Door resistance 25000 with Z0=5000 gives R=2/3. Its opposite has identical α.
    path.write_bytes(("\ufeff" + HEADER + "100,0.55,0.56\r\n200,0,0\n300,1,1\n").encode())
    args = ("--air", "10", "500", "--max-reflection-error")
    _run(monkeypatch, profile, "door_panel", path, *args, str(2 / 3))
    out = capsys.readouterr().out
    assert sha256(path.read_bytes()).hexdigest() in out
    assert "not ruled out" in out and "Phase unknown" in out
    assert "trim | illustrative" in out
    rows = [s.split(" | ") for s in out.splitlines() if s[0].isdigit()]
    np.testing.assert_allclose([float(row[-1]) for row in rows], [0, 1 / 3, 2 / 3])
    assert "at 300 Hz" in out
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, profile, "door_panel", path, *args, "0.65")
    captured = capsys.readouterr()
    assert exc.value.code == 2 and not captured.out
    assert "at 300 Hz" in captured.err and "exceeds the limit 0.65" in captured.err
    # Even a perfect magnitude match cannot exclude a large complex error.
    path.write_text(HEADER + "100,0.55,0.56\n")
    _run(monkeypatch, profile, "door_panel", path, *args, "0.01")
    assert "not ruled out" in capsys.readouterr().out
    path.write_text("100,-0.6666666666666666,0\n")
    cli = ["cabinrir", "check-materials", str(profile), "--response", "door_panel"]
    monkeypatch.setattr(
        sys, "argv", [*cli, "--compare-impedance", str(path), "--reflection", *args, "0.01"]
    )
    with pytest.raises(SystemExit):
        main()
    assert "Peak |ΔR| 1.33333" in capsys.readouterr().err


def test_saved_stack_and_free_backing_have_different_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = CONFIG / "trim_comparison.json"
    path = tmp_path / "intervals.csv"
    path.write_text(HEADER + "4000,0.84,0.88\n")
    args = ("--fixed-layers", "1", "--air", "1.204", "343", "--max-reflection-error", "0.05")
    with pytest.raises(SystemExit):
        _run(monkeypatch, profile, "carpet", path, *args)
    err = capsys.readouterr().err
    assert "lupescu" in err and "lower bound 0.06586268" in err
    passive = next(row for row in err.splitlines() if row.startswith("Passive load after layer 1"))
    assert passive.endswith("lower bound 0.0")
    # The passive disk spans α ≈ 0.45961 to 0.94746. Test both sides of that interval.
    for alpha, gap in [(0, 1 - (1 - 0.45960878) ** 0.5), (1, (1 - 0.94746242) ** 0.5)]:
        path.write_text(HEADER + f"4000,{alpha},{alpha}\n")
        _run(monkeypatch, profile, "carpet", path, "--fixed-layers", "1")
        out = capsys.readouterr().out
        assert float(out.split("lower bound ")[-1].split()[0]) == pytest.approx(gap)


def test_almost_matched_load_and_velocity_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads((CONFIG / "illustrative_cabin.json").read_bytes())
    door = data["surfaces"]["door_panel"]
    door["model"]["resistance"] = 375
    shirt = data["surfaces"]["occupant"]
    shirt["model"] = dict(
        type="permeable_facing",
        surface_mass=0.1,
        specific_resistance=100,
        backing=dict(type="rigid_air_gap", depth=0.1),
    )
    shirt["backing_source"] = "trim"
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(data))
    path = tmp_path / "intervals.csv"
    path.write_text(HEADER + "1500,0.999999999999999999,0.999999999999999999\n")
    _run(monkeypatch, profile, "door_panel", path, "--air", "1.25", "300")
    assert "lower bound 1e-09" in capsys.readouterr().out
    path.write_text(HEADER + "1500,0,0\n")
    _run(monkeypatch, profile, "occupant", path, "--air", "1.25", "300")
    assert "lower bound 0.0 at 1500 Hz" in capsys.readouterr().out


def test_bad_absorption_data_never_print_partial_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = CONFIG / "trim_comparison.json"
    path = tmp_path / "intervals.csv"
    for text in ["", "1500,0.4,0.5", HEADER, HEADER + "1000,0,1"] + [
        HEADER + "1500,0,1\n" + row
        for row in (
            "1500,0,1",
            "1400,0.1,0.2",
            "nan,0,0",
            "inf,0,1",
            "1600,0,1.1",
            "1600,nan,1",
            "1600,0,inf",
            "1600,-0.1,0.1",
            "1600,0.3,0.2",
            "1600,0",
        )
    ]:
        path.write_text(text)
        with pytest.raises(SystemExit) as exc:
            _run(monkeypatch, profile, "carpet", path)
        captured = capsys.readouterr()
        assert exc.value.code == 2 and not captured.out
        assert "lupescu" in captured.err or "absorption" in captured.err
    path.write_text(HEADER + "1500,0,1\n")
    for options in (
        ("--reflection",),
        ("--normalized",),
        ("--front-air-m", "0.1"),
        ("--all-angles",),
        ("--plane-tolerance-m", "0"),
        ("--frequencies", "2000"),
        ("--compare-impedance", str(path)),
        ("--fixed-layers", "2"),
    ):
        with pytest.raises(SystemExit):
            _run(monkeypatch, profile, "carpet", path, "--air", "1.204", "343", *options)
        assert not capsys.readouterr().out
    # The absorption header also prevents accidental use as a complex sweep.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cabinrir",
            "check-materials",
            str(profile),
            "--response",
            "carpet",
            "--compare-impedance",
            str(path),
        ],
    )
    with pytest.raises(SystemExit):
        main()
    assert "line 1" in capsys.readouterr().err
