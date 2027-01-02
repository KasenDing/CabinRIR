import hashlib
import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

SEDAN = Path(__file__).resolve().parents[1] / "configs/vehicles/sedan.json"


def validate(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cabinrir", "validate", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "path, label",
    [
        (SEDAN, "configuration"),
        (SEDAN.parents[1] / "examples/sedan_envelope.json", "envelope"),
    ],
)
def test_validate_sedan(path: Path, label: str) -> None:
    result = validate(path)
    assert result.returncode == 0, result.stderr
    assert f"Valid sedan {label}" in result.stdout
    assert "0.06039 m" in result.stdout


@pytest.mark.skipif(find_spec("cadquery") is not None, reason="needs the base installation")
def test_optional_geometry_install_hint() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cabinrir", "build-shell", str(SEDAN)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert ".[geometry]" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.skipif(find_spec("yaml") is not None, reason="needs the base installation")
def test_optional_yaml_install_hint(tmp_path: Path) -> None:
    path = tmp_path / "sedan.yml"
    path.write_text("body_class: sedan", encoding="utf-8")
    result = validate(path)
    assert result.returncode != 0
    assert ".[yaml]" in result.stderr
    assert "Traceback" not in result.stderr


def test_length_in_millimetres(tmp_path: Path) -> None:
    data = json.loads(SEDAN.read_text(encoding="utf-8"))
    data["envelope"]["cabin_length"] = 2450
    path = tmp_path / "millimetres.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = validate(path)
    assert result.returncode != 0
    assert "envelope.cabin_length" in result.stderr
    assert " m, got 2450" in result.stderr


@pytest.mark.parametrize("content", [None, "{", '{"length": 2450}'])
def test_cli_reports_bad_files(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    result = validate(path)
    assert result.returncode != 0
    assert "bad.json" in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    "command, extra",
    [
        ("check-materials", []),
        ("check-materials", ["--response", "door_panel", "--frequencies", "500"]),
        ("check-materials", ["--response", "door_panel", "--compare-impedance", "sweep.csv"]),
        ("check-scattering", ["door_panel", "loss.csv", "--max-specular-error", "0.02"]),
        ("check-probe", ["--distance-m", "0.26", "--air", "1.2", "340"]),
        ("compare-sweeps", ["other.csv", "--air", "1.204", "343"]),
        ("sample-materials", []),
        ("compose-materials", ["donor.json", "--zones", "seats", "--frequencies", "1000"]),
        (
            "fit-impedance",
            "seat_leather sweep.csv --source-id sample --kind illustrative --reference test "
            "--conditions synthetic --air 1.204 343 --max-reflection-error 0.01".split(),
        ),
    ],
)
def test_optional_materials_install_hint(command: str, extra: list[str], tmp_path: Path) -> None:
    # Suppress site packages while keeping the source checkout importable.
    profile = SEDAN.parents[1] / "materials/illustrative_cabin.json"
    args = [sys.executable, "-S", "-m", "cabinrir", command, str(profile), *extra]
    out = tmp_path / "draw.json"
    if command == "sample-materials":
        args.extend(["--seed", "19", "--output", str(out), "--design-band", "500", "4000"])
    elif command in ("fit-impedance", "compose-materials"):
        args.extend(["--output", str(out)])
    result = subprocess.run(
        args,
        cwd=SEDAN.parents[2] / "src",
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    expected = ".[calibration]" if command == "fit-impedance" else ".[materials]"
    assert expected in result.stderr and "Traceback" not in result.stderr
    assert not out.exists()


@pytest.mark.parametrize(
    "mode, extra, message",
    [
        ("rays", [], "required: --seed"),
        ("rays", ["--seed", "19"], ".[geometry,solvers-cpu]"),
        ("rays", ["--seed", "19", "--source-alpha", "0.5"], ".[geometry,solvers-cpu]"),
        ("rays", ["--seed", "19", "--receiver-alpha", "0.5"], "unrecognized"),
        ("rays", ["--seed", "19", "--n-rays", "512", "--n-rays", "2048"], "only once"),
        ("early", [], "required: --seed"),
        ("early", ["--seed", "19", "--max-order", "4"], "invalid choice"),
        ("early", ["--seed", "19", "--sample-rate", "8000"], "invalid choice"),
        ("early", ["--seed", "19"], ".[geometry,rendering]"),
        (
            "early",
            ["--seed=0", "--max-order=1", "--occupants", "--occupants"],
            ".[geometry,rendering]",
        ),
        ("hybrid", ["--seed", "19"], "required: --trial"),
        ("hybrid", ["--trial", "."], "required: --seed"),
        ("hybrid", ["--seed", "19", "--trial", "."], ".[geometry,rendering]"),
        ("hybrid", ["--seed", "19", "--trial", ".", "--ppw", "9"], "invalid choice"),
        ("hybrid", ["--seed", "19", "--trial", ".", "--direction", "back"], "invalid choice"),
        ("hybrid", ["--seed", "19", "--trial", ".", "--max-order", "4"], "invalid choice"),
        (
            "hybrid",
            ["--seed", "19", "--trial", ".", "--design-band", "200", "4000"],
            ".[geometry,rendering]",
        ),
        ("hybrid", ["--seed", "19", "--trial", ".", "--fcc"], "unrecognized"),
    ],
)
def test_simulate_without_extras(
    tmp_path: Path, mode: str, extra: list[str], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A configured environment must never implicitly authorize an external solver.
    monkeypatch.setenv("CABINRIR_PFFDTD_TRIAL", str(tmp_path))
    output = tmp_path / "array.h5"
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "cabinrir",
            f"simulate-{mode}",
            str(SEDAN),
            "--materials",
            str(SEDAN.parents[1] / "materials/illustrative_cabin.json"),
            "--output",
            str(output),
            *extra,
        ],
        cwd=SEDAN.parents[2] / "src",
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and message in result.stderr
    assert "Traceback" not in result.stderr and not output.exists()


@pytest.mark.parametrize(
    "command, option",
    [
        ("check-materials", "--ray-rate"),
        ("sample-materials", "--ray-rate"),
        ("sample-materials", "--design-band"),
        ("simulate-early", "--design-band"),
        ("simulate-hybrid", "--design-band"),
        ("simulate-hybrid", "--wave-band"),
    ],
)
@pytest.mark.parametrize("first, second", [(0, 1), (1, 0), (0, 0)])
def test_repeated_grid_rejected_before_loading_extras(
    command: str, option: str, first: int, second: int, tmp_path: Path
) -> None:
    profile = SEDAN.parents[1] / "materials/illustrative_cabin.json"
    output = tmp_path / ("array.h5" if command.startswith("simulate-") else "draw.json")
    args = [sys.executable, "-S", "-m", "cabinrir", command]
    if command.startswith("simulate-"):
        args.extend([str(SEDAN), "--materials"])
    args.append(str(profile))
    if command != "check-materials":
        args.extend(["--seed", "7", "--output", str(output)])
    if command == "simulate-hybrid":
        args.extend(["--trial", str(tmp_path)])
    values = {
        "--ray-rate": [("48000",), ("16000",)],
        "--design-band": [("200", "7000"), ("500", "4000")],
        "--wave-band": [("200", "2000"), ("500", "2000")],
    }[option]
    result = subprocess.run(
        [*args, option, *values[first], option, *values[second]],
        cwd=SEDAN.parents[2] / "src",
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and not result.stdout and not output.exists()
    error = result.stderr.splitlines()[-1]
    assert option in error and "only once" in error


@pytest.mark.parametrize(
    "option, command",
    [
        ("--air", "compare-sweeps a.csv b.csv --air 1.202 343.24 --air 1.204 343"),
        (
            "--absorption-band",
            "check-materials p.json --absorption-band octave normal --absorption-band octave diffuse",
        ),
        (
            "--front-air-m",
            "compare-sweeps a.csv b.csv --air 1.202 343.24 --front-air-m 0 --front-air-m=.005",
        ),
        (
            "--plane-tolerance-m",
            "check-materials p.json --response carpet --compare-impedance a.csv --air 1.204 343 "
            "--plane-tolerance-m .005 --plane-tolerance-m 0",
        ),
        (
            "--max-reflection-error",
            "fit-impedance p.json carpet a.csv --air 1.204 343 --source-id run "
            "--kind illustrative --reference test --conditions synthetic --output fit.json "
            "--max-reflection-error .10 --max-reflection-error=.15",
        ),
        ("--seed", "build-shell v.json --seed 0 --seed 0"),
    ],
)
def test_repeated_single_value_option(
    option: str, command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cabinrir.__main__ import main

    monkeypatch.setattr(sys, "argv", ["cabinrir", *command.split()])
    with pytest.raises(SystemExit) as exc:
        main()
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out
    error = result.err.splitlines()[-1]
    assert option in error and "only once" in error


@pytest.fixture
def materials(tmp_path: Path) -> Path:
    pytest.importorskip("numpy")
    from cabinrir.surfaces import SURFACE_TAGS

    source = dict(kind="illustrative", reference="Synthetic example", conditions="Test only")
    limited = dict(source, frequency_range_hz=[125, 8000])
    foam = dict(type="miki", flow_resistivity=10000, thickness=0.08)
    row = dict(model=foam, model_source="base", scattering=0.2, scattering_source="base")
    surfaces = dict.fromkeys(SURFACE_TAGS, row)
    surfaces["seat_leather"] = dict(
        row,
        model=dict(type="limp_membrane", surface_mass=0.5, backing=foam),
        backing_source="cushion",
        scattering_source="scatter",
    )
    path = tmp_path / "synthetic.json"
    sources = dict(base=source, cushion=limited, scatter=limited)
    path.write_text(json.dumps(dict(sources=sources, surfaces=surfaces)), encoding="utf-8")
    return path


def test_check_materials_lists_sources_without_a_grid(materials: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cabinrir", "check-materials", str(materials)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "seat_leather | base | cushion | scatter" in result.stdout
    assert "base | illustrative | unknown" in result.stdout
    for key in ("cushion", "scatter"):
        assert f"{key} | illustrative | [125, 8000]" in result.stdout
    assert "seat_leather | (100, 10000) | [125, 8000]" in result.stdout
    assert "All surfaces | (100, 10000) | [125, 8000]" in result.stdout


def _check_materials(monkeypatch: pytest.MonkeyPatch, path: Path, *args: str) -> None:
    from cabinrir.__main__ import main

    monkeypatch.setattr(sys, "argv", ["cabinrir", "check-materials", str(path), *args])
    main()


@pytest.mark.parametrize(
    "tag,partner", [("seat_leather", "seat_fabric"), ("glass_side_rear", "glass_windshield")]
)
def test_response_accepts_one_complete_zone(
    materials: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tag: str,
    partner: str,
) -> None:
    data = json.loads(materials.read_text())
    args = ("--response", tag, "--frequencies", "1000")
    _check_materials(monkeypatch, materials, *args)
    full = capsys.readouterr().out
    rows = data["surfaces"]
    data["surfaces"] = {key: rows[key] for key in (tag, partner)}
    materials.write_text(json.dumps(data))
    _check_materials(monkeypatch, materials, *args)
    assert capsys.readouterr().out == full
    for check in ((), ("--coefficients", "--frequencies", "1000")):
        with pytest.raises(SystemExit, match="2"):
            _check_materials(monkeypatch, materials, *check)
        assert "missing surface" in capsys.readouterr().err

    for invalid, reason in (
        ({tag: rows[tag]}, partner),
        ({**data["surfaces"], "occupant": rows["occupant"]}, "unselected"),
        ({tag: rows[tag], partner: dict(rows[partner], model_source="missing")}, "unknown source"),
    ):
        materials.write_text(json.dumps(dict(data, surfaces=invalid)))
        with pytest.raises(SystemExit, match="2"):
            _check_materials(monkeypatch, materials, *args)
        result = capsys.readouterr()
        assert not result.out and reason in result.err and result.err.count(str(materials)) == 1


def test_profile_limits_before_selecting_frequencies(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    profiles = SEDAN.parents[1] / "materials"
    _check_materials(monkeypatch, profiles / "illustrative_cabin.json")
    text = capsys.readouterr().out
    assert "carpet | unspecified | unspecified" in text
    assert "headliner | (149.89, 14989) | (149.89, 14989)" in text
    assert "All surfaces | (160, 12000) | (160, 12000)" in text

    comparison = profiles / "trim_comparison.json"
    _check_materials(monkeypatch, comparison)
    text = capsys.readouterr().out
    assert "headliner | (1320, 48000) | [1500, 4000]" in text
    assert "All surfaces | (1320, 12000) | [1500, 4000]" in text
    _check_materials(monkeypatch, comparison, "--frequencies", "1500", "4000")
    assert "Model limits" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "fit,expected",
    [
        ((80, 100), "none"),
        ((100, 9000), "(100, 9000]"),
        ((200, 10000), "[200, 10000)"),
        ((10000, 12000), "none"),
    ],
)
def test_fitted_termination_behind_a_facing(
    materials: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fit: tuple[int, int],
    expected: str,
) -> None:
    data = json.loads(materials.read_text())
    face = data["surfaces"]["seat_leather"]["model"]
    face["backing"] = dict(
        type="porous_stack",
        layers=[face["backing"]],
        termination=dict(type="passive_impedance", branches=[[0, 400, 0]], frequency_range_hz=fit),
    )
    materials.write_text(json.dumps(data))
    _check_materials(monkeypatch, materials)
    text = capsys.readouterr().out
    assert f"seat_leather | {expected} |" in text
    assert f"All surfaces | {expected} |" in text


def test_backing_and_scattering_bands_share_just_one_frequency(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(materials.read_text())
    data["sources"]["cushion"]["frequency_range_hz"] = [125, 1000]
    data["sources"]["scatter"]["frequency_range_hz"] = [1000, 8000]
    materials.write_text(json.dumps(data))
    _check_materials(monkeypatch, materials)
    assert "All surfaces | (100, 10000) | [1000, 1000]" in capsys.readouterr().out
    _check_materials(monkeypatch, materials, "--frequencies", "1000")
    assert "Checked all surfaces at 1000 Hz" in capsys.readouterr().out


def test_incompatible_headliner_leaves_no_common_band(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Cameron (2011), p. 23. Deliberately misuse an assembly value as one layer.
    data = json.loads(materials.read_text())
    data["surfaces"]["headliner"]["model"]["flow_resistivity"] = 6_120_000
    materials.write_text(json.dumps(data))
    _check_materials(monkeypatch, materials)
    text = capsys.readouterr().out
    assert "headliner | (61200, 6120000) | (61200, 6120000)" in text
    assert "All surfaces | none | none" in text
    with pytest.raises(SystemExit) as exc:
        _check_materials(monkeypatch, materials, "--frequencies", "1000")
    assert exc.value.code == 2
    assert "headliner model at 1000 Hz (Miki requires" in capsys.readouterr().err


def test_absorption_band_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    profile = SEDAN.parents[1] / "materials/illustrative_cabin.json"
    args = "--response carpet --absorption-band octave normal --frequencies 2000 500".split()
    _check_materials(monkeypatch, profile, *args)
    text = capsys.readouterr().out
    assert "Ideal octave | normal" in text and "Re Z" not in text
    first, second = [line.split(" | ") for line in text.splitlines()[-2:]]
    assert first[0] == "2000" and second[0] == "500"
    assert list(map(float, second[1:])) == pytest.approx(
        [500 / 2**0.5, 500 * 2**0.5, 257, 0.236322, 0.168367, 0.334352], abs=1e-6
    )
    # A later band that crosses the Miki lower limit invalidates the entire report.
    for command, error in (
        ("--response headliner --frequencies 1000 200", "Miki"),
        ("--coefficients --frequencies 500", "requires --response"),
        ("--response carpet --compare-absorption missing.csv", "missing.csv"),
        ("--response carpet --compare-impedance missing.csv", "requires --response"),
    ):
        with pytest.raises(SystemExit) as exc:
            _check_materials(
                monkeypatch, profile, *command.split(), "--absorption-band", "octave", "normal"
            )
        result = capsys.readouterr()
        assert exc.value.code == 2 and not result.out and error in result.err


@pytest.mark.parametrize(
    "incidence,low,high",
    [
        ("normal", 0.412863, 1.0),
        ("diffuse", 0.411708, 0.994929),
        ("extended-diffuse", 0.616526, 0.990695),
    ],
)
def test_band_passive_load_keeps_the_saved_response(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    incidence: str,
    low: float,
    high: float,
) -> None:
    pytest.importorskip("numpy")
    profile = SEDAN.parents[1] / "materials/illustrative_cabin.json"
    args = ("--response", "headliner", "--frequencies", "4000", "--absorption-band", "third-octave")
    _check_materials(monkeypatch, profile, *args, incidence)
    original = capsys.readouterr().out.splitlines()[-1]
    _check_materials(monkeypatch, profile, *args, incidence, "--fixed-layers", "1")
    text = capsys.readouterr().out
    assert "Passive load after layer 1 | Independent at each frequency and angle" in text
    assert "Passive min | Passive max" in text
    row, minimum, maximum = text.splitlines()[-1].rsplit(" | ", 2)
    assert row == original
    assert [float(minimum), float(maximum)] == pytest.approx([low, high], abs=1e-6)


def test_band_backing_rejects_sweep_options_and_invalid_layers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    profile = SEDAN.parents[1] / "materials/illustrative_cabin.json"
    args = "--frequencies 4000 --absorption-band third-octave diffuse --fixed-layers".split()
    for tag, values, error in (
        ("headliner", "1 --gap-range-m 0 0.05", "--gap-range-m"),
        ("headliner", "1 --max-reflection-error 0.1", "--max-reflection-error"),
        ("headliner", "1 --acquisition-log runs.csv", "--acquisition-log"),
        ("headliner", "2", "at most 1"),
        ("door_panel", "1", "requires a porous"),
    ):
        with pytest.raises(SystemExit) as exc:
            _check_materials(monkeypatch, profile, "--response", tag, *args, *values.split())
        result = capsys.readouterr()
        assert exc.value.code == 2 and not result.out and error in result.err


def test_jca_air_in_response_and_coefficients(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    from cabinrir.materials import Air, load_material_profile

    path = SEDAN.parents[1] / "materials/illustrative_cabin.json"
    carpet = load_material_profile(path).surfaces["carpet"]
    air = Air(rho0=1.22, c0=339, viscosity=1.95e-5, prandtl=0.72, gamma=1.39)
    args = "--air 1.22 339 --air-transport 1.95e-5 0.72 1.39 --frequencies 1000".split()
    description = "1.22 kg/m³ | 339.0 m/s | viscosity 1.95e-05 Pa·s | Prandtl 0.72 | gamma 1.39"
    _check_materials(monkeypatch, path, "--response", "carpet", *args)
    out = capsys.readouterr().out
    assert description in out
    z = carpet.model.surface_impedance([1000], air=air)[0]
    assert complex(*map(float, out.splitlines()[-1].split(" | ")[1:3])) == pytest.approx(z)

    _check_materials(monkeypatch, path, "--coefficients", *args)
    out = capsys.readouterr().out
    assert description in out
    row = next(line for line in out.splitlines() if line.startswith("carpet | carpet |"))
    assert list(map(float, row.split(" | ")[3:5])) == pytest.approx(
        [carpet.model.absorption([1000], air=air)[0], carpet.diffuse_absorption([1000], air=air)[0]]
    )


def test_response_matched_resistance_isolated_from_other_bands(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(materials.read_text(encoding="utf-8"))
    door = data["surfaces"]["door_panel"]
    door["model"] = dict(type="resistive", resistance=412.972)
    door["scattering_source"] = "scatter"
    materials.write_text(json.dumps(data), encoding="utf-8")
    # Other Miki layers and the door's own scattering source exclude 100 Hz.
    _check_materials(monkeypatch, materials, "--response", "door_panel", "--frequencies", "100")
    out = capsys.readouterr().out
    assert "door_panel | resistive | Normal incidence before scattering" in out
    assert "Z0 = 412.972 Pa·s/m" in out and "unknown (unchecked)" in out
    assert "seat_leather" not in out and "scatter |" not in out
    assert out.splitlines()[-1] == "100 | 412.972 | 0 | 0 | 0 | 1"

    # The same source must constrain the query if it also supplies the resistance.
    door["model_source"] = "scatter"
    materials.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit):
        _check_materials(monkeypatch, materials, "--response", "door_panel", "--frequencies", "100")
    assert "door_panel source 'scatter'" in capsys.readouterr().err


def test_response_complex_pressure_and_backing_sources(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    from cabinrir.materials import MikiModel

    data = json.loads(materials.read_text(encoding="utf-8"))
    data["sources"]["cushion"].update(reference="Foam study", conditions="Rigid wall")
    materials.write_text(json.dumps(data), encoding="utf-8")
    grid = [8000, 125, 8000]
    _check_materials(
        monkeypatch, materials, "--response", "seat_leather", "--frequencies", *map(str, grid)
    )
    out = capsys.readouterr().out
    _check_materials(
        monkeypatch,
        materials,
        "--response",
        "seat_leather",
        "--frequencies",
        "8000",
        "125",
        "--frequencies",
        "8000",
    )
    assert capsys.readouterr().out == out
    assert "Model source | base" in out and "Synthetic example" in out and "Test only" in out
    assert "Backing source | cushion" in out and "[125, 8000] Hz" in out
    assert "Foam study" in out and "Rigid wall" in out
    # The membrane adds mass reactance. Scattering does not attenuate R here.
    z = MikiModel(10000, 0.08).surface_impedance(grid) + 2j * np.pi * 0.5 * np.array(grid)
    r = (z - 412.972) / (z + 412.972)
    expected = np.column_stack((grid, z.real, z.imag, r.real, r.imag, 1 - abs(r) ** 2))
    rows = [line.split("|") for line in out.splitlines()[-len(grid) :]]
    np.testing.assert_allclose(np.array(rows, dtype=float), expected, rtol=1e-8)


@pytest.mark.parametrize(
    "args, message",
    [
        (["missing", "--frequencies", "500"], "invalid choice"),
        (["carpet"], "requires --frequencies"),
        (["carpet", "--ray-rate", "16000"], "requires --frequencies"),
        (["carpet", "--frequencies", "0"], "positive"),
        (["carpet", "--frequencies", "500", "100"], "carpet model at 100 Hz (Miki"),
        (["seat_leather", "--frequencies", "124.9"], "source 'cushion'"),
        (["seat_leather", "--frequencies", "124.9", "--frequencies", "500"], "source 'cushion'"),
    ],
)
def test_response_errors_before_output(
    materials: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as error:
        _check_materials(monkeypatch, materials, "--response", *args)
    captured = capsys.readouterr()
    assert error.value.code == 2 and message in captured.err and not captured.out


def _sweep_metrics(out: str) -> dict[str, list[float]]:
    assert "Metric | RMS | Peak | Peak Hz" in out
    rows = [line.split(" | ") for line in out.splitlines() if line.startswith("abs(")]
    return {name: list(map(float, values)) for name, *values in rows}


def test_impedance_sweep_matches_resistor_and_weights_each_row_equally(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(materials.read_text(encoding="utf-8"))
    door = data["surfaces"]["door_panel"]
    door["model"] = dict(type="resistive", resistance=375)
    door["scattering_source"] = "scatter"  # Excludes 100 Hz, irrelevant for pressure.
    materials.write_text(json.dumps(data), encoding="utf-8")
    args = ("--response", "door_panel", "--air", "1.25", "300")
    _check_materials(monkeypatch, materials, *args, "--frequencies", "100")
    assert capsys.readouterr().out.splitlines()[-1] == "100 | 375 | 0 | 0 | 0 | 1"

    sweep = materials.with_suffix(".csv")
    sweep.write_bytes(b"100,375,0\r\n")
    _check_materials(monkeypatch, materials, *args, "--compare-impedance", str(sweep))
    out = capsys.readouterr().out
    assert hashlib.sha256(sweep.read_bytes()).hexdigest() in out
    assert "Z0 = 375 Pa·s/m" in out and "unknown (unchecked)" in out
    assert "Required facing" not in out
    assert list(_sweep_metrics(out).values()) == [[0, 0, 100]] * 3

    # R = 0, (1+2j)/5, -1/2. Peak impedance and reflection errors occur on different rows.
    sweep.write_bytes(b"100,375,0\n101,375,375\n1700,125,0\n")
    _check_materials(monkeypatch, materials, *args, "--compare-impedance", str(sweep))
    metrics = _sweep_metrics(capsys.readouterr().out)
    assert metrics["abs(ΔZ) (Pa·s/m)"] == pytest.approx([((375**2 + 250**2) / 3) ** 0.5, 375, 101])
    assert metrics["abs(ΔR)"] == pytest.approx([0.15**0.5, 0.5, 1700])
    assert metrics["abs(Δ(1-|R|²))"] == pytest.approx([((0.2**2 + 0.25**2) / 3) ** 0.5, 0.25, 1700])

    # Same complex sweep in units of the measurement air's 375 Pa·s/m.
    sweep.write_bytes(b"100,1,0\r\n101,1,1\r\n1700,0.3333333333333333,0\r\n")
    _check_materials(
        monkeypatch, materials, *args, "--compare-impedance", str(sweep), "--normalized"
    )
    out = capsys.readouterr().out
    assert "Z/Z0" in out and "Z0 = 375 Pa·s/m" in out
    assert hashlib.sha256(sweep.read_bytes()).hexdigest() in out
    assert _sweep_metrics(out) == metrics

    # Same three points as complex pressure ratios, including a matched load.
    sweep.write_bytes(b"100,0,0\n101,0.2,0.4\n1700,-0.5,0\n")
    _check_materials(
        monkeypatch, materials, *args, "--compare-impedance", str(sweep), "--reflection"
    )
    out = capsys.readouterr().out
    assert "complex pressure reflection R" in out
    assert hashlib.sha256(sweep.read_bytes()).hexdigest() in out
    assert _sweep_metrics(out) == metrics
    assert "Peak |ΔR|" not in out

    # The limit is inclusive and uses the peak complex reflection error.
    compare = (*args, "--compare-impedance", str(sweep), "--reflection")
    _check_materials(monkeypatch, materials, *compare, "--max-reflection-error", "0.5")
    normal = capsys.readouterr().out
    assert normal.startswith(out) and "Peak |ΔR| 0.5 at 1700 Hz" in normal
    assert "cos(theta)" not in normal


def test_pressure_velocity_from_incident_and_reflected_waves(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    # A known, real face reflection. At a plane upstream the incident and
    # reflected pressures acquire opposite phases. Velocity reverses on reflection.
    data = json.loads(materials.read_bytes())
    data["surfaces"]["door_panel"]["model"] = dict(type="resistive", resistance=1125)
    materials.write_text(json.dumps(data), encoding="utf-8")
    f = np.array([500, 1000, 1500])
    phase = 2j * np.pi * f * 0.075 / 300
    drive = np.array([1j, 0.5 - 0.5j, -1 + 0.25j])
    incident = drive * np.exp(phase)
    reflected = 0.5 * drive * np.exp(-phase)
    p = incident + reflected
    u = (incident - reflected) / 375
    sweep = materials.with_suffix(".csv")
    np.savetxt(sweep, np.column_stack((f, p.real, p.imag, u.real, u.imag)), delimiter=",")
    args = ("--response", "door_panel", "--compare-impedance", str(sweep), "--air", "1.25", "300")
    _check_materials(monkeypatch, materials, *args, "--pressure-velocity")
    assert _sweep_metrics(capsys.readouterr().out)["abs(ΔR)"][1:] == [1, 1000]
    _check_materials(monkeypatch, materials, *args, "--pressure-velocity", "--front-air-m", "0.075")
    report = capsys.readouterr().out
    assert "Z = p/u" in report and "into the material" in report
    assert hashlib.sha256(sweep.read_bytes()).hexdigest() in report
    assert _sweep_metrics(report)["abs(ΔR)"][1] < 1e-14


@pytest.mark.parametrize("option", ["--compare-impedance", "--compare-absorption"])
@pytest.mark.parametrize(
    "runs",
    [
        ("match", "near"),
        ("over", "match"),
        ("match", "over"),
        ("missing", "match"),
        ("invalid", "over", "match"),
    ],
)
def test_saved_model_checks_every_file_in_order(
    materials: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
    runs: tuple[str, ...],
) -> None:
    # The model has R = 0.5 and α = 0.75. Each file has its own frequency grid.
    data = json.loads(materials.read_bytes())
    data["surfaces"]["door_panel"]["model"] = dict(type="resistive", resistance=1125)
    materials.write_text(json.dumps(data), encoding="utf-8")
    args = ["--response", "door_panel", "--air", "1.25", "300", "--max-reflection-error", "0.15"]
    if option == "--compare-impedance":
        args.append("--reflection")
        rows = {"match": "500,0.5,0", "near": "600,0.4,0", "over": "700,0,0"}
        passed = "meets the limit"
    else:
        header = "Hz,alpha_min,alpha_max\n"
        rows = {
            "match": header + "500,0.75,0.75",
            "near": header + "600,0.84,0.84",
            "over": header + "700,1,1",
        }
        passed = "not ruled out"
    expected = []
    for run in runs:
        path = materials.with_name(f"{run}.csv")
        args.extend([option, str(path)])
        expected.append(str(path))
        if run != "missing":
            path.write_text(rows.get(run, "invalid") + "\n", encoding="utf-8")
        if run in rows:
            expected.append(hashlib.sha256(path.read_bytes()).hexdigest())
            expected.append("exceeds the limit" if run == "over" else passed)
        elif run == "invalid":
            expected.append("line 1")

    failures = sum(run not in {"match", "near"} for run in runs)
    if failures == 0:
        _check_materials(monkeypatch, materials, *args)
        result = capsys.readouterr()
        assert not result.err
        report = result.out
    else:
        with pytest.raises(SystemExit) as exc:
            _check_materials(monkeypatch, materials, *args)
        result = capsys.readouterr()
        assert exc.value.code == 2 and not result.out
        report = result.err
        assert f"{failures} of {len(runs)} comparisons failed" in report
    for detail in expected:
        assert detail in report
        report = report.split(detail, 1)[1]


def test_saved_model_air_values_reproduce_the_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    profile = SEDAN.parents[1] / "materials/illustrative_cabin.json"
    sweep = tmp_path / "carpet.csv"
    # Synthetic point just above the limit. Rounding the air to six digits reverses it.
    sweep.write_bytes(b"8000,333.4336,108.3001\n")
    args = ("--response", "carpet", "--compare-impedance", str(sweep))
    args += ("--max-reflection-error", "0.05")
    _check_materials(monkeypatch, profile, *args, "--air", "1.15", "350")
    assert "meets the limit 0.05" in capsys.readouterr().out

    with pytest.raises(SystemExit) as error:
        _check_materials(monkeypatch, profile, *args, "--air", "1.149999", "350.0004")
    report = capsys.readouterr().err
    assert error.value.code == 2 and "exceeds the limit 0.05" in report
    assert "Air | 1.149999 kg/m³ | 350.0004 m/s | Z0 = 402.5001099996 Pa·s/m" in report


def test_saved_model_exceeds_the_limit_only_at_oblique_incidence(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(materials.read_bytes())
    data["surfaces"]["door_panel"]["model"] = dict(type="resistive", resistance=37500)
    materials.write_text(json.dumps(data), encoding="utf-8")
    sweep = materials.with_suffix(".csv")
    # A quarter wave of air inverts the normalized face resistance of 25.
    sweep.write_bytes(b"500,0.04,0\n")
    original = {path: path.read_bytes() for path in (materials, sweep)}
    args = ("--response", "door_panel", "--compare-impedance", str(sweep))
    args += ("--normalized", "--air", "1.25", "300", "--front-air-m", "0.15")
    limit = ("--max-reflection-error", "0.15")
    _check_materials(monkeypatch, materials, *args, *limit)
    normal = _sweep_metrics(capsys.readouterr().out)
    assert normal["abs(ΔR)"][1] == pytest.approx(99 / 101 - 24 / 26)

    # The peak occurs at the geometric mean of the two normalized admittances.
    _check_materials(monkeypatch, materials, *args, "--all-angles")
    angular = capsys.readouterr().out
    assert "local reaction" in angular and "at 500 Hz, cos(theta)=0.02" in angular
    assert float(angular.split("Peak |ΔR| ")[1].split()[0]) == pytest.approx(2 / 3)
    assert _sweep_metrics(angular) == normal
    with pytest.raises(SystemExit) as error:
        _check_materials(monkeypatch, materials, *args, "--all-angles", *limit)
    rejected = capsys.readouterr()
    assert error.value.code == 2 and not rejected.out
    assert angular in rejected.err and "exceeds the limit 0.15" in rejected.err
    assert {path: path.read_bytes() for path in materials.parent.iterdir()} == original


@pytest.mark.parametrize("reflection, front", [(0.5, ()), (-0.5, ("--front-air-m", "0.075"))])
def test_plane_tolerance_can_raise_the_saved_model_peak_above_the_limit(
    materials: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reflection: float,
    front: tuple[str, ...],
) -> None:
    import numpy as np

    data = json.loads(materials.read_bytes())
    data["surfaces"]["door_panel"]["model"] = dict(type="resistive", resistance=1125)
    materials.write_text(json.dumps(data), encoding="utf-8")
    # Face R = 0.5. A 75 mm front path reverses its sign at both frequencies.
    sweep = materials.with_suffix(".csv")
    sweep.write_text(f"1000,{reflection},0\n3000,{reflection},0\n", encoding="utf-8")
    args = ("--response", "door_panel", "--compare-impedance", str(sweep))
    args += ("--air", "1.25", "300", "--reflection", *front)
    limit = ("--max-reflection-error", "0.06")
    _check_materials(monkeypatch, materials, *args, *limit)
    nominal = capsys.readouterr().out
    _check_materials(monkeypatch, materials, *args, *limit, "--plane-tolerance-m", "0")
    assert capsys.readouterr().out == nominal

    check = (*args, "--plane-tolerance-m", "0.001")
    _check_materials(monkeypatch, materials, *check)
    report = capsys.readouterr().out
    assert _sweep_metrics(report) == _sweep_metrics(nominal)
    assert "Saved model | Normal incidence | Peak |ΔR|" in report
    peak = report.split("Plane tolerance ±0.001 m | Worst peak |ΔR| ")[1].splitlines()[0]
    assert peak.endswith(" at 3000 Hz")
    assert float(peak.split()[0]) == pytest.approx(np.sin(2 * np.pi * 3000 * 0.001 / 300))
    _check_materials(monkeypatch, materials, *check, "--max-reflection-error", "0.07")
    assert "meets the limit 0.07" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        _check_materials(monkeypatch, materials, *check, *limit)
    rejected = capsys.readouterr()
    assert error.value.code == 2 and not rejected.out
    assert report in rejected.err and "exceeds the limit 0.06" in rejected.err


def test_upstream_sweep_removes_only_the_front_air_path(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    data = json.loads(materials.read_text(encoding="utf-8"))
    data["surfaces"]["door_panel"]["model"] = dict(type="resistive", resistance=1125)
    materials.write_text(json.dumps(data), encoding="utf-8")
    sweep = materials.with_suffix(".csv")
    # Reference 75 mm upstream, at a quarter wavelength at 1000 Hz.
    f = np.array([500, 1000, 1300])
    r = 0.5 * np.exp(-4j * np.pi * f * 0.075 / 300)
    z = (1 + r) / (1 - r)
    np.savetxt(sweep, np.column_stack((f, z.real, z.imag)), delimiter=",")
    args = (
        "--response",
        "door_panel",
        "--air",
        "1.25",
        "300",
        "--compare-impedance",
        str(sweep),
        "--normalized",
    )
    _check_materials(monkeypatch, materials, *args)
    raw = capsys.readouterr().out
    assert _sweep_metrics(raw)["abs(ΔR)"][1:] == [1, 1000]
    assert _sweep_metrics(raw)["abs(Δ(1-|R|²))"][1] < 1e-14
    _check_materials(monkeypatch, materials, *args, "--front-air-m", "0")
    assert capsys.readouterr().out == raw
    _check_materials(monkeypatch, materials, *args, "--front-air-m", "0.075")
    out = capsys.readouterr().out
    assert "0.075 m of lossless air" in out
    assert hashlib.sha256(sweep.read_bytes()).hexdigest() in out
    assert _sweep_metrics(out)["abs(ΔZ) (Pa·s/m)"][1] < 1e-10

    # Remove 70 mm first. The remaining 5 mm aligns all three bins, but
    # that possibility cannot rescue a failed worst-case check.
    with pytest.raises(SystemExit) as exc:
        _check_materials(
            monkeypatch,
            materials,
            *args,
            "--front-air-m",
            "0.07",
            "--plane-tolerance-m",
            "0.01",
            "--max-reflection-error",
            "0.01",
        )
    report = capsys.readouterr().err
    assert exc.value.code == 2 and "exceeds the limit 0.01" in report
    marker = "One shared shift | Peak |ΔR| lower bound 0.0 | At 0.005 m | Peak |ΔR| "
    assert float(report.split(marker)[1].splitlines()[0]) < 1e-14


@pytest.mark.parametrize(
    "sheet",
    [
        dict(type="limp_membrane", surface_mass=0.2),
        dict(type="resistive_facing", specific_resistance=150),
        dict(type="permeable_facing", surface_mass=0.1, specific_resistance=300),
    ],
)
def test_sweep_subtracts_only_the_bare_fit(
    sheet: dict,
    materials: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = json.loads(materials.read_text(encoding="utf-8"))
    backing = dict(type="passive_impedance", branches=[[0, 300, 0]], frequency_range_hz=[500, 2000])
    data["surfaces"]["seat_fabric"]["model"] = dict(**sheet, backing=backing)
    materials.write_text(json.dumps(data), encoding="utf-8")
    sweep = materials.with_suffix(".csv")
    # Z0 = 400. Minimum resistance ties at the endpoints, minimum reactance is interior.
    sweep.write_text("500,0.5,0.5\n1000,1,-0.25\n2000,0.5,0\n", encoding="utf-8")
    args = ("--response", "seat_fabric", "--air", "1.25", "320")
    _check_materials(
        monkeypatch, materials, *args, "--compare-impedance", str(sweep), "--normalized"
    )
    out = capsys.readouterr().out
    assert "Required facing Z = measured Z − backing Z | Minimum (Pa·s/m) | Hz" in out
    assert "Resistance | -100 | 500\nReactance | -100 | 1000" in out
    assert _sweep_metrics(out)["abs(ΔZ) (Pa·s/m)"][1] > 100
    _check_materials(monkeypatch, materials, *args, "--frequencies", "500")
    assert "Required facing" not in capsys.readouterr().out


def test_facing_residual_uses_the_corrected_face_and_measured_air(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    from cabinrir.materials import Air, MikiModel

    air = Air(rho0=1.25, c0=300)
    f = np.array([500, 1000])
    z = MikiModel(10000, 0.08).surface_impedance(f, air=air) + [120 + 80j, 140 + 20j]
    r = (z - air.z0) / (z + air.z0) * np.exp(-4j * np.pi * f * 0.075 / air.c0)
    sweep = materials.with_suffix(".csv")
    np.savetxt(sweep, np.column_stack((f, r.real, r.imag)), delimiter=",")
    _check_materials(
        monkeypatch,
        materials,
        "--response",
        "seat_leather",
        "--air",
        "1.25",
        "300",
        "--compare-impedance",
        str(sweep),
        "--reflection",
        "--front-air-m",
        "0.075",
    )
    assert "Resistance | 120 | 500\nReactance | 20 | 1000" in capsys.readouterr().out


def test_fixed_screen_counts_only_explicit_layers_and_keeps_the_saved_load(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(materials.read_bytes())
    seat = data["surfaces"]["seat_fabric"]
    foam = seat["model"]
    seat["backing_source"] = "cushion"
    # Z0 = 400. The saved backing gives a perfect match. A cavity cannot supply resistance.
    fit = dict(type="passive_impedance", branches=[[0, 200, 0]], frequency_range_hz=[500, 2000])
    screen = dict(type="resistive_facing", specific_resistance=200, backing=fit)
    seat["model"] = screen
    materials.write_text(json.dumps(data))
    sweep = materials.with_suffix(".csv")
    sweep.write_text("1000,400,0\n")
    args = ("--response", "seat_fabric", "--air", "1.25", "320", "--compare-impedance", str(sweep))
    _check_materials(monkeypatch, materials, *args, "--fixed-layers", "1")
    out = capsys.readouterr().out
    assert "Complex R | 0/1" in out and "Complex R with rigid-backed air gap | 1/1" in out
    assert "Resistance | 200 | 1000" in out and _sweep_metrics(out)["abs(ΔZ) (Pa·s/m)"][1] == 0
    with pytest.raises(SystemExit):
        _check_materials(monkeypatch, materials, *args, "--fixed-layers", "2")
    assert "at most 1" in capsys.readouterr().err

    screen["backing"] = dict(
        type="porous_stack",
        layers=[foam, dict(type="air_layer", thickness=0.01), foam],
        air_gap=0.02,
    )
    materials.write_text(json.dumps(data))
    _check_materials(monkeypatch, materials, *args, "--fixed-layers", "4")
    assert "Passive load after layer 4" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _check_materials(monkeypatch, materials, *args, "--fixed-layers", "5")
    assert "at most 4" in capsys.readouterr().err
    sweep.write_text("1000,400,0\n8100,400,0\n")
    with pytest.raises(SystemExit):
        _check_materials(monkeypatch, materials, *args, "--fixed-layers", "1")
    result = capsys.readouterr()
    assert not result.out and "cushion" in result.err and "outside" in result.err


def test_passive_backing_with_one_plane_shift_keeps_the_saved_model_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    roof = SEDAN.parents[1] / "examples/layered_headliner.json"
    sweep = tmp_path / "roof.csv"
    # Approximate in-car readings from Aretz Fig. 9.11. Keep the blanket and screen.
    sweep.write_text("1000,3.4,-4.4\n2000,0.6,-2.4\n", encoding="utf-8")
    args = ("--response", "headliner", "--normalized", "--air", "1.204", "343")
    args += ("--compare-impedance", str(sweep), "--fixed-layers", "2")
    _check_materials(monkeypatch, roof, *args)
    nominal = capsys.readouterr().out
    assert "Complex R | 1/2" in nominal and "Passive load | Shared shift" not in nominal
    _check_materials(monkeypatch, roof, *args, "--plane-tolerance-m", "0")
    assert capsys.readouterr().out == nominal

    for distance, expected in [(0.001, 0.11202924), (0.002, 0.05190382), (0.005, 0.0)]:
        check = (*args, "--plane-tolerance-m", str(distance), "--max-reflection-error", "0.1")
        with pytest.raises(SystemExit) as error:
            _check_materials(monkeypatch, roof, *check)
        result = capsys.readouterr()
        assert error.value.code == 2 and not result.out
        assert "Peak exceeds the limit 0.1" in result.err
        assert _sweep_metrics(result.err) == _sweep_metrics(nominal)
        line = next(
            s for s in result.err.splitlines() if s.startswith("Passive load | Shared shift")
        )
        lower = float(line.split("lower bound ")[1].split()[0])
        tested = float(line.split()[-1])
        assert lower == pytest.approx(expected, abs=1e-7)
        assert lower <= tested <= lower + 1e-7
        assert 0 < float(line.split("At ")[1].split()[0]) <= distance


def test_fixed_layers_use_corrected_face_and_keep_full_model_errors(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    from cabinrir.materials import Air, MikiModel, load_material_profile

    data = json.loads(materials.read_text(encoding="utf-8"))
    data["surfaces"]["carpet"]["model"] = dict(
        type="porous_stack",
        layers=[
            dict(type="miki", flow_resistivity=4000, thickness=0.045),
            dict(type="miki", flow_resistivity=21000, thickness=0.032),
        ],
        air_gap=0.020,
    )
    materials.write_text(json.dumps(data), encoding="utf-8")
    # Only the first layer is present in the measurement, directly on a rigid wall.
    air = Air(rho0=1.25, c0=300)
    f = np.array([500, 1000, 1500])
    z = MikiModel(4000, 0.045).surface_impedance(f, air=air)
    r = (z - air.z0) / (z + air.z0) * np.exp(-4j * np.pi * f * 0.075 / air.c0)
    sweep = materials.with_suffix(".csv")
    np.savetxt(sweep, np.column_stack((f, r.real, r.imag)), delimiter=",")
    common = ("--response", "carpet", "--air", "1.25", "300", "--compare-impedance", str(sweep))
    args = (*common, "--reflection", "--front-air-m", "0.075")
    _check_materials(monkeypatch, materials, *args)
    reference = capsys.readouterr().out
    assert "Passive load" not in reference
    for count in ("1", "2"):
        _check_materials(monkeypatch, materials, *args, "--fixed-layers", count)
        out = capsys.readouterr().out
        assert _sweep_metrics(out) == _sweep_metrics(reference)
        assert f"Passive load after layer {count}" in out
        assert "One rigid-backed air gap" not in out
        if count == "1":
            assert "Complex R | 0/3 | 0 | 0 | —" in out
            assert "Complex R with rigid-backed air gap | 0/3 | 0 | 0 | —" in out
        else:
            assert "Complex R | 3/3" in out and "Magnitude only | 3/3" in out
            row = next(line for line in out.splitlines() if line.startswith("Complex R |"))
            peak, hz = row.split(" | ")[-2:]
            assert float(peak) == pytest.approx(0.30409764) and hz == "1500"

    def gap_bound(report: str) -> float:
        row = next(line for line in report.splitlines() if line.startswith("One rigid-backed"))
        return float(row.split("lower bound ")[1].split()[0])

    # A free passive load could match the sweep, but the saved backing fails.
    fixed = ("--fixed-layers", "1", "--gap-range-m")
    with pytest.raises(SystemExit) as error:
        _check_materials(
            monkeypatch, materials, *args, *fixed, "0", "0", "--max-reflection-error", "0.1"
        )
    rejected = capsys.readouterr()
    assert error.value.code == 2 and not rejected.out
    assert "Complex R | 0/3 | 0 | 0 | —" in rejected.err
    assert gap_bound(rejected.err) == pytest.approx(0, abs=1e-8)
    assert _sweep_metrics(rejected.err) == _sweep_metrics(reference)
    _check_materials(
        monkeypatch, materials, *args, *fixed, "0", "0", "--plane-tolerance-m", "0.001"
    )
    shifted = capsys.readouterr().out
    assert gap_bound(shifted) == gap_bound(rejected.err)
    assert "Passive load | Shared shift within ±0.001 m | Peak |ΔR| lower bound 0.0 |" in shifted

    # The unmodified saved stack has a dissipative second layer. A free load
    # after the first layer can reproduce it, but a rigid-backed air gap cannot.
    stack = load_material_profile(materials).surfaces["carpet"].model
    z = stack.surface_impedance(f, air=air)
    np.savetxt(sweep, np.column_stack((f, z.real, z.imag)), delimiter=",")
    _check_materials(
        monkeypatch, materials, *common, *fixed, "0.02", "0.02", "--max-reflection-error", "1e-8"
    )
    out = capsys.readouterr().out
    assert "Complex R | 0/3 | 0 | 0 | —" in out
    assert "Complex R with rigid-backed air gap | 3/3" in out
    assert gap_bound(out) == pytest.approx(0.417748, abs=1e-6)
    assert "Peak meets the limit" in out


def test_fixed_layer_count_and_model_errors_before_output(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sweep = materials.with_suffix(".csv")
    sweep.write_text("500,375,0\n", encoding="utf-8")
    args = ("--response", "carpet", "--compare-impedance", str(sweep))
    _check_materials(monkeypatch, materials, *args, "--fixed-layers", "1")
    assert "Passive load after layer 1" in capsys.readouterr().out
    gap = (*args, "--fixed-layers", "1", "--gap-range-m")
    for options, message in (
        (("--fixed-layers", "1"), "requires --response"),
        ((*args, "--fixed-layers", "0"), "must be positive"),
        ((*args, "--fixed-layers", "2"), "at most 1"),
        (("--response", "seat_leather", *args[2:], "--fixed-layers", "1"), "requires a porous"),
        ((*args, "--gap-range-m", "0", "0.06"), "--fixed-layers"),
        (("--response", "carpet", "--fixed-layers", "1", "--gap-range-m", "0", "0"), "--compare"),
        ((*gap, "-0.01", "0"), "--gap-range-m"),
        ((*gap, "0.02", "0.01"), "--gap-range-m"),
        ((*gap, "nan", "0"), "--gap-range-m"),
        ((*gap, "0", "inf"), "--gap-range-m"),
    ):
        with pytest.raises(SystemExit) as error:
            _check_materials(monkeypatch, materials, *options)
        captured = capsys.readouterr()
        assert error.value.code == 2 and message in captured.err and not captured.out


def test_impedance_sweep_detects_phase_change_at_equal_absorption(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    from cabinrir.materials import MikiModel

    f = np.array([125, 500, 8000])
    z = MikiModel(10000, 0.08).surface_impedance(f) + 1j * np.pi * f
    r = (z - 412.972) / (z + 412.972)
    sweep = materials.with_suffix(".csv")
    np.savetxt(sweep, np.column_stack((f, z.real, -z.imag)), delimiter=",")
    _check_materials(
        monkeypatch, materials, "--response", "seat_leather", "--compare-impedance", str(sweep)
    )
    out = capsys.readouterr().out
    assert "Model source | base" in out and "Backing source | cushion" in out
    metrics = _sweep_metrics(out)
    assert metrics["abs(ΔR)"][1] == pytest.approx(2 * abs(r.imag).max())
    assert metrics["abs(Δ(1-|R|²))"][:2] == pytest.approx([0, 0], abs=1e-12)


def test_impedance_sweep_rejects_bad_input_before_output(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(materials.read_text(encoding="utf-8"))
    data["surfaces"]["carpet"]["model_source"] = "scatter"
    materials.write_text(json.dumps(data), encoding="utf-8")
    sweep = materials.with_suffix(".csv")
    compare = ("--compare-impedance", str(sweep))
    query = ("--response", "carpet", *compare)

    def reject(*args: str) -> str:
        with pytest.raises(SystemExit) as error:
            _check_materials(monkeypatch, materials, *args)
        captured = capsys.readouterr()
        assert error.value.code == 2 and not captured.out
        return captured.err

    for bad in (
        "",
        "Hz,Re,Im",
        "500,12",
        "500,12,0,1",
        "nan,1,0",
        "0,1,0",
        "500,inf,0",
        "500,0,0",
        "500,-1,0",
        "500,1,0\n600,1,nan",
        "500,1,0\n500,2,0",
        "500,1,0\n400,1,0",
    ):
        sweep.write_text(bad, encoding="utf-8")
        reject(*query)
    sweep.write_bytes(b"500,375,0\n8001,375,0\n")
    assert "source 'scatter'" in reject(*query)
    assert "source 'cushion'" in reject("--response", "seat_leather", *compare)
    sweep.write_bytes(b"500,375,0\n10000,375,0\n")
    assert "Miki" in reject("--response", "door_panel", *compare)

    sweep.write_bytes(b"500,375,0\n")
    reject(*compare)
    assert "--response" in reject(*compare, "--all-angles")
    assert "--compare-impedance" in reject("--max-reflection-error", "0.1")
    assert "--compare-impedance" in reject(
        "--response", "carpet", "--frequencies", "500", "--all-angles"
    )
    assert "--air" in reject(*query, "--max-reflection-error", "2").splitlines()[-1]
    for bad_limit in ("0", "-0.1", "inf", "nan"):
        assert "finite positive" in reject(
            *query, "--air", "1.204", "343", "--max-reflection-error", bad_limit
        )
    reject("--air", "1", "340", "--frequencies", "500")
    reject(*query, "--air", "0", "340")
    reject(*query, "--air", "1", "inf")
    reject(*query, "--frequencies", "500")
    reject(*query, "--ray-rate", "16000")
    assert "--front-air-m" in reject(*query, "--front-air-m", "0.005")
    assert "--front-air-m" in reject(
        "--front-air-m", "0.005", "--air", "1", "340", "--frequencies", "500"
    )
    for bad_distance in ("nan", "inf", "-0.005"):
        assert "--front-air-m" in reject(*query, "--front-air-m", bad_distance, "--air", "1", "340")
    assert "--normalized" in reject(*query, "--normalized")
    assert "--normalized" in reject("--normalized")
    air = ("--air", "1.25", "300")
    tube = ("--tube-transfer-m", "0.05", "0.075")
    assert "--air" in reject(*query, *tube)
    assert "--compare-impedance" in reject(
        "--response", "carpet", "--frequencies", "500", *air, *tube
    )
    for extra in (tube, ("--front-air-m", "0"), ("--reflection",), ("--pressure-velocity",)):
        assert "--tube-transfer-m" in reject(*query, *air, *tube, *extra)
    for spacing, near in (("0", "0"), ("inf", "0"), ("0.05", "-1"), ("0.05", "nan")):
        assert "--tube-transfer-m" in reject(*query, *air, "--tube-transfer-m", spacing, near)
    tolerance = ("--plane-tolerance-m", "0.001")
    assert "--plane-tolerance-m" in reject(*query, *tolerance)
    assert "--plane-tolerance-m" in reject(
        "--response", "carpet", "--frequencies", "500", *air, *tolerance
    )
    assert "--all-angles" in reject(*query, *air, *tolerance, "--all-angles")
    for bad in ("nan", "inf", "-0.001"):
        assert "--plane-tolerance-m" in reject(*query, *air, "--plane-tolerance-m", bad)
    assert "--normalized" in reject(
        "--response", "carpet", "--frequencies", "500", *air, "--normalized"
    )
    sweep.write_bytes(b"500,1,1e307\n")  # Finite input, overflow on conversion to Pa·s/m.
    assert "line 1" in reject(*query, *air, "--normalized")
    assert "--reflection" in reject(*query, "--reflection")
    assert "--reflection" in reject(*query, *air, "--normalized", "--reflection")
    assert "--reflection" in reject(
        "--response", "carpet", "--frequencies", "500", *air, "--reflection"
    )
    for bad in ("1,0", "-1,0", "0,1", ".6,.8", ".8,.8", "0,nan", "inf,0", "1e308,1e308"):
        sweep.write_text(f"500,0,0\n600,{bad}\n", encoding="utf-8")
        err = reject(*query, *air, "--reflection")
        assert "line 2: expected Hz, Re R, Im R" in err and "|R| < 1" in err
    sweep.write_bytes(b"500,0.35\n")
    assert "Hz, Re R, Im R" in reject(*query, *air, "--reflection")
    paired = "--pressure-velocity"
    assert paired in reject(*query, paired)
    for other in ("--normalized", "--reflection"):
        assert paired in reject(*query, *air, other, paired)
    for bad, message in (
        ("1,0", "expected Hz"),
        ("1,0,0,0", "nonzero"),
        ("nan,1,1,1", "finite pressure"),
        ("1,1,inf,1", "finite pressure"),
        ("1,0,-1,0", "positive resistance"),
        ("0,1,1,0", "positive resistance"),
        # p = 512j * u exactly, but complex division alone rounds Re Z above zero.
        ("0.40625,0.71875,0.00140380859375,-0.00079345703125", "positive resistance"),
        ("1e308,0,1e-10,0", "finite values"),
    ):
        sweep.write_text(f"500,1,0,0.002,0\n600,{bad}\n", encoding="utf-8")
        err = reject(*query, *air, paired)
        assert "line 2: expected Hz, Re p, Im p, Re u, Im u" in err and message in err


def test_material_coefficients_separate_incidence_and_scattering(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from math import log

    data = json.loads(materials.read_text(encoding="utf-8"))
    for tag, s in (("glass_windshield", 0.1), ("glass_side_rear", 0.8)):
        data["surfaces"][tag].update(model=dict(type="resistive", resistance=375), scattering=s)
    materials.write_text(json.dumps(data), encoding="utf-8")
    grid = ["--frequencies", "8000", "125", "--frequencies", "8000"]
    _check_materials(monkeypatch, materials, *grid)
    assert "Normal α" not in capsys.readouterr().out
    _check_materials(monkeypatch, materials, "--coefficients", "--air", "1.25", "300", *grid)
    out = capsys.readouterr().out
    assert "Local reaction | 1.25 kg/m³ | 300.0 m/s | Absorption before scattering" in out
    table = out.split("Zone | Surface | Hz | Normal α | Diffuse α | Scattering s\n")[1]
    rows = [line.split(" | ") for line in table.splitlines() if " | " in line]
    assert len(rows) == 27
    for tag in data["surfaces"]:
        group = [row for row in rows if row[1] == tag]
        zone = "glass" if tag.startswith("glass_") else "seats" if tag.startswith("seat_") else tag
        assert [row[0] for row in group] == [zone] * 3
        assert [row[2] for row in group] == ["8000", "125", "8000"]
        for row in group:
            assert float(row[5]) == data["surfaces"][tag]["scattering"]
            if zone == "glass":
                # Matched resistance. Integrate 8 μ²/(1 + μ)² from μ = 0 to 1.
                assert float(row[3]) == 1
                assert float(row[4]) == pytest.approx(12 - 16 * log(2), abs=1e-9)


def test_material_coefficients_check_every_surface_before_reporting(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _check_materials(monkeypatch, materials, "--coefficients", "--ray-rate", "16000")
    out = capsys.readouterr().out
    assert "seats | seat_leather | 8000 |" in out
    with pytest.raises(SystemExit) as exc:
        _check_materials(monkeypatch, materials, "--coefficients", "--frequencies", "500", "124")
    result = capsys.readouterr()
    assert exc.value.code == 2 and "Normal α" not in result.out
    for key in ("cushion", "scatter"):
        assert f"seat_leather source '{key}' excludes 124 Hz" in result.err
    with pytest.raises(SystemExit):
        _check_materials(monkeypatch, materials, "--coefficients", "--ray-rate", "48000")
    result = capsys.readouterr()
    assert "Miki" in result.err and "Normal α" not in result.out


def test_material_grid_coverage(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cabinrir.surfaces import SURFACE_TAGS

    # Declared ranges include both endpoints. Omitted ranges impose no constraint.
    _check_materials(monkeypatch, materials, "--frequencies", "125", "8000")
    single = capsys.readouterr().out
    _check_materials(monkeypatch, materials, "--frequencies", "125", "--frequencies", "8000")
    assert capsys.readouterr().out == single
    _check_materials(monkeypatch, materials, "--ray-rate", "16000")
    assert "125, 250, 500, 1000, 2000, 4000, 8000 Hz" in capsys.readouterr().out
    # Both declarations can fail even when every Miki layer is in range.
    with pytest.raises(SystemExit):
        _check_materials(monkeypatch, materials, "--frequencies", "124.5", "8000.5")
    err = capsys.readouterr().err
    assert "Miki" not in err and err.count("124.5, 8000.5 Hz") == 2
    for args, excluded in [
        (("--frequencies", "100", "10000"), ("100", "10000")),
        (("--frequencies", "100", "--frequencies", "500"), ("100",)),
        (("--ray-rate", "48000"), ("16000",)),
    ]:
        with pytest.raises(SystemExit) as error:
            _check_materials(monkeypatch, materials, *args)
        assert error.value.code != 0
        err = capsys.readouterr().err
        assert "Traceback" not in err
        for tag in SURFACE_TAGS:
            for hz in excluded:
                assert f"{tag} model at {hz} Hz (Miki" in err
        for key in ("cushion", "scatter"):
            assert f"seat_leather source '{key}' excludes {', '.join(excluded)} Hz" in err


def test_material_schema_checked_without_frequencies(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(materials.read_text(encoding="utf-8"))
    del data["sources"]["cushion"]
    materials.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit):
        _check_materials(monkeypatch, materials)
    assert "unknown source 'cushion'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["--frequencies"],
        ["--frequencies", "nan"],
        ["--frequencies", "0"],
        ["--ray-rate", "44100"],
        ["--frequencies", "500", "--ray-rate", "16000"],
        ["--coefficients"],
        ["--coefficients", "--response", "carpet", "--frequencies", "500"],
        ["--coefficients", "--compare-absorption", "data.csv"],
        ["--coefficients", "--front-air-m", "0", "--frequencies", "500"],
        ["--coefficients", "--air", "1.204", "0", "--frequencies", "500"],
    ],
)
def test_invalid_material_grid(
    materials: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        _check_materials(monkeypatch, materials, *args)
    assert error.value.code == 2


def test_material_evaluation_overflow_keeps_other_failures(
    materials: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads(materials.read_text(encoding="utf-8"))
    data["surfaces"]["carpet"]["model"] = dict(
        type="jca",
        porosity=0.98,
        flow_resistivity=15000,
        tortuosity=1.2,
        viscous_length=0.00015,
        thermal_length=1e160,
        thickness=0.03,
    )
    materials.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        _check_materials(monkeypatch, materials, "--frequencies", "100")
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "carpet model at 100 Hz" in message and "headliner model at 100 Hz" in message


def test_render_mics_without_extras(tmp_path: Path) -> None:
    output = tmp_path / "recording.wav"
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "cabinrir",
            "render-mics",
            "array.h5",
            "input.wav",
            "--output",
            str(output),
        ],
        cwd=SEDAN.parents[2] / "src",
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and ".[rendering]" in result.stderr
    assert "Traceback" not in result.stderr and not output.exists()
