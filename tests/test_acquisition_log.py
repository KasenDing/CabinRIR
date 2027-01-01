"""Membership checks for repeat acquisitions, with invented data only."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.materials import load_material_profile

BASE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"


def _log(directory: Path, paths: list[Path]) -> Path:
    log = directory / "record.csv"
    rows = ["run,specimen,mounting,site,setup,sha256"]
    for i, path in enumerate(paths, 1):
        digest = sha256(path.read_bytes()).hexdigest().upper()
        rows.append(f"r{i},panel-2,install-A,roof.3,probe_1,{digest}")
    log.write_bytes(("\ufeff" + "\r\n".join(rows) + "\r\n").encode())
    return log


@pytest.fixture
def measurements(tmp_path: Path) -> list[Path]:
    paths = [tmp_path / name for name in ("primary.csv", "second.csv", "third.csv")]
    for i, path in enumerate(paths):
        path.write_bytes("".join(f"{f},{400 + i},0\n" for f in range(300, 2301, 100)).encode())
    return paths


def _command(monkeypatch: pytest.MonkeyPatch, *args: str | Path) -> None:
    monkeypatch.setattr(sys, "argv", ["cabinrir", *map(str, args)])
    main()


def _fit(
    monkeypatch: pytest.MonkeyPatch, paths: list[Path], log: Path, *destination: str | Path
) -> None:
    pytest.importorskip("scipy")
    repeats = [arg for path in paths[1:] for arg in ("--repeat", path)]
    _command(
        monkeypatch,
        "fit-impedance",
        BASE,
        "headliner",
        paths[0],
        *repeats,
        "--air",
        "1.2",
        "340",
        "--source-id",
        "panel",
        "--kind",
        "illustrative",
        "--reference",
        "Synthetic inputs",
        "--conditions",
        "Rigid support",
        "--max-reflection-error",
        "0.01",
        "--acquisition-log",
        log,
        *destination,
    )


def test_keep_acquisition_identity_without_local_paths(
    measurements: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    log = _log(tmp_path, measurements)
    measurements[1] = measurements[1].rename(tmp_path / "moved.csv")
    _command(
        monkeypatch,
        "compare-sweeps",
        *measurements,
        "--air",
        "1.2",
        "340",
        "--acquisition-log",
        log,
    )
    comparison = capsys.readouterr().out
    output = tmp_path / "profile.json"
    _fit(monkeypatch, measurements, log, "--output", output)
    conditions = load_material_profile(output).sources["panel"].conditions
    for text in (comparison, capsys.readouterr().out, conditions):
        assert sha256(log.read_bytes()).hexdigest() in text
        assert "specimen=panel-2, mounting=install-A, site=roof.3, setup=probe_1" in text
        assert "r1, r2, r3" in text
        for path in measurements:
            assert sha256(path.read_bytes()).hexdigest() in text
    assert not any(path.name in conditions for path in [log, *measurements])
    assert conditions.count("Repeat model peak") == 2


def test_replay_requires_the_original_repeats_even_when_models_match(
    measurements: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    single, full = tmp_path / "single.json", tmp_path / "full.json"
    _fit(monkeypatch, measurements[:1], _log(tmp_path, measurements[:1]), "--output", single)
    log = _log(tmp_path, measurements)
    _fit(monkeypatch, measurements, log, "--output", full)
    capsys.readouterr()
    assert load_material_profile(single).surfaces == load_material_profile(full).surfaces

    # Relocation and JSON whitespace change neither the sweeps nor the saved records.
    measurements[0] = measurements[0].rename(tmp_path / "moved.csv")
    full.write_text(json.dumps(json.loads(full.read_bytes())), encoding="utf-8")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    _fit(monkeypatch, measurements, log, "--verify", full)
    report = capsys.readouterr()
    assert "Fit replay matched" in report.out and not report.err
    assert report.out.count("Repeat model peak") == 2

    with pytest.raises(SystemExit, match="2"):
        _fit(monkeypatch, measurements, log, "--verify", single)
    report = capsys.readouterr()
    assert not report.out and "fit replay differs at sources.panel" in report.err
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    measurements[1].write_bytes(measurements[1].read_bytes().replace(b",401,", b",801,"))
    with pytest.raises(SystemExit, match="2"):
        _fit(monkeypatch, measurements, log, "--verify", full)
    assert "does not match acquisition r2" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        _fit(monkeypatch, measurements, _log(tmp_path, measurements), "--verify", full)
    assert "repeat reflection error" in capsys.readouterr().err
    assert full.read_bytes() == before[full]


def test_replay_checks_the_whole_profile_without_writing(
    measurements: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _log(tmp_path, measurements)
    saved, missing = tmp_path / "saved.json", tmp_path / "missing.json"
    _fit(monkeypatch, measurements, log, "--output", saved)
    capsys.readouterr()

    def reject(*options: str | Path) -> str:
        previous = saved.read_bytes()
        with pytest.raises(SystemExit, match="2"):
            _fit(monkeypatch, measurements, log, *options)
        result = capsys.readouterr()
        assert not result.out and not missing.exists() and saved.read_bytes() == previous
        return result.err

    assert "--verify" in reject()
    assert "--output" in reject("--verify", saved, "--output", missing)
    assert "only once" in reject("--verify", missing, "--verify", saved)
    assert str(missing) in reject("--verify", missing)
    data = json.loads(saved.read_bytes())
    data["surfaces"]["headliner"]["model"]["branches"][0][1] += 1e-10
    data["surfaces"]["carpet"]["scattering"] = 0.5
    data["sources"]["other"] = data["sources"]["panel"]
    saved.write_text(json.dumps(data), encoding="utf-8")
    error = reject("--verify", saved)
    for record in ("surfaces.headliner", "surfaces.carpet", "sources.other"):
        assert record in error
    saved.write_bytes(b"{}")
    assert "invalid saved profile" in reject("--verify", saved)


def _probe_files(directory: Path, gain: float = 1.0) -> tuple[Path, list[Path]]:
    f = np.arange(500, 4001, 100)
    p = np.exp(-2j * np.pi * f * 0.0003)

    def write(name: str, u: np.ndarray) -> Path:
        path = directory / f"{name}.csv"
        u = gain * u
        np.savetxt(path, np.column_stack((f, p.real, p.imag, u.real, u.imag)), delimiter=",")
        return path

    kd = 2 * np.pi * f * 0.26 / 340
    free = write("free", p * (1 + 1 / (1j * kd)) / 408)
    return free, [write("first", p / 408), write("repeat", p / 410)]


def test_probe_reference_survives_relocation_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    free, paths = _probe_files(tmp_path)
    log = _log(tmp_path, paths)
    plain, saved = tmp_path / "plain.json", tmp_path / "checked.json"
    options = ("--pressure-velocity", "--probe-reference", free, "0.26", "0.1")
    _fit(monkeypatch, paths, log, "--pressure-velocity", "--output", plain)
    capsys.readouterr()
    _fit(monkeypatch, paths, log, *options, "--output", saved)
    checked = load_material_profile(saved)
    assert checked.surfaces == load_material_profile(plain).surfaces
    conditions = checked.sources["panel"].conditions
    for text in (conditions, capsys.readouterr().out):
        for detail in (sha256(free.read_bytes()).hexdigest(), "0.26 m", "0.1", "Peak |C - 1|"):
            assert detail in text
    assert free.name not in conditions and "Input order r1, r2." in conditions

    free = free.rename(tmp_path / "relocated.csv")
    verify = ("--verify", saved, "--pressure-velocity")
    probe = ("--probe-reference", free, "0.26")
    before = saved.read_bytes()
    _fit(monkeypatch, paths, log, *verify, *probe, "0.1")
    assert "Fit replay matched" in capsys.readouterr().out

    def reject(*extra: str | Path) -> None:
        with pytest.raises(SystemExit, match="2"):
            _fit(monkeypatch, paths, log, *verify, *extra)
        result = capsys.readouterr()
        assert not result.out and "sources.panel" in result.err and saved.read_bytes() == before

    reject()
    reject(*probe, "0.2")
    reject("--probe-reference", free, "0.261", "0.1")
    free.write_bytes(free.read_bytes().replace(b"\n", b"\r\n"))
    reject(*probe, "0.1")


def test_reference_rejects_a_shared_gain_error_before_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    free, paths = _probe_files(tmp_path, gain=0.5)
    log = _log(tmp_path, paths)
    plain, saved = tmp_path / "plain.json", tmp_path / "checked.json"
    _fit(monkeypatch, paths, log, "--pressure-velocity", "--output", plain)
    capsys.readouterr()
    model = load_material_profile(plain).surfaces["headliner"].model
    np.testing.assert_allclose(model.branches, [(0, 816, 0)])
    options = ("--pressure-velocity", "--probe-reference", free, "0.26", "0.1")
    with pytest.raises(SystemExit, match="2"):
        _fit(monkeypatch, paths, log, *options, "--output", saved)
    result = capsys.readouterr()
    assert "Peak |C - 1| 1" in result.err and "exceeds" in result.err
    assert not result.out and not saved.exists()


def test_probe_checks_every_frequency_and_requires_paired_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    free, paths = _probe_files(tmp_path)
    log = _log(tmp_path, paths)
    saved = tmp_path / "checked.json"
    probe = ("--probe-reference", free, "0.26", "0.1")
    paired = ("--pressure-velocity", *probe)

    def reject(*options: str | Path) -> str:
        with pytest.raises(SystemExit, match="2"):
            _fit(monkeypatch, paths, log, *options, "--output", saved)
        result = capsys.readouterr()
        assert not result.out and not saved.exists()
        return result.err

    assert "--pressure-velocity" in reject(*probe)
    assert "only once" in reject(*paired, *probe)
    assert "finite" in reject(*paired[:-1], "nan")
    assert "positive" in reject(*paired[:-2], "0", "0.1")
    rows = np.loadtxt(free, delimiter=",")
    np.savetxt(free, np.delete(rows, 1, axis=0), delimiter=",")
    assert "missing 600 Hz" in reject(*paired)

    # Even a reference point outside the fitted band must pass the standalone limit.
    kd = 2 * np.pi * 4100 * 0.26 / 340
    u = (1 + 1 / (1j * kd)) * np.exp(-2j * np.pi * 4100 / 48000)
    extended = np.vstack([rows, [4100, 408, 0, u.real, u.imag]])
    np.savetxt(free, extended, delimiter=",")
    assert "at 4100 Hz" in reject(*paired)
    extended[-1, 3:] = [1, -1 / kd]
    np.savetxt(free, extended, delimiter=",")
    _fit(monkeypatch, paths, log, *paired, "--output", saved)
    assert saved.exists()


@pytest.mark.parametrize("slot", [0, 1])
def test_probe_cannot_double_as_a_material_sweep(
    slot: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    free, paths = _probe_files(tmp_path)
    rows = np.loadtxt(free, delimiter=",")
    rows[:, 1:] *= 3.0
    np.savetxt(paths[slot], rows, delimiter=",")
    saved = tmp_path / "checked.json"
    options = ("--pressure-velocity", "--probe-reference", free, "0.26", "0.1")
    with pytest.raises(SystemExit, match="2"):
        _fit(
            monkeypatch,
            paths,
            _log(tmp_path, paths),
            *options,
            "--front-air-m",
            "0.01",
            "--output",
            saved,
        )
    result = capsys.readouterr()
    assert "repeats the free-field probe" in result.err
    assert not result.out and not saved.exists()


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        (0, "r1", "duplicate run"),
        (1, "panel-3", "changed specimen"),
        (2, "install-B", "changed mounting"),
        (3, "roof.4", "changed site"),
        (4, "probe_2", "changed setup"),
        (4, "", "setup ID"),
        (0, "/tmp/file", "run ID"),
        (5, "g" * 64, "invalid SHA-256"),
    ],
)
def test_reject_unrelated_or_incomplete_run(
    field: int,
    value: str,
    error: str,
    measurements: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _log(tmp_path, measurements)
    rows = log.read_text().splitlines()
    last = rows[-1].split(",")
    last[field] = value
    rows[-1] = ",".join(last)
    log.write_text("\n".join(rows))
    with pytest.raises(SystemExit, match="2"):
        _command(
            monkeypatch,
            "compare-sweeps",
            *measurements,
            "--air",
            "1.2",
            "340",
            "--acquisition-log",
            log,
        )
    diagnostic = capsys.readouterr().err
    assert "line 4" in diagnostic and error in diagnostic


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("primary", "sweep 1 does not match acquisition r1"),
        ("omitted", "3 runs for 2 sweeps"),
        ("edited", "sweep 2 does not match acquisition r2"),
        ("substituted", "sweep 2 does not match acquisition r2"),
        ("copy", "identical impedance values"),
        ("different", "repeat reflection error"),
        ("duplicate", "duplicate sweep digest"),
    ],
)
def test_log_and_measurements_must_both_pass_before_export(
    case: str,
    expected: str,
    measurements: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first, second, third = measurements
    if case == "copy":
        second.write_bytes(first.read_bytes().replace(b"\n", b"\r\n"))
    if case == "different":
        second.write_bytes(second.read_bytes().replace(b",401,", b",801,"))
    if case == "duplicate":
        second.write_bytes(first.read_bytes())
    log = _log(tmp_path, measurements)
    if case == "primary":
        measurements = [second, first, third]
    if case == "omitted":
        measurements.pop()
    if case == "substituted":
        measurements[1] = third
    if case == "edited":
        second.write_bytes(second.read_bytes().replace(b"\n", b"\r\n"))
    output = tmp_path / "blocked.json"
    with pytest.raises(SystemExit, match="2"):
        _fit(monkeypatch, measurements, log, "--output", output)
    error = capsys.readouterr().err
    assert expected in error and not output.exists()
    if case in ("copy", "different", "edited", "substituted"):
        assert f"{third}: passed" in error


@pytest.mark.parametrize("absorption", [False, True])
def test_comparison_checks_every_digest(
    absorption: bool,
    measurements: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    options = ["--absorption"] if absorption else ["--air", "1.2", "340"]
    if absorption:
        for i, path in enumerate(measurements):
            path.write_text(f"Hz,alpha_min,alpha_max\n500,0.{i},0.5\n")
    log = _log(tmp_path, measurements)
    _command(monkeypatch, "compare-sweeps", *measurements, *options, "--acquisition-log", log)
    assert "r1, r2, r3" in capsys.readouterr().out
    measurements[2].write_bytes(measurements[2].read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(SystemExit, match="2"):
        _command(monkeypatch, "compare-sweeps", *measurements, *options, "--acquisition-log", log)
    assert "sweep 3 does not match acquisition r3" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option, band",
    [
        ("--compare-impedance", False),
        ("--compare-absorption", False),
        ("--compare-absorption", True),
    ],
)
@pytest.mark.parametrize("count", [1, 3])
def test_saved_response_checks_the_original_comparison_bytes(
    option: str,
    band: bool,
    count: int,
    measurements: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = measurements[:count]
    if option == "--compare-absorption":
        for i, path in enumerate(paths):
            path.write_bytes(f"Hz,alpha_min,alpha_max\n{500 + i},0,1\n".encode())
    log = _log(tmp_path, paths)
    paths[0] = paths[0].rename(tmp_path / "relocated.csv")
    args = ["check-materials", BASE, "--response", "headliner"]
    if band:
        args.extend(["--absorption-band", "octave", "normal"])
    for path in paths:
        args.extend([option, path])
    _command(monkeypatch, *args)
    plain = capsys.readouterr().out
    _command(monkeypatch, *args, "--acquisition-log", log)
    result = capsys.readouterr()
    assert not result.err and result.out.endswith(plain)
    assert (
        f"Comparison inputs | Acquisition log SHA-256 {sha256(log.read_bytes()).hexdigest()}"
        in result.out
    )
    assert "specimen=panel-2, mounting=install-A, site=roof.3, setup=probe_1" in result.out

    # Same numerical values after parsing, different bytes from the recorded acquisition.
    paths[0].write_bytes(paths[0].read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(SystemExit, match="2"):
        _command(monkeypatch, *args, "--acquisition-log", log)
    result = capsys.readouterr()
    assert not result.out and f"1 of {count} comparisons failed" in result.err
    assert "sweep 1 does not match acquisition r1" in result.err
    scope = "Band absorption" if band else "Normal incidence"
    assert result.err.count(f"{scope} before scattering") == count - 1
    for path in paths[1:]:
        assert f"SHA-256 | {sha256(path.read_bytes()).hexdigest()}" in result.err


def test_saved_response_requires_the_listed_runs_and_the_error_limit(
    measurements: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = _log(tmp_path, measurements)
    args = ["check-materials", BASE, "--response", "headliner", "--acquisition-log", log]

    def reject(*options: str | Path) -> str:
        with pytest.raises(SystemExit, match="2"):
            _command(monkeypatch, *args, *options)
        result = capsys.readouterr()
        assert not result.out
        return result.err

    assert "--acquisition-log requires" in reject("--frequencies", "500")
    assert "only once" in reject("--acquisition-log", log)
    options = [arg for path in measurements for arg in ("--compare-impedance", path)]
    assert "3 runs for 2 sweeps" in reject(*options[:-2])
    error = reject(*options, "--air", "1.2", "340", "--max-reflection-error", "0.001")
    assert error.count("Peak exceeds the limit") == 3
    assert "3 of 3 comparisons failed" in error
    options[1], options[3] = options[3], options[1]
    assert "2 of 3 comparisons failed" in reject(*options)
