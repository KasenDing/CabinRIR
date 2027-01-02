"""Fit a synthetic complete seat without changing the other profile data."""

import hashlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.materials import PassiveImpedance, compose_material_profile, load_material_profile

BASE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
TAG = "seat_leather"
F = np.arange(200, 2201, 100)
OMEGA = 2 * np.pi * F
Z = 320 + 1j * (0.04 * OMEGA - 2e6 / OMEGA)


def _fit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    base: Path = BASE,
    verify: Path | None = None,
    tag: str = TAG,
    source: str = "myid",
    reference: str = "Synthetic sweep",
    conditions: str = "Rigid support",
    primary: np.ndarray = Z,
    repeat: tuple[np.ndarray, np.ndarray] | None = None,
    extra_repeat: np.ndarray | None = None,
    normalized: bool = False,
    reflection: bool = False,
    pressure_velocity: bool = False,
    explicit_air: bool = True,
    front_air_m: float | None = None,
    tolerance: float | None = None,
    budget: float = 0.002,
    all_angles: bool = False,
) -> None:
    def write_sweep(path: Path, f: np.ndarray, z: np.ndarray, newline: str = "\n") -> None:
        if pressure_velocity:
            z0 = 1.17 * 346
            incident = np.exp(-2j * np.pi * f * 0.0003)
            reflected = incident * (z - z0) / (z + z0)
            p = incident + reflected
            v = (incident - reflected) / z0
            columns = (f, p.real, p.imag, v.real, v.imag)
        else:
            value = z / (1.17 * 346) if normalized else z
            columns = (f, value.real, value.imag)
        with path.open("wb") as stream:
            np.savetxt(stream, np.column_stack(columns), delimiter=",", newline=newline)

    sweep = tmp_path / "seat.csv"
    write_sweep(sweep, F, primary, "\r\n")
    command = ["cabinrir", "fit-impedance", str(base), tag, str(sweep)]
    command += ["--source-id", source, "--kind", "illustrative", "--reference", reference]
    command += ["--conditions", conditions, "--max-branches", "3"]
    command += ["--max-reflection-error", str(budget)]
    if verify is None:
        command += ["--output", str(tmp_path / "new.json")]
    else:
        command += ["--verify", str(verify)]
    if explicit_air:
        command += ["--air", "1.17", "346"]
    if normalized:
        command.append("--normalized")
    if reflection:
        command.append("--reflection")
    if pressure_velocity:
        command.append("--pressure-velocity")
    if all_angles:
        command.append("--all-angles")
    if front_air_m is not None:
        command += ["--front-air-m", str(front_air_m)]
    if tolerance is not None:
        command += ["--plane-tolerance-m", str(tolerance)]
    if repeat is not None:
        path = tmp_path / "repeat.csv"
        write_sweep(path, *repeat)
        command += ["--repeat", str(path)]
    if extra_repeat is not None:
        path = tmp_path / "additional.csv"
        write_sweep(path, F, extra_repeat, "\r\n")
        command += ["--repeat", str(path)]
    monkeypatch.setattr(sys, "argv", command)
    main()


def test_fit_complete_seat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _fit(monkeypatch, tmp_path)
    report = capsys.readouterr().out
    assert "Fit error" in report and "Validation error" in report
    original = load_material_profile(BASE)
    profile = load_material_profile(tmp_path / "new.json")
    source = profile.sources["myid"]
    assert source.kind == "illustrative" and source.reference == "Synthetic sweep"
    digest = hashlib.sha256((tmp_path / "seat.csv").read_bytes()).hexdigest()
    assert digest in report and source.conditions.startswith("Rigid support\n")
    for detail in (digest, "1.17", "346", "max_reflection_error=0.002", "max_branches=3"):
        assert detail in source.conditions
    seat = profile.surfaces[TAG]
    expected = replace(
        original.surfaces[TAG], model=seat.model, model_source="myid", backing_source=None
    )
    assert profile.surfaces == {**original.surfaces, TAG: expected}
    assert profile.sources == {**original.sources, "myid": source}
    assert isinstance(seat.model, PassiveImpedance)
    assert seat.model.frequency_range_hz == source.frequency_range_hz == (200, 2200)
    np.testing.assert_allclose(seat.model.surface_impedance(F), Z, rtol=1e-6)
    with pytest.raises(ValueError):
        seat.model.surface_impedance([2201])


@pytest.mark.parametrize("tag, zone", [("headliner", "headliner"), (TAG, "seats")])
def test_fit_replay_and_compose_one_zone(
    tag: str,
    zone: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = load_material_profile(BASE)
    tags = [tag] if zone == "headliner" else ["seat_fabric", TAG]
    data = base.to_dict()
    data["surfaces"] = {key: data["surfaces"][key] for key in tags}
    sources = {key for name in tags for key in base.surfaces[name].source_ids()}
    data["sources"] = {key: data["sources"][key] for key in sorted(sources)}
    donor = tmp_path / "zone.json"
    donor.write_text(json.dumps(data))
    saved = tmp_path / "new.json"
    repeat = (F, Z + 0.1j)
    _fit(monkeypatch, tmp_path, base=donor, tag=tag, repeat=repeat)
    _fit(monkeypatch, tmp_path, base=donor, tag=tag, repeat=repeat, verify=saved)
    assert "Fit replay matched" in capsys.readouterr().out
    with pytest.raises(ValueError, match="missing surface tags"):
        load_material_profile(saved)
    assembled = compose_material_profile(base, saved, zones=[zone], frequencies_hz=[500, 1000])
    assert assembled.surfaces[tag].model_source == "p1.myid"
    assert assembled.sources["p1.myid"].frequency_range_hz == (200, 2200)

    # Fitting the full cabin and selecting the same zone gives the same records.
    full = tmp_path / "full"
    full.mkdir()
    _fit(monkeypatch, full, tag=tag, repeat=repeat)
    complete = json.loads((full / "new.json").read_bytes())
    assert json.loads(saved.read_bytes()) == {
        "surfaces": {key: complete["surfaces"][key] for key in tags},
        "sources": {key: complete["sources"][key] for key in sources | {"myid"}},
    }
    with pytest.raises(SystemExit, match="2"):
        _fit(monkeypatch, tmp_path, base=donor, tag=tag, repeat=repeat, verify=full / "new.json")
    assert "surfaces.carpet" in capsys.readouterr().err

    # The assembly fits equally well if someone edits the retained scattering.
    changed = json.loads(saved.read_bytes())
    changed["surfaces"][tags[0]]["scattering"] = 0.5
    saved.write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="2"):
        _fit(monkeypatch, tmp_path, base=donor, tag=tag, repeat=repeat, verify=saved)
    assert f"surfaces.{tags[0]}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "tag, other, error",
    [
        (TAG, None, "missing selected surface tags: seat_fabric"),
        ("glass_windshield", None, "missing selected surface tags: glass_side_rear"),
        ("headliner", "carpet", "unselected surface tags: carpet"),
    ],
)
def test_fit_requires_exactly_one_complete_zone_or_the_full_profile(
    tag: str,
    other: str | None,
    error: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = json.loads(BASE.read_bytes())
    data["surfaces"] = {key: data["surfaces"][key] for key in (tag, other) if key}
    donor = tmp_path / "zone.json"
    donor.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="2"):
        _fit(monkeypatch, tmp_path, base=donor, tag=tag)
    assert error in capsys.readouterr().err and not (tmp_path / "new.json").exists()


@pytest.mark.parametrize("normalized", [False, True])
def test_repeat_checks_the_one_sweep_fit(
    normalized: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Opposite deviations on a held-out row exceed the budget only between sweeps.
    first, second = Z.copy(), Z.copy()
    first[9] += 1j
    second[9] -= 0.8j
    second[10] += 1.1j
    single = tmp_path / "single"
    single.mkdir()
    _fit(monkeypatch, single, primary=first, normalized=normalized)
    capsys.readouterr()
    _fit(monkeypatch, tmp_path, primary=first, repeat=(F, second), normalized=normalized)
    fitted = load_material_profile(tmp_path / "new.json")
    assert fitted.surfaces == load_material_profile(single / "new.json").surfaces
    np.testing.assert_allclose(fitted.surfaces[TAG].model.surface_impedance(F), Z, rtol=1e-6)
    report = capsys.readouterr().out
    for text in (report, fitted.sources["myid"].conditions):
        assert ("Z/Z0" in text) == normalized
        if normalized:
            assert "404.82" in text
    for name in ("seat.csv", "repeat.csv"):
        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        assert digest in report and digest in fitted.sources["myid"].conditions

    z0 = 1.17 * 346
    for label, other in (("Repeat model", Z), ("Between sweeps", first)):
        delta = np.abs(2 * z0 * (other - second) / ((other + z0) * (second + z0)))
        i = np.argmax(delta)
        match = re.search(rf"{label} peak \|ΔR\| (\S+) at {F[i]} Hz", report)
        assert match and match[0] in fitted.sources["myid"].conditions
        assert float(match[1]) == pytest.approx(delta[i], rel=1e-5)


@pytest.mark.parametrize("bad_run", ["primary", "repeat"])
def test_plane_tolerance_checks_held_out_rows_and_every_repeat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_run: str,
) -> None:
    # The known upstream air path is removed before testing the residual shift.
    # An extra 0.05 rad on a withheld row passes nominally but fails at +1 mm.
    front = 0.027
    clean = 0.5 * np.exp(-4j * np.pi * F * front / 346)
    shifted = clean * np.exp(0.05j * (F == 2100))
    first, second = (shifted, clean) if bad_run == "primary" else (clean, shifted)
    options = dict(
        tag="door_panel",
        reflection=True,
        front_air_m=front,
        budget=0.05,
        primary=first,
        repeat=(F, second),
        extra_repeat=0.99 * clean,
    )
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path, **options, tolerance=0.001)
    result = capsys.readouterr()
    assert error.value.code == 2 and not result.out and not (tmp_path / "new.json").exists()
    lines = [s for s in result.err.splitlines() if "Worst peak" in s]
    assert len(lines) == 3 and "passed" in lines[2]
    failed = lines[0 if bad_run == "primary" else 1]
    assert "at 2100 Hz exceeds 0.05" in failed
    peak = float(failed.split("Worst peak |ΔR| ")[1].split()[0])
    assert peak == pytest.approx(np.sin(0.025 + 2 * np.pi * 2100 * 0.001 / 346))

    _fit(monkeypatch, tmp_path, **options, tolerance=0.0005)
    saved = load_material_profile(tmp_path / "new.json")
    conditions = saved.sources["myid"].conditions
    assert str(tmp_path) not in conditions
    assert conditions.count("Plane tolerance ±0.0005 m") == 3
    assert conditions.count("Repeat model peak") == 2
    assert conditions.count("Between sweeps peak") == 2
    np.testing.assert_allclose(
        saved.surfaces["door_panel"].model.surface_impedance(F), 3 * 1.17 * 346
    )
    for name in ("seat.csv", "repeat.csv", "additional.csv"):
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() in conditions


def test_all_angles_reports_distinct_model_and_between_sweep_peaks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Only a withheld point differs from the fitted resistor in the first sweep.
    primary = np.where(F == 700, 12400, 12000)
    repeat = np.where(F == 700, 11700, np.where(F == 2200, 11600, 12000))
    _fit(
        monkeypatch,
        tmp_path,
        tag="door_panel",
        primary=primary,
        repeat=(F, repeat),
        normalized=True,
        all_angles=True,
        budget=0.02,
    )
    source = load_material_profile(tmp_path / "new.json").sources["myid"]
    for text in (capsys.readouterr().out, source.conditions):
        assert "Normal-incidence input" in text and "assuming local reaction" in text
        # Real loads give a peak at u = Z0 / sqrt(Z1 Z2). Only model error gates export.
        for label, hz, a, b in (
            ("Repeat model", 2200, 12000, 11600),
            ("Between sweeps", 700, 12400, 11700),
        ):
            match = re.search(
                rf"{label} peak \|ΔR\| (\S+) at {hz} Hz, cos\(theta\)=([\d.]+)\b", text
            )
            assert match
            assert float(match[1]) == pytest.approx(
                2 * (np.sqrt(a) - np.sqrt(b)) / (np.sqrt(a) + np.sqrt(b))
            )
            assert float(match[2]) == pytest.approx(1.17 * 346 / np.sqrt(a * b))


def test_all_angles_rejects_one_repeat_that_passes_at_normal_incidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    primary = np.full(F.shape, 12000)
    bad = np.where(F == 700, 16000, primary)
    good = np.where(F == 200, 12100, primary)
    options = dict(
        tag="door_panel", primary=primary, repeat=(F, bad), extra_repeat=good, budget=0.02
    )
    normal = tmp_path / "normal"
    normal.mkdir()
    _fit(monkeypatch, normal, **options)
    assert "cos(theta)" not in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path, all_angles=True, **options)
    result = capsys.readouterr()
    assert error.value.code == 2 and not result.out and not (tmp_path / "new.json").exists()
    assert "assuming local reaction" in result.err
    assert "repeat.csv: repeat reflection error 0.143593" in result.err
    assert result.err.count("at 700 Hz, cos(theta)=") == 2
    assert "additional.csv: passed" in result.err


@pytest.mark.parametrize(
    "sweep_format", ["impedance", "normalized", "reflection", "pressure-velocity"]
)
def test_recover_face_before_fitting_and_checking_repeat(
    sweep_format: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    z0 = 1.17 * 346
    d = 0.005
    reflection = sweep_format == "reflection"

    def upstream(z: np.ndarray) -> np.ndarray:
        r = (z - z0) / (z + z0) * np.exp(-2j * OMEGA * d / 346)
        return r if reflection else z0 * (1 + r) / (1 - r)

    first, second = upstream(Z), upstream(Z + 0.25j)
    _fit(
        monkeypatch,
        tmp_path,
        primary=first,
        repeat=(F, second),
        normalized=sweep_format == "normalized",
        reflection=reflection,
        pressure_velocity=sweep_format == "pressure-velocity",
        front_air_m=d,
    )
    profile = load_material_profile(tmp_path / "new.json")
    np.testing.assert_allclose(profile.surfaces[TAG].model.surface_impedance(F), Z, rtol=1e-6)
    report = capsys.readouterr().out
    for text in (report, profile.sources["myid"].conditions):
        assert "0.005 m of lossless air" in text
        assert ("complex pressure reflection R" in text) == reflection
        if sweep_format == "pressure-velocity":
            assert "pressure" in text and "velocity" in text
        assert "Repeat model peak" in text
        for name in ("seat.csv", "repeat.csv"):
            assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() in text


def test_tube_transfer_comparison_fit_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    f = np.arange(500, 2001, 100)
    k = 2 * np.pi * f / 300
    primary, repeat = tmp_path / "first.csv", tmp_path / "second.csv"

    def pressure(x: float, resistance: float) -> np.ndarray:
        return resistance * np.cos(k * x) + 375j * np.sin(k * x)

    for path, resistance in ((primary, 375), (repeat, 376)):
        h = pressure(0.075, resistance) / pressure(0.125, resistance)
        np.savetxt(path, np.column_stack((f, h.real, h.imag)), delimiter=",")

    def run(*args: str | Path) -> str:
        flags = ["--tube-transfer-m", "0.05", "0.075", "--air", "1.25", "300"]
        monkeypatch.setattr(sys, "argv", ["cabinrir", *map(str, args), *flags])
        main()
        return capsys.readouterr().out

    report = run("compare-sweeps", primary, repeat)
    assert f"Peak |ΔR| {1 / 751:.9g}" in report
    output = tmp_path / "fitted.json"
    fit = ["fit-impedance", BASE, "carpet", primary, "--repeat", repeat, "--output", output]
    fit += ["--source-id", "tube", "--kind", "illustrative", "--reference", "Synthetic tube"]
    fit += ["--conditions", "Plane wave", "--max-reflection-error"]
    with pytest.raises(SystemExit):
        run(*fit, "0.001")
    assert "repeat reflection error" in capsys.readouterr().err and not output.exists()
    run(*fit, "0.002")
    profile = load_material_profile(output)
    np.testing.assert_allclose(
        profile.surfaces["carpet"].model.surface_impedance(f), 375, rtol=1e-13
    )
    check = ["check-materials", output, "--response", "carpet", "--compare-impedance", repeat]
    replay = run(*check, "--max-reflection-error", "0.002")
    for detail in (
        "p_near/p_far",
        "0.05 m",
        "0.075 m",
        "1.25 kg/m³",
        "300.0 m/s",
        hashlib.sha256(primary.read_bytes()).hexdigest(),
        hashlib.sha256(repeat.read_bytes()).hexdigest(),
    ):
        assert (
            detail in report and detail in profile.sources["tube"].conditions and detail in replay
        )


@pytest.mark.parametrize("tube", [False, True], ids=["pressure-velocity", "tube-transfer"])
@pytest.mark.parametrize(
    "tag, repeat, rejection",
    [
        ("headliner", None, None),
        ("headliner", 25, "identical impedance"),
        ("headliner", 26, None),
        ("seat_leather", None, "seat_leather"),
    ],
    ids=["single", "same-drive-rescaled", "different-resistance", "leather"],
)
def test_resistor_after_front_air_correction(
    tube: bool,
    tag: str,
    repeat: int | None,
    rejection: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    f = np.arange(500, 2001, 100)
    k = 2 * np.pi * f / 340
    z0 = 1.2 * 340

    def sweep(name: str, resistance: int, gain: complex) -> str:
        # The same drive scales both channels. Resistance is relative to Z0.
        def pressure(x: float) -> np.ndarray:
            return gain * (resistance * np.cos(k * x) + 1j * np.sin(k * x))

        p = pressure(0.075)
        if tube:
            h = p / pressure(0.125)
            columns = (f, h.real, h.imag)
        else:
            u = gain * ((np.cos(k * 0.075) + 1j * resistance * np.sin(k * 0.075)) / z0)
            columns = (f, p.real, p.imag, u.real, u.imag)
        path = tmp_path / name
        np.savetxt(path, np.column_stack(columns), delimiter=",")
        return str(path)

    output = tmp_path / "new.json"
    args = ["cabinrir", "fit-impedance", str(BASE), tag, sweep("first.csv", 25, 1)]
    args += ["--source-id", "control", "--kind", "illustrative", "--reference", "Synthetic"]
    args += ["--conditions", "Plane wave", "--air", "1.2", "340", "--max-reflection-error", "0.01"]
    args += ["--output", str(output)]
    if tube:
        args += ["--tube-transfer-m", "0.05", "0.075"]
    else:
        args += ["--pressure-velocity", "--front-air-m", "0.075"]
    if repeat is not None:
        args += ["--repeat", sweep("repeat.csv", repeat, 5 + 3j)]
    monkeypatch.setattr(sys, "argv", args)

    if rejection:
        with pytest.raises(SystemExit) as error:
            main()
        result = capsys.readouterr()
        assert error.value.code == 2 and rejection in result.err
        assert not result.out and not output.exists()
    else:
        main()
        profile = load_material_profile(output)
        model = profile.surfaces[tag].model
        np.testing.assert_allclose(model.branches, [(0, 25 * z0, 0)], rtol=1e-12)
        if repeat is not None:
            assert "Repeat model peak" in profile.sources["control"].conditions


def test_two_repeats_preserve_both_individual_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    second, third = Z.copy(), Z.copy()
    second[0] += 0.2j
    third[-1] -= 0.3j
    _fit(monkeypatch, tmp_path, repeat=(F, second), extra_repeat=third)
    output = capsys.readouterr().out
    profile = load_material_profile(tmp_path / "new.json")
    conditions = profile.sources["myid"].conditions
    for text in (output, conditions):
        lines = [line for line in text.splitlines() if line.startswith("Repeat CSV")]
        assert len(lines) == 2
        for line, filename, hz in zip(
            lines, ("repeat.csv", "additional.csv"), (200, 2200), strict=True
        ):
            assert hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest() in line
            assert line.count(f"at {hz} Hz") == 2
    single = tmp_path / "single"
    single.mkdir()
    _fit(monkeypatch, single)
    assert profile.surfaces == load_material_profile(single / "new.json").surfaces


@pytest.mark.parametrize("bad_first", [True, False])
def test_rejected_batch_reports_every_repeat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_first: bool,
) -> None:
    bad = np.where(F == 700, Z.conj(), Z)
    good = np.where(F == 1200, Z + 0.1j, Z)
    second, third = (bad, good) if bad_first else (good, bad)
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path, repeat=(F, second), extra_repeat=third, budget=0.002000012)
    captured = capsys.readouterr()
    assert error.value.code == 2 and not captured.out
    assert "exceeds 0.002000012." in captured.err
    assert not (tmp_path / "new.json").exists()
    lines = captured.err.splitlines()
    for name, sweep in (("repeat.csv", second), ("additional.csv", third)):
        path = tmp_path / name
        (line,) = [row for row in lines if str(path) in row]
        assert hashlib.sha256(path.read_bytes()).hexdigest() in line
        assert "Between sweeps peak" in line
        assert ("passed" in line) == (sweep is good)
        assert ("exceeds" in line) == (sweep is bad)
        assert line.count("at 700 Hz" if sweep is bad else "at 1200 Hz") == 2
    assert captured.err.index("repeat.csv") < captured.err.index("additional.csv")
    assert hashlib.sha256((tmp_path / "seat.csv").read_bytes()).hexdigest() in captured.err


@pytest.mark.parametrize("invalid", [True, False])
def test_first_failure_does_not_mask_another(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    invalid: bool,
) -> None:
    first = Z if invalid else np.where(F == 200, Z.conj(), Z)
    last = np.where(F == 2200, Z.conj(), Z)
    with pytest.raises(SystemExit):
        _fit(monkeypatch, tmp_path, repeat=(F, first), extra_repeat=last)
    captured = capsys.readouterr()
    assert not captured.out and not (tmp_path / "new.json").exists()
    assert ("Invalid repeat" in captured.err) == invalid
    assert ("identical" if invalid else "at 200 Hz") in captured.err
    assert "additional.csv: repeat reflection" in captured.err and "at 2200 Hz" in captured.err


@pytest.mark.parametrize("frequency", [200, 300, 2200])
def test_repeat_rejects_phase_only_error(
    frequency: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    second = np.where(F == frequency, Z.conj(), Z)
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path, repeat=(F, second))
    captured = capsys.readouterr()
    assert error.value.code == 2 and not captured.out
    assert re.search(rf"repeat reflection error \S+ at {frequency} Hz", captured.err)
    assert not (tmp_path / "new.json").exists()


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(primary=np.where(F == 300, Z.conj(), Z)), "validation reflection error"),
        (
            dict(primary=np.where(F == 700, 16000, 12000), budget=0.02, all_angles=True),
            "at 700 Hz, cos(theta)=",
        ),
        (dict(repeat=(F, Z)), "identical"),  # Different line endings, same numbers.
        (dict(repeat=(F, Z + 0.1j), extra_repeat=Z + 0.1j), "identical"),
        (dict(repeat=(F, Z.conj()), extra_repeat=Z + 0.1j), "repeat.csv: repeat reflection"),
        (dict(repeat=(F, Z + 0.1j), extra_repeat=Z.conj()), "additional.csv: repeat reflection"),
        (dict(repeat=(F + (F == 700), Z)), "same frequencies"),
        (dict(normalized=True, explicit_air=False), "--air"),
        (dict(reflection=True, explicit_air=False), "--air"),
        (dict(reflection=True, normalized=True), "--reflection"),
        (dict(pressure_velocity=True, normalized=True), "--pressure-velocity"),
        (dict(pressure_velocity=True, reflection=True), "--pressure-velocity"),
        (dict(pressure_velocity=True, repeat=(F, np.where(F == 400, -Z, Z))), "repeat.csv line 3"),
        (dict(reflection=True, primary=Z * 0, repeat=(F, Z)), "repeat.csv line 1"),
        # A matched load stays a pure resistor at every upstream plane. The
        # leather tag must reject it even after a round trip through the air.
        (dict(reflection=True, primary=Z * 0, front_air_m=0.005), "seat_leather"),
        (dict(normalized=True, primary=Z * 0 + 1.17 * 346, front_air_m=0.005), "seat_leather"),
        # Dividing complex channels can leave roundoff even for a pure resistor.
        (dict(pressure_velocity=True, primary=Z * 0 + 650), "seat_leather"),
        (
            dict(pressure_velocity=True, primary=Z * 0 + 1.17 * 346, front_air_m=0.005),
            "seat_leather",
        ),
        (dict(front_air_m=-0.01), "--front-air-m"),
        (dict(front_air_m=1e308), "front air correction failed"),
        (dict(tolerance=-0.001), "--plane-tolerance-m"),
        (dict(tolerance=float("nan")), "--plane-tolerance-m"),
        (dict(tolerance=float("inf")), "--plane-tolerance-m"),
        (dict(tolerance=0.001, all_angles=True), "--all-angles"),
        (dict(tolerance=0.001), "Primary | Plane tolerance"),
        (dict(source="trim"), "trim"),
        (dict(reference=" "), "reference"),
        (dict(conditions=" "), "conditions"),
    ],
)
def test_rejection_leaves_no_output(
    options: dict,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path, **options)
    captured = capsys.readouterr()
    assert error.value.code == 2 and message in captured.err and not captured.out
    assert not (tmp_path / "new.json").exists()


def test_existing_output_is_untouched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "new.json"
    path.write_bytes(b"keep")
    with pytest.raises(SystemExit) as error:
        _fit(monkeypatch, tmp_path)
    assert error.value.code == 2 and path.read_bytes() == b"keep"
