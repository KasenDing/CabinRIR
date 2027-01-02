"""Exercise fixed zone composition and sampling from complete profiles."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
from cabinrir.__main__ import main
from cabinrir.materials import (
    Air,
    MaterialBounds,
    compose_material_profile,
    load_material_profile,
    sample_material_profile,
)
from cabinrir.solvers.energy_bands import octave_centers
from cabinrir.surfaces import SURFACE_TAGS


def _compose(
    monkeypatch: pytest.MonkeyPatch, base: Path, donor: Path, output: Path, *args: str
) -> None:
    command = ["cabinrir", "compose-materials", str(base), str(donor), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", [*command, *args])
    main()


def test_compose_seats_across_the_cutout_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = Path(__file__).resolve().parents[1] / "configs/materials"
    base = folder / "illustrative_cabin.json"
    donor = folder / "trim_comparison.json"
    out = tmp_path / "seats.json"
    grid = ["--design-band", "500", "4000"]
    for zone in ("carpet", "headliner"):
        with pytest.raises(SystemExit) as exc:
            _compose(monkeypatch, base, donor, out, "--zones", "seats", zone, *grid)
        error = capsys.readouterr().err
        assert exc.value.code == 2 and f"{zone} source" in error and "500 Hz" in error
        assert not out.exists()

    _compose(monkeypatch, base, donor, out, "--zones", "seats", *grid)
    assert "3501 frequencies" in capsys.readouterr().out
    profile = load_material_profile(out)
    assert profile.sources["p1.cutouts"].frequency_range_hz == (500, 4000)
    assert "p1.pet" not in profile.sources and "p1.lupescu" not in profile.sources
    assert profile.surfaces["carpet"].model == load_material_profile(base).surfaces["carpet"].model
    before = out.read_bytes()
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and out.read_bytes() == before


def test_compose_seven_zones_on_one_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    base = configs / "materials/trim_comparison.json"
    examples = configs / "examples"
    roof = examples / "layered_headliner.json"
    floor = configs / "materials/illustrative_cabin.json"
    out = tmp_path / "assembled.json"
    grid = ["--design-band", "500", "2000"]
    # Both original zones start at 1500 Hz. Neither intermediate cabin covers the grid.
    for path, zone, other in [(roof, "headliner", "carpet"), (floor, "carpet", "headliner")]:
        with pytest.raises(SystemExit, match="2"):
            _compose(monkeypatch, base, path, out, "--zones", zone, *grid)
        assert f"{other} source" in capsys.readouterr().err and not out.exists()

    options = ["--zones", "carpet"]
    for name, zone in [
        ("layered_headliner", "headliner"),
        ("camry_glass", "glass"),
        ("dash_insulator", "dashboard_trim"),
        ("camry_door_trim", "door_panel"),
        ("corduroy_c2", "occupant"),
    ]:
        options.extend(["--add-donor", str(examples / f"{name}.json"), zone])
    with pytest.raises(SystemExit, match="2"):
        _compose(monkeypatch, base, floor, out, *options, "--frequencies", "2001")
    assert "p2.headliner" in capsys.readouterr().err and not out.exists()
    _compose(monkeypatch, base, floor, out, *options, *grid)
    assert "door_panel, occupant | 1501 frequencies" in capsys.readouterr().out
    profile = load_material_profile(out)
    assert profile.surfaces["seat_fabric"].model_source == "p0.cutouts"
    assert profile.surfaces["seat_leather"].model_source == "p0.cutouts"
    assert profile.surfaces["carpet"].model_source == "p1.floor_foam"
    assert profile.sources["p1.floor_foam"].frequency_range_hz is None
    assert profile.surfaces["headliner"].model_source == "p2.headliner"
    for tag in ("glass_windshield", "glass_side_rear"):
        assert profile.surfaces[tag].source_ids() == ("p3.camry", "p3.car_simulation")
    assert profile.surfaces["dashboard_trim"].model_source == "p4.liner"
    assert profile.surfaces["door_panel"].model_source == "p5.camry"
    cloth = profile.surfaces["occupant"]
    assert cloth.source_ids() == ("p6.corduroy", "p6.scattering")
    assert cloth.scattering == 0.75 and profile.sources["p6.scattering"].kind == "illustrative"
    assert all(
        profile.sources[s.model_source].kind == "literature" for s in profile.surfaces.values()
    )
    assert "p0.pet" not in profile.sources and "p0.lupescu" not in profile.sources


@pytest.fixture
def candidates(tmp_path: Path) -> tuple[Path, Path]:
    paths = tmp_path / "z.json", tmp_path / "a.json"  # Deliberately reverse lexical order.
    for i, path in enumerate(paths):
        source = dict(kind="illustrative", reference=path.stem, conditions="synthetic")
        foam = dict(type="miki", flow_resistivity=10000 + 500 * i, thickness=0.08)
        row = dict(model=foam, model_source="base", scattering=0.2, scattering_source="base")
        surfaces = dict.fromkeys(SURFACE_TAGS, row)
        surfaces["seat_leather"] = dict(
            row,
            model=dict(type="limp_membrane", surface_mass=0.5, backing=foam),
            backing_source="foam",
        )
        data = dict(surfaces=surfaces, sources=dict(base=source, foam=source))
        path.write_text(json.dumps(data), encoding="utf-8")
    return paths


@pytest.mark.parametrize(
    "extra,message",
    [([], "zone"), (["glass"], "repeated zone"), (["seat_fabric"], "unknown zone")],
)
def test_bad_additional_donor_stops_export(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    message: str,
) -> None:
    base, donor = candidates
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit, match="2"):
        _compose(
            monkeypatch,
            base,
            donor,
            out,
            "--zones",
            "glass",
            "--add-donor",
            str(base),
            *extra,
            "--frequencies",
            "500",
        )
    report = capsys.readouterr()
    assert message in report.err and not report.out and not out.exists()


def test_contribute_one_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    base = configs / "materials/illustrative_cabin.json"
    donor = configs / "examples/dash_insulator.json"
    output = tmp_path / "dash.json"
    options = ["--zones", "dashboard_trim", "--design-band"]
    with pytest.raises(SystemExit, match="2"):
        _compose(monkeypatch, base, donor, output, *options, "499", "4000")
    assert "p1.liner" in capsys.readouterr().err and not output.exists()
    _compose(monkeypatch, base, donor, output, *options, "500", "4000")
    dash = load_material_profile(output)
    assert dash.surfaces["dashboard_trim"].scattering_source == "p1.car_simulation"
    assert dash.sources["p1.car_simulation"] != dash.sources["p0.car_simulation"]
    tau = dash.surfaces["dashboard_trim"].model.diffuse_transmission([1000])
    assert tau[0] == pytest.approx(0.000387541057, rel=1e-7)
    with pytest.raises(ValueError, match="missing surface"):
        load_material_profile(donor)
    with pytest.raises(SystemExit, match="2"):
        _draw(
            monkeypatch, (donor,), tmp_path / "draw.json", "--seed", "19", "--frequencies", "1000"
        )
    assert "missing surface" in capsys.readouterr().err and not (tmp_path / "draw.json").exists()


def test_selected_zones_match_complete_donor(candidates: tuple[Path, Path], tmp_path: Path) -> None:
    base, donor = map(load_material_profile, candidates)
    data = donor.to_dict()
    tags = ("seat_fabric", "seat_leather", "carpet")
    data["surfaces"] = {tag: data["surfaces"][tag] for tag in tags}
    path = tmp_path / "zones.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    zones = ["seats", "carpet"]
    grid = [500, 1000]
    actual = compose_material_profile(base, path, zones=zones, frequencies_hz=grid)
    assert actual == compose_material_profile(base, donor, zones=zones, frequencies_hz=grid)
    assert actual.surfaces["seat_leather"].backing_source == "p1.foam"
    assert actual.sources["p1.foam"] == donor.sources["foam"]
    assert actual.sources["p0.base"] == base.sources["base"]
    with pytest.raises(ValueError, match="carpet"):
        compose_material_profile(base, path, zones=["seats"], frequencies_hz=grid)


@pytest.mark.parametrize(
    "zone,tag,missing",
    [("seats", "seat_fabric", "seat_leather"), ("glass", "glass_windshield", "glass_side_rear")],
)
def test_incomplete_zone_is_not_filled_from_base(
    candidates: tuple[Path, Path], zone: str, tag: str, missing: str
) -> None:
    base, donor = candidates
    data = load_material_profile(donor).to_dict()
    data["surfaces"] = {tag: data["surfaces"][tag]}
    donor.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=missing):
        compose_material_profile(
            load_material_profile(base), str(donor), zones=[zone], frequencies_hz=[500]
        )


@pytest.mark.parametrize("additional", [False, True])
@pytest.mark.parametrize("problem", ["duplicate", "source", "leather", "unknown"])
def test_invalid_donor_stops_export(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    problem: str,
    additional: bool,
) -> None:
    base, donor = candidates
    data = load_material_profile(donor).to_dict()
    rows = {tag: data["surfaces"][tag] for tag in ("seat_leather", "seat_fabric")}
    data["surfaces"] = rows
    if problem == "source":
        del data["sources"]["foam"]  # Present only in the base.
    if problem == "leather":
        rows["seat_leather"] = rows["seat_fabric"]
    if problem == "unknown":
        rows["typo"] = rows["seat_fabric"]
    text = json.dumps(data)
    if problem == "duplicate":
        text = text.replace('"scattering":', '"scattering": 0.3, "scattering":')
    donor.write_text(text, encoding="utf-8")
    out = tmp_path / "out.json"
    first = base if additional else donor
    zones = ["glass", "--add-donor", str(donor), "seats"] if additional else ["seats"]
    with pytest.raises(SystemExit, match="2"):
        _compose(monkeypatch, base, first, out, "--zones", *zones, "--frequencies", "500")
    report = capsys.readouterr()
    assert str(donor) in report.err and not report.out and not out.exists()
    expected = dict(
        duplicate="duplicate field",
        source="unknown source",
        leather="seat_leather requires",
        unknown="typo",
    )
    assert expected[problem] in report.err


def _draw(monkeypatch: pytest.MonkeyPatch, inputs: tuple[Path, ...], out: Path, *args: str) -> None:
    command = ["cabinrir", "sample-materials", *map(str, inputs), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", [*command, *args])
    main()


@pytest.mark.parametrize(
    "args, grid",
    [
        (("--frequencies", "500", "1000"), [500, 1000]),
        (("--frequencies", "500", "--frequencies", "1000"), [500, 1000]),
        (("--ray-rate", "16000"), octave_centers(16000)),
        (("--design-band", "500", "4000"), range(500, 4001)),
    ],
)
def test_exact_replay_matches_api(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: tuple[str, ...],
    grid: list[int] | range,
) -> None:
    profiles = tuple(load_material_profile(path) for path in candidates)
    expected = sample_material_profile(
        19, bounds=MaterialBounds(profiles=profiles, frequencies_hz=grid)
    )
    first, repeat = tmp_path / "sample.json", tmp_path / "repeat.json"
    for path in (first, repeat):
        _draw(monkeypatch, candidates, path, "--seed", "19", *args)
        assert f"| {len(grid)} frequencies |" in capsys.readouterr().out
    assert first.read_bytes() == repeat.read_bytes()
    assert load_material_profile(first) == expected
    assert expected.surfaces["seat_leather"].backing_source == "p0.foam"
    assert expected.sources["p1.base"].reference == "a"


def test_linked_draw_matches_api(
    candidates: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed 4 draws p0 for glass and roof, p1 for seats, carpet and dashboard.
    out = tmp_path / "matched.json"
    _draw(
        monkeypatch,
        candidates,
        out,
        "--seed",
        "4",
        "--frequencies",
        "500",
        "--link-zones",
        "carpet",
        "headliner",
        "seats",
        "--link-zones",
        "glass",
        "dashboard_trim",
    )
    bounds = MaterialBounds(
        profiles=tuple(load_material_profile(path) for path in candidates),
        frequencies_hz=(500,),
        linked_zones=(("dashboard_trim", "glass"), ("seats", "carpet", "headliner")),
    )
    saved = load_material_profile(out)
    assert saved == sample_material_profile(4, bounds=bounds)
    assert saved.surfaces["headliner"].model_source == "p1.base"
    assert saved.surfaces["dashboard_trim"].model_source == "p0.base"


def test_jca_candidate_uses_measurement_air(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
    model = load_material_profile(profile).surfaces["carpet"].model
    air = Air(rho0=1.225, c0=343, viscosity=1.82e-5)
    z = model.surface_impedance([1000], air=air)[0]
    sweep = tmp_path / "synthetic.csv"
    sweep.write_text(f"1000,{z.real},{z.imag}\n", encoding="utf-8")
    args = "--seed 19 --frequencies 500 --response carpet --air 1.225 343".split()
    args.extend(["--compare-impedance", str(sweep), "--max-reflection-error", "1e-8"])
    out = tmp_path / "checked.json"
    with pytest.raises(SystemExit) as exc:
        _draw(monkeypatch, (profile,), out, *args)
    assert exc.value.code == 2 and "1 of 1 comparisons failed" in capsys.readouterr().err
    assert not out.exists()
    _draw(monkeypatch, (profile,), out, *args, "--air-transport", "1.82e-5", "0.71", "1.4")
    assert "viscosity 1.82e-05 Pa·s" in capsys.readouterr().out
    assert load_material_profile(out).surfaces["carpet"].model == model


@pytest.mark.parametrize("option", ["--compare-impedance", "--compare-absorption"])
def test_measurements_check_every_candidate_before_sampling(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
) -> None:
    # Z0 = 375 Pa·s/m. The two surfaces have R = 1/2 and 1/4 respectively.
    for profile, resistance in zip(candidates, (1125, 625), strict=True):
        data = json.loads(profile.read_bytes())
        data["surfaces"]["headliner"]["model"] = dict(type="resistive", resistance=resistance)
        profile.write_text(json.dumps(data), encoding="utf-8")
    first, second = tmp_path / "one.csv", tmp_path / "two.csv"
    args = ("--frequencies", "500", "--seed", "19", "--link-zones", "headliner", "carpet")
    options = ("--response", "headliner", "--air", "1.25", "300", "--max-reflection-error", ".01")
    if option == "--compare-impedance":
        options += ("--reflection",)
        good = "500,0.5,0\n", "1000,0.25,0\n"
        bad = "1000,-0.25,0\n"  # Same absorption, wrong phase.
    else:
        header = "Hz,alpha_min,alpha_max\n"
        good = header + "500,0.74,0.76\n", header + "1000,0.9375,0.9375\n"
        bad = header + "1000,1,1\n"
    first.write_text(good[0], encoding="utf-8")
    second.write_text(good[1], encoding="utf-8")
    checks = (*options, option, str(first), option, str(second))
    plain, checked = tmp_path / "plain.json", tmp_path / "checked.json"
    _draw(monkeypatch, candidates, plain, *args)
    _draw(monkeypatch, candidates, checked, *args, *checks)
    assert plain.read_bytes() == checked.read_bytes()
    assert load_material_profile(checked).surfaces["headliner"].model_source == "p0.base"
    text = capsys.readouterr().out
    for i, path in enumerate((first, second)):
        text = text.split(f"profiles[{i}] {candidates[i]} | {path}", 1)[1]
        assert hashlib.sha256(path.read_bytes()).hexdigest() in text

    # Restrict the linked carpet, compare the roof, and keep original input indices.
    inputs = (candidates[0], *candidates)
    selected = ("--zone-candidates", "carpet", "2", "1")
    restricted = tmp_path / "restricted.json"
    _draw(monkeypatch, inputs, restricted, *args, *selected, *checks)
    output = capsys.readouterr().out
    assert "profiles[0]" not in output
    assert f"profiles[1] {inputs[1]} | {first}" in output
    assert f"profiles[2] {inputs[2]} | {second}" in output
    saved = load_material_profile(restricted)
    assert saved.surfaces["headliner"].model_source in ("p1.base", "p2.base")
    assert saved.surfaces["carpet"].model_source == saved.surfaces["headliner"].model_source

    # Seed 19 skips the second headliner. Its error still blocks the whole draw.
    monkeypatch.setattr("cabinrir.materials.sample_material_profile", lambda *a, **k: pytest.fail())
    second.write_text(bad, encoding="utf-8")
    out = tmp_path / "blocked.json"
    for failures in (1, 2):
        if failures == 2:
            first.write_text("invalid\n", encoding="utf-8")
        with pytest.raises(SystemExit) as error:
            _draw(monkeypatch, candidates, out, *args, *checks)
        result = capsys.readouterr()
        assert error.value.code == 2 and not out.exists() and not result.out
        assert "profiles[1]" in result.err and "exceeds the limit" in result.err
        assert f"{failures} of 2 comparisons failed" in result.err


@pytest.mark.parametrize("option", ["--compare-impedance", "--compare-absorption"])
def test_pairing_follows_eligible_profiles_and_checks_the_bytes(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
) -> None:
    # Both measurements pass either model at this limit. Only the pairing distinguishes them.
    first, second = tmp_path / "one.csv", tmp_path / "two.csv"
    for number, path in enumerate((first, second), 1):
        row = f"{500 * number},400,0\n"
        if option == "--compare-absorption":
            row = f"Hz,alpha_min,alpha_max\n{500 * number},0,1\n"
        path.write_bytes(row.encode())
    pairs = tmp_path / "pairs.csv"
    header = "tag,profile_sha256,sweep_sha256"
    rows = [
        f"headliner,{hashlib.sha256(profile.read_bytes()).hexdigest().upper()},"
        f"{hashlib.sha256(sweep.read_bytes()).hexdigest()}"
        for profile, sweep in zip(candidates, (first, second), strict=True)
    ]
    pairs.write_bytes(("\ufeff" + "\r\n".join([header, *rows]) + "\r\n").encode())
    second = second.rename(tmp_path / "renamed.csv")
    inputs = (candidates[0], *candidates)
    args = "--seed 19 --frequencies 500 --zone-candidates carpet 2 1".split()
    args += "--link-zones headliner carpet --response headliner --air 1.2 340".split()
    args += ["--max-reflection-error", "1", option, str(first), option, str(second)]
    plain, checked = tmp_path / "plain.json", tmp_path / "checked.json"
    _draw(monkeypatch, inputs, plain, *args)
    args += ["--candidate-pairs", str(pairs)]
    _draw(monkeypatch, inputs, checked, *args)
    assert checked.read_bytes() == plain.read_bytes()
    assert hashlib.sha256(pairs.read_bytes()).hexdigest() in capsys.readouterr().out

    monkeypatch.setattr("cabinrir.materials.sample_material_profile", lambda *a, **k: pytest.fail())
    blocked = tmp_path / "blocked.json"

    def reject(message: str, *extra: str) -> None:
        with pytest.raises(SystemExit, match="2"):
            _draw(monkeypatch, inputs, blocked, *args, *extra)
        result = capsys.readouterr()
        assert message in result.err and not result.out and not blocked.exists()

    reject("only once", "--candidate-pairs", str(pairs))
    payload = second.read_bytes()
    second.write_bytes(first.read_bytes())
    reject("sweep SHA-256")
    second.write_bytes(payload)
    candidates[1].write_bytes(candidates[1].read_bytes() + b"\n")
    reject("profile SHA-256")
    for lines, message in (
        ([rows[0]], "header"),
        ([header, *rows[:1]], "1 pair"),
        ([header, *rows, rows[0]], "3 pair"),
        ([header, rows[0], rows[1].replace("headliner", "carpet")], "headliner"),
        ([header, *rows, ""], "three columns"),
        ([header, rows[0], rows[1][:-1]], "invalid SHA-256"),
    ):
        pairs.write_bytes(("\n".join(lines) + "\n").encode())
        reject(message)


@pytest.mark.parametrize(
    "options, expected",
    [
        (("--air", "1.2", "343"), "require --compare"),
        (("--reflection",), "requires --compare-impedance"),
        (("--response", "carpet"), "require --compare"),
        (("--max-reflection-error", "0.1"), "require --compare"),
        (("--candidate-pairs", "pairs.csv"), "require --compare"),
        (("--compare-absorption", "x.csv"), "require --response"),
    ],
)
def test_incomplete_measurement_options_block_export(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: tuple[str, ...],
    expected: str,
) -> None:
    out = tmp_path / "blocked.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, "--frequencies", "500", "--seed", "19", *options)
    assert error.value.code == 2 and not out.exists() and expected in capsys.readouterr().err


@pytest.mark.parametrize("count", [1, 3])
def test_csv_count_must_match_profiles(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    count: int,
) -> None:
    args = ("--frequencies", "500", "--seed", "19", "--response", "headliner")
    checks = ("--air", "1.2", "343", "--max-reflection-error", "0.1")
    out = tmp_path / "blocked.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, *args, *checks, *(("--compare-impedance", "x") * count))
    assert error.value.code == 2 and not out.exists()
    assert f"one CSV per profile in order, got {count} for 2" in capsys.readouterr().err


@pytest.mark.parametrize("links", [(), ("--link-zones", "glass", "seats")])
def test_unselected_backing_must_cover_transition(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    links: tuple[str, ...],
) -> None:
    # Seed 19 selects seats from candidate zero. The other backing misses only the last Hz.
    second = candidates[1]
    data = json.loads(second.read_text(encoding="utf-8"))
    data["sources"]["foam"]["frequency_range_hz"] = [500, 3999]
    second.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "sample.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, "--seed", "19", "--design-band", "500", "4000", *links)
    message = capsys.readouterr().err
    assert error.value.code == 2 and not out.exists()
    assert "seat_leather" in message and "foam" in message and "4000" in message


@pytest.mark.parametrize(
    "args",
    [
        ("--frequencies", "500"),
        ("--seed", "19"),
        ("--seed", "-1", "--frequencies", "500"),
        ("--seed", "19", "--frequencies", "nan"),
        ("--seed", "19", "--frequencies", "100", "--frequencies", "500"),
        ("--seed", "19", "--ray-rate", "16000", "--frequencies", "500"),
        ("--seed", "19", "--ray-rate", "48000"),  # Miki cannot cover 16 kHz.
        ("--seed", "19", "--design-band", "500", "900"),
        ("--seed", "19", "--design-band", "500", "7001"),
        ("--seed", "4", "--frequencies", "500", "--link-zones", "carpet"),
        ("--seed", "4", "--frequencies", "500", "--link-zones", "carpet", "unknown"),
        (
            "--seed",
            "4",
            "--frequencies",
            "500",
            "--link-zones",
            "seats",
            "carpet",
            "--link-zones",
            "headliner",
            "carpet",
        ),
    ],
)
def test_invalid_draw_leaves_no_file(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str, ...],
) -> None:
    out = tmp_path / "sample.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, *args)
    assert error.value.code == 2 and not out.exists()


@pytest.mark.parametrize(
    "items", [("seats",), ("seats", "x"), ("seats", "1", "--zone-candidates", "seats", "0")]
)
def test_invalid_zone_candidates_leave_no_file(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    items: tuple[str, ...],
) -> None:
    out = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as exc:
        _draw(
            monkeypatch,
            candidates,
            out,
            "--seed",
            "4",
            "--frequencies",
            "500",
            "--zone-candidates",
            *items,
        )
    assert exc.value.code == 2 and not out.exists()


def test_malformed_input_reports_its_path(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candidates[1].write_text("{", encoding="utf-8")
    out = tmp_path / "sample.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, "--seed", "19", "--frequencies", "500")
    assert error.value.code == 2 and not out.exists()
    assert str(candidates[1]) in capsys.readouterr().err


def test_cannot_overwrite_candidate(
    candidates: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = candidates[0]
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        _draw(monkeypatch, candidates, path, "--seed", "19", "--frequencies", "500")
    assert path.read_bytes() == before


@pytest.mark.parametrize("links", [(), ("--link-zones", "seats", "carpet")])
def test_limits_check_unselected_seat_before_writing(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    links: tuple[str, ...],
) -> None:
    args = ("--seed", "19", "--frequencies", "250", "1000", "8000", *links)
    field = "seat_leather.model.backing.thickness"
    limits = ("--limit", field, "0.08", "0.08", "--limit", "occupant.scattering", "0.1", "0.3")
    native, checked = tmp_path / "native.json", tmp_path / "checked.json"
    _draw(monkeypatch, candidates, native, *args)
    _draw(monkeypatch, candidates, checked, *args, *limits)
    assert checked.read_bytes() == native.read_bytes()

    # Seed 19 selects the first seat. The second mistakenly uses mm in a meter field.
    data = json.loads(candidates[1].read_text(encoding="utf-8"))
    data["surfaces"]["seat_leather"]["model"]["backing"]["thickness"] = 80
    candidates[1].write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "rejected.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, *args, *limits)
    assert error.value.code == 2 and not out.exists()
    assert f"profiles[1].{field}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ("--limit", "occupant.scattering", "0.3", "0.2"),
        ("--limit", "occupant.scattering", "0", "nan"),
        ("--limit", "occupant.scattering", "bad", "0.3"),
        ("--limit", "occupant.scattering", "0", "1") * 2,
        ("--limit", "carpet.model.layers.0.thickness", "0.01", "0.10"),
    ],
)
def test_invalid_limit_leaves_no_file(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[str, ...],
) -> None:
    out = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, "--seed", "19", "--frequencies", "500", *args)
    assert error.value.code == 2 and not out.exists()


def test_combination_tables_check_unselected_seat_before_writing(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    thickness = "seat_leather.model.backing.thickness"
    flow = "seat_leather.model.backing.flow_resistivity"
    seats, trim = tmp_path / "seats.csv", tmp_path / "trim.csv"
    header = f"{thickness},{flow}\n"
    seats.write_text(header + "0.08,10000\n0.08,10500\n", encoding="utf-8-sig")
    trim.write_text(
        "headliner.model.flow_resistivity,carpet.model.flow_resistivity\n10000,10000\n10500,10500\n",
        encoding="utf-8",
    )
    args = ("--seed", "19", "--frequencies", "500", "--limit", thickness, "0.07", "0.08")
    args += ("--link-zones", "carpet", "headliner")
    tables = ("--allowed-combinations", str(seats), "--allowed-combinations", str(trim))
    native, checked = tmp_path / "native.json", tmp_path / "checked.json"
    _draw(monkeypatch, candidates, native, *args)
    _draw(monkeypatch, candidates, checked, *args, *tables)
    assert checked.read_bytes() == native.read_bytes()

    # Seed 19 skips the second seat. Both values still occur, but in separate rows.
    seats.write_text(header + "0.08,10000\n0.07,10500\n", encoding="utf-8")
    out = tmp_path / "rejected.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, *args, *tables)
    assert error.value.code == 2 and not out.exists()
    message = capsys.readouterr().err
    assert all(key in message for key in ("profiles[1]", thickness, flow, "0.08", "10500"))


@pytest.mark.parametrize(
    "table",
    [
        "",
        "carpet.scattering,carpet.model.thickness\n",
        "carpet.scattering,carpet.scattering\n0.2,0.2\n",
        "carpet.scattering,carpet.model.thickness\n0.2,0.08\n0.1\n",
        "carpet.scattering,carpet.model.thickness\n0.2,0.08\n0.1,nan\n",
        'carpet.scattering,carpet.model.thickness\n0.2,0.08\n0.1,"0.05',
        "headliner.scattering,carpet.model.thickness\n0.2,0.08\n",
        "headliner.scattering,headliner.model.thickness\n0.2,0.08\n",
        "headliner.model.thickness,headliner.scattering\n0.08,0.2\n",
    ],
)
def test_invalid_or_duplicate_combination_table_leaves_no_file(
    candidates: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
) -> None:
    roof, other = tmp_path / "roof.csv", tmp_path / "other.csv"
    roof.write_text("headliner.scattering,headliner.model.thickness\n0.2,0.08\n", encoding="utf-8")
    other.write_text(table, encoding="utf-8")
    tables = ("--allowed-combinations", str(roof), "--allowed-combinations", str(other))
    out = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        _draw(monkeypatch, candidates, out, "--seed", "19", "--frequencies", "500", *tables)
    assert error.value.code == 2 and not out.exists()
