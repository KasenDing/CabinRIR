"""Compare pointwise and band absorption readings without assigning a phase."""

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


def test_band_intervals_compare_ranges_in_absorption_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "octaves.csv"
    # At 500 Hz the low edge reaches the interval even though the center misses it.
    path.write_text(HEADER + "500,0.16,0.18\n1000,0.8,0.9\n2000,0.2,0.22\n")
    args = "--absorption-band octave normal --fixed-layers 1".split()
    _run(monkeypatch, CONFIG / "illustrative_cabin.json", "carpet", path, *args)
    text = capsys.readouterr().out
    assert sha256(path.read_bytes()).hexdigest() in text
    assert "Measured α | Saved gap | Passive gap" in text and "ΔR" not in text
    assert "area fraction" not in text
    rows = [line.split(" | ") for line in text.splitlines()[-3:]]
    assert rows[0][9] == "[0.16, 0.18]" and float(rows[0][4]) > 0.18
    np.testing.assert_allclose(
        np.array([row[-2:] for row in rows], dtype=float),
        [[0, 0], [0.667058352 - 0.8, 0], [0.667058352 - 0.22, 0.365906264 - 0.22]],
        atol=1e-8,
    )


def test_local_range_without_measurements_reports_the_normal_center_and_angle_extrema(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cabinrir.materials import load_material_profile

    path = CONFIG / "illustrative_cabin.json"
    args = "--response headliner --frequencies 1000 --absorption-band octave local-range".split()
    monkeypatch.setattr(sys, "argv", ["cabinrir", "check-materials", str(path), *args])
    main()
    output = capsys.readouterr().out
    assert "Normal center α" in output and "Minimum angle limit" not in output
    row = output.splitlines()[-1].split(" | ")
    profile = load_material_profile(path)
    grid, alpha = profile.sample_absorption_band(
        "headliner", 1000, width="octave", incidence="normal"
    )
    assert row[3] == "257" and float(row[4]) == pytest.approx(alpha[128])
    assert row[5] == "0" and float(row[6]) == pytest.approx(
        profile.absorption_range("headliner", grid)[:, 1].max()
    )


def test_local_range_finds_the_first_angle_limit_on_either_side_of_a_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "window.csv"
    path.write_text(HEADER + "500,.16,.20\n630,.01,.05\n1000,.009,.01\n2000,1,1\n4000,0,0\n")
    args = "--air 1.15 350 --absorption-band third-octave local-range".split()
    _run(monkeypatch, CONFIG / "illustrative_cabin.json", "glass_side_rear", path, *args)
    text = capsys.readouterr().out
    assert sha256(path.read_bytes()).hexdigest() in text
    assert "Minimum angle limit (deg)" in text and "area fraction" not in text
    rows = [line.split(" | ") for line in text.splitlines()[-5:]]
    # For a pure resistance solve α = 4x/(1+x)² with x = R cos(θ)/Z0.
    # Moving from normal to grazing meets the larger root first.
    ratio = 41000 / (1.15 * 350)
    x = 0.16 / (1 + np.sqrt(1 - 0.16)) ** 2
    y = 0.01 / (1 + np.sqrt(1 - 0.01)) ** 2
    angles = np.degrees(np.arccos(np.array([1 / x, y, 1]) / ratio))
    actual = [float(row[-1]) for row in rows]
    assert actual[1] == 0 and actual[-1] == 90
    np.testing.assert_array_equal([actual[0], actual[2], actual[3]], np.ceil(angles * 100) / 100)
    assert all(row[5:7] == ["0", "1"] and float(row[-2]) == 0 for row in rows)


def test_local_range_compares_the_full_band_with_the_installed_roof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cabinrir.materials import Air
    from cabinrir.materials.randomizer import _load_for_surface

    path = tmp_path / "roof.csv"
    path.write_text(HEADER + "630,.29,.33\n1000,.27,.31\n")
    args = "--absorption-band third-octave local-range".split()
    _run(monkeypatch, CONFIG / "illustrative_cabin.json", "headliner", path, *args)
    first, second = capsys.readouterr().out.splitlines()[-2:]
    assert first.endswith(" | unreachable") and float(first.split(" | ")[-2]) < -0.06
    assert second.endswith(" | 60.09")

    donor = CONFIG.parent / "examples/layered_headliner.json"
    _run(monkeypatch, donor, "headliner", path, *args)
    rows = capsys.readouterr().out.splitlines()[-2:]
    model = _load_for_surface(donor, "headliner").surfaces["headliner"].model
    for row, center, upper in zip(rows, (630, 1000), (0.33, 0.31)):
        grid = center * np.exp2(np.linspace(-1 / 6, 1 / 6, 129))
        z = model.surface_impedance(grid) / Air().z0
        limit = float(row.split(" | ")[-1])
        assert 88 < limit < 89
        # The lower envelope is at one of the two endpoints. Normal is too high.
        assert np.min(1 - abs((z - 1) / (z + 1)) ** 2) > upper
        edge = z * np.cos(np.deg2rad([limit - 0.01, limit]))[:, None]
        lower = np.min(1 - abs((edge - 1) / (edge + 1)) ** 2, axis=1)
        assert lower[0] > upper >= lower[1]


def test_local_range_rejects_partial_bands_and_unknown_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    donor = CONFIG.parent / "examples/layered_headliner.json"
    path = tmp_path / "valid.csv"
    path.write_text(HEADER + "1000,.27,.31\n")
    other = tmp_path / "invalid.csv"
    args = "--absorption-band third-octave local-range".split()
    for center in (500, 2000):
        other.write_text(HEADER + f"{center},.2,.3\n")
        with pytest.raises(SystemExit):
            _run(monkeypatch, donor, "headliner", path, *args, "--compare-absorption", str(other))
        result = capsys.readouterr()
        assert not result.out and "outside [500, 2000] Hz" in result.err
    with pytest.raises(SystemExit):
        _run(monkeypatch, donor, "headliner", path, *args, "--fixed-layers", "1")
    result = capsys.readouterr()
    assert not result.out and "--fixed-layers" in result.err


@pytest.mark.parametrize("incidence", ["diffuse", "extended-diffuse"])
def test_third_octave_comparison_uses_requested_incidence_and_air(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    incidence: str,
) -> None:
    from cabinrir.materials import Air, load_material_profile

    profile = CONFIG / "illustrative_cabin.json"
    path = tmp_path / "third.csv"
    path.write_text(HEADER + "1000,0.95,1\n")
    args = ("--air", "1.15", "350", "--absorption-band", "third-octave", incidence)
    _run(monkeypatch, profile, "headliner", path, *args)
    output = capsys.readouterr().out
    assert f"third-octave | {incidence}" in output and "Passive gap" not in output
    row = output.splitlines()[-1].split(" | ")
    grid = 1000 * np.exp2(np.linspace(-1 / 6, 1 / 6, 129))
    surface = load_material_profile(profile).surfaces["headliner"]
    alpha = surface.diffuse_absorption(
        grid, air=Air(rho0=1.15, c0=350), extended_reaction=incidence == "extended-diffuse"
    )
    assert row[3] == "129" and float(row[-1]) == pytest.approx(alpha.max() - 0.95)
    assert f"Saved area fraction ≤ {0.05 / (1 - alpha.max()):.9g} at 1000 Hz" in output


@pytest.mark.parametrize("incidence", ["diffuse", "extended-diffuse"])
def test_dashboard_area_uses_the_tightest_band(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    incidence: str,
) -> None:
    from cabinrir.materials import compose_material_profile, load_material_profile

    tag = "dashboard_trim"
    profile = compose_material_profile(
        load_material_profile(CONFIG / "illustrative_cabin.json"),
        CONFIG.parent / "examples/dash_insulator.json",
        zones=[tag],
        frequencies_hz=[500, 5000],
    )
    saved = tmp_path / "dash.json"
    saved.write_text(json.dumps(profile.to_dict()), encoding="utf-8")
    reading = tmp_path / "chamber.csv"
    # Aretz and Vorländer (2011), Fig. 1, plus a nonbinding final band.
    reading.write_text(HEADER + "1000,.25,.29\n2000,.14,.18\n4000,.11,.15\n5000,0,1\n")
    args = ("--absorption-band", "third-octave", incidence)
    _run(monkeypatch, saved, tag, reading, *args)
    text = capsys.readouterr().out
    _run(monkeypatch, CONFIG.parent / "examples/dash_insulator.json", tag, reading, *args)
    assert capsys.readouterr().out == text.replace("p1.liner", "liner")
    line = next(s for s in text.splitlines() if s.startswith("Saved area fraction"))
    assert line.endswith(" at 4000 Hz") and "Fixed-layer area" not in text
    share = float(line.split("≤ ")[1].split()[0])
    # Even with a perfectly reflecting remainder, more lining misses the upper reading.
    grid = np.linspace(4000 * 2 ** (-1 / 6), 4000 * 2 ** (1 / 6), 513)
    alpha = profile.surfaces[tag].diffuse_absorption(
        grid, extended_reaction=incidence == "extended-diffuse"
    )
    assert (share * alpha).min() == pytest.approx(0.15, abs=1e-8)
    assert np.all((share + 0.001) * alpha > 0.15)
    reading.write_text(HEADER + "500,0,1\n")
    with pytest.raises(SystemExit, match="2"):
        _run(monkeypatch, saved, tag, reading, *args)
    result = capsys.readouterr()
    assert not result.out and "p1.liner" in result.err


def test_fixed_facing_and_saved_roof_have_separate_area_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reading = tmp_path / "open.csv"
    # Widen the 4 kHz upper edge by 0.01 to separate the two limiting frequencies.
    reading.write_text(HEADER + "2000,.23,.27\n4000,.26,.33\n8000,.33,.41\n")
    args = "--absorption-band third-octave extended-diffuse --fixed-layers 1".split()
    _run(monkeypatch, CONFIG / "illustrative_cabin.json", "headliner", reading, *args)
    text = capsys.readouterr().out
    # The rigid-backed panel is most constrained at 4 kHz, the free load at 8 kHz.
    assert "Saved area fraction ≤ 0.457" in text
    assert "Fixed-layer area fraction ≤ 0.519" in text
    limits = [s.split()[-2] for s in text.splitlines() if "area fraction ≤" in s]
    assert limits == ["4000", "8000"]


def test_area_bounds_restart_for_each_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [tmp_path / f"{i}.csv" for i in range(3)]
    for path, interval in zip(paths, ("0,0", "1,1", "0,1"), strict=True):
        path.write_text(HEADER + f"500,{interval}\n")
    extra = [arg for path in paths[1:] for arg in ("--compare-absorption", str(path))]
    _run(
        monkeypatch,
        CONFIG / "illustrative_cabin.json",
        "door_panel",
        paths[0],
        "--absorption-band",
        "octave",
        "diffuse",
        *extra,
    )
    text = capsys.readouterr().out
    assert text.count("Saved area fraction ≤ 0 at 500 Hz") == 2
    assert text.count("Saved area fraction ≤ 1 (no restriction)") == 1


def test_band_comparison_checks_edges_and_rejects_pointwise_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    profile = CONFIG / "trim_comparison.json"
    valid = tmp_path / "valid.csv"
    valid.write_text(HEADER + "2500,0,1\n")
    outside = tmp_path / "edge.csv"
    outside.write_text(HEADER + "3000,0,1\n")  # Center inside the source band, upper edge outside.
    args = "--air 1.204 343 --absorption-band octave normal --fixed-layers 1".split()
    for extra, error in (
        (("--compare-absorption", str(outside)), "1 of 2 comparisons failed"),
        (("--max-reflection-error", "0.5"), "--max-reflection-error"),
        (("--gap-range-m", "0", "0.1"), "--gap-range-m"),
    ):
        with pytest.raises(SystemExit, match="2"):
            _run(monkeypatch, profile, "carpet", valid, *args, *extra)
        result = capsys.readouterr()
        assert not result.out and error in result.err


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
    assert "not ruled out" in out and "Phase unknown" in out and "area fraction" not in out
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


@pytest.mark.parametrize(
    "resistance, readings, gap_error",
    [(4337, (0.11, 0.28, 0.63), 0.21374359), (493, (0.08, 0.16, 0.47), 0.0121504)],
)
def test_whole_carpet_resistance_at_the_face(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    resistance: int,
    readings: tuple[float, float, float],
    gap_error: float,
) -> None:
    # Nishio and Hattori, US 7846282 B2, Table 4. The saved 20 mm gap is synthetic.
    data = json.loads((CONFIG / "illustrative_cabin.json").read_bytes())
    carpet = data["surfaces"]["carpet"]
    carpet["model_source"] = "trim"
    carpet["model"] = dict(
        type="resistive_facing",
        specific_resistance=resistance,
        backing=dict(type="rigid_air_gap", depth=0.020),
    )
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(data))
    path = tmp_path / "carpet.csv"
    rows = [
        f"{hz},{a - 0.005:.3f},{a + 0.005:.3f}\n" for hz, a in zip((1000, 2000, 4000), readings)
    ]
    path.write_text(HEADER + "".join(rows))
    args = "--fixed-layers 1 --gap-range-m 0 0.1715".split()
    _run(monkeypatch, profile, "carpet", path, *args)
    passive, gap = capsys.readouterr().out.splitlines()[-2:]
    z0 = 1.204 * 343
    minimum = (resistance - z0) / (resistance + z0)
    expected = max(0, minimum - np.sqrt(1 - (max(readings) - 0.005)))
    assert "Passive load after layer 1" in passive
    assert float(passive.split("lower bound ")[1].split()[0]) == pytest.approx(expected)
    assert "One rigid-backed air gap" in gap
    assert float(gap.split("lower bound ")[1].split()[0]) == pytest.approx(gap_error, abs=1e-7)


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


def test_one_gap_per_c4_mounting_keeps_saved_model_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Lupescu et al., Fig. 7e. Allow ±0.02 for each plotted absorption reading.
    direct, cavity = tmp_path / "direct.csv", tmp_path / "30mm.csv"
    direct.write_text(HEADER + "1500,0.26,0.30\n2000,0.46,0.50\n3000,0.69,0.73\n4000,0.84,0.88\n")
    cavity.write_text(HEADER + "1500,0.90,0.94\n2000,0.90,0.94\n3000,0.85,0.89\n4000,0.79,0.83\n")
    args = "--air 1.204 343 --fixed-layers 1 --gap-range-m 0 0.06 --max-reflection-error 0.1"
    # Both files admit a gap meeting 0.1. Only the cavity file rejects the saved stack.
    repeats = ("--compare-absorption", str(cavity), "--compare-absorption", str(direct))
    with pytest.raises(SystemExit) as exc:
        _run(
            monkeypatch, CONFIG / "trim_comparison.json", "carpet", direct, *args.split(), *repeats
        )
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out and "1 of 3 comparisons failed" in result.err
    rows = [s.split(" | ") for s in result.err.splitlines() if s.startswith("One rigid-backed")]
    expected = [(0.00450922, 0.00121102), (0.02663089, 0.02602919), (0.00450922, 0.00121102)]
    assert len(rows) == len(expected)
    for row, (bound, depth) in zip(rows, expected):
        assert row[:2] == ["One rigid-backed air gap", "[0, 0.06] m"]
        lower = float(row[2].removeprefix("Peak |ΔR| lower bound "))
        at, gap, unit = row[3].split()
        achieved = row[4].removeprefix("Peak distance to magnitude intervals ")
        assert (at, unit) == ("At", "m") and float(gap) == pytest.approx(depth, abs=1e-6)
        assert bound - 1e-6 <= lower <= float(achieved) <= bound + 1e-6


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
        ("--gap-range-m", "0", "0.06"),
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
