"""Compare normal-incidence measurements without fitting a material profile."""

import hashlib
import re
import sys
from itertools import permutations
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.__main__ import main
from cabinrir.materials._reflection import (
    covering_radius,
    oblique_radius,
    plane_errors,
    shared_plane_bounds,
)


def _run(monkeypatch: pytest.MonkeyPatch, paths: list[Path], *options: str) -> None:
    air = [] if "--absorption" in options else ["--air", "1.2", "340"]
    args = ["cabinrir", "compare-sweeps", *map(str, paths), *air, *options]
    monkeypatch.setattr(sys, "argv", args)
    main()


def _csv(path: Path, values: list[complex]) -> Path:
    path.write_text("".join(f"{500 * i},{v.real},{v.imag}\n" for i, v in enumerate(values, 1)))
    return path


def _bound(report: str) -> float:
    return float(report.split("lower bound ")[1].split(".\n")[0])


def _absorption(path: Path, rows: str) -> Path:
    path.write_text(f"Hz,alpha_min,alpha_max\n{rows}\n")
    return path


def test_absorption_intervals_overlap_or_touch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a = _absorption(tmp_path / "a.csv", "500,.8,.9\n1000,.64,1")
    b = _absorption(tmp_path / "b.csv", "500,.85,1\n1000,.3,.64")
    _run(monkeypatch, [a, b], "--absorption")
    report = capsys.readouterr().out
    assert _bound(report) == 0 and "Pair " not in report
    assert "Phase unknown" in report and "Air " not in report


def test_later_absorption_intervals_set_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # At 1000 Hz the allowed |R| intervals are [0, 1], [0.6, 1] and [0, 0.2].
    paths = [
        _absorption(tmp_path / f"{i}.csv", f"500,1,1\n1000,{row}")
        for i, row in enumerate(("0,1", "0,.64", ".96,1"))
    ]
    options = ("--absorption", "--max-reflection-error")
    _run(monkeypatch, paths, *options, "0.2")
    report = capsys.readouterr().out
    assert "not ruled out" in report and _bound(report) == pytest.approx(0.2)
    assert "Pair 2-3" in report and "at 1000 Hz" in report
    for path in paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest() in report
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, paths, *options, "0.199")
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out
    assert "No common response" in result.err and _bound(result.err) == pytest.approx(0.2)


def test_reject_invalid_absorption_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    a = _absorption(tmp_path / "a.csv", "500,0,1")
    b = _absorption(tmp_path / "b.csv", "500,.5,.6")
    copy = _absorption(tmp_path / "copy.csv", "500,0.50,0.60")
    other = _absorption(tmp_path / "other.csv", "501,0,1")
    invalid = _absorption(tmp_path / "bad.csv", "500,.8,.7")
    for paths, reason in (
        ([a], "at least two"),
        ([a, b, copy], "identical"),
        ([a, other], "same frequencies"),
        ([a, invalid], "invalid absorption interval"),
    ):
        with pytest.raises(SystemExit) as exc:
            _run(monkeypatch, paths, "--absorption")
        result = capsys.readouterr()
        assert exc.value.code == 2 and not result.out and reason in result.err


@pytest.mark.parametrize(
    "extra",
    [
        "--air 1.2 340",
        "--all-angles",
        "--front-air-m 0",
        "--relative-plane-m 0",
        "--normalized",
        "--reflection",
        "--pressure-velocity",
        "--tube-transfer-m .05 .075",
    ],
)
def test_absorption_rejects_impedance_options(
    extra: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, [Path("a.csv"), Path("b.csv")], "--absorption", *extra.split())
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out
    error = result.err.splitlines()[-1]
    assert "--absorption" in error and extra.split()[0] in error


def test_phase_can_rule_out_a_common_response_despite_close_absorption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # |R| changes by 0.1 while the complex pressure ratio changes by 0.9.
    a = _absorption(tmp_path / "a.csv", "500,.75,.75")
    b = _absorption(tmp_path / "b.csv", "500,.84,.84")
    _run(monkeypatch, [a, b], "--absorption")
    assert _bound(capsys.readouterr().out) == pytest.approx(0.05)
    _run(monkeypatch, [_csv(a, [0.5j]), _csv(b, [-0.4j])], "--reflection")
    assert _bound(capsys.readouterr().out) == pytest.approx(0.45)


def test_only_later_pair_rules_out_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Opposite phases have identical absorption. Only the last bin differs.
    paths = [_csv(tmp_path / f"{i}.csv", [0, r]) for i, r in enumerate([0, 0.5j, -0.5j])]
    for order, pair in [(paths, "2-3"), (paths[::-1], "1-2")]:
        with pytest.raises(SystemExit) as exc:
            _run(monkeypatch, order, "--reflection", "--max-reflection-error", "0.3")
        result = capsys.readouterr()
        assert exc.value.code == 2 and not result.out
        assert "No common response" in result.err
        assert result.err.count("Pair ") == 3
        conflicts = [line for line in result.err.splitlines() if "incompatible" in line]
        assert len(conflicts) == 1 and f"Pair {pair}" in conflicts[0]
        assert "at 1000 Hz" in conflicts[0]
        assert _bound(result.err) == pytest.approx(0.5)
        for path in paths:
            assert hashlib.sha256(path.read_bytes()).hexdigest() in result.err
    _run(monkeypatch, paths, "--reflection", "--max-reflection-error", "0.5")
    assert "not ruled out" in capsys.readouterr().out
    assert set(tmp_path.iterdir()) == set(paths)


@pytest.mark.parametrize("flags", [(), ("--all-angles",)])
def test_pairs_can_agree_while_three_sweeps_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
) -> None:
    # Equilateral triangle of radius 0.6. Half a side is below 0.55, yet a disk
    # of radius 0.55 cannot contain all three complex reflection coefficients.
    points = 0.6 * np.exp(2j * np.pi * np.arange(3) / 3)
    paths = [_csv(tmp_path / f"{i}.csv", [r]) for i, r in enumerate(points)]
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, paths, "--reflection", "--max-reflection-error", "0.55", *flags)
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out
    assert result.err.count("Pair ") == 3 and "incompatible" not in result.err
    assert "Normal incidence | Sweeps 1-2-3 | Covering radius" in result.err
    assert _bound(result.err) == pytest.approx(0.6)
    _run(monkeypatch, paths, "--reflection", "--max-reflection-error", "0.6", *flags)
    result = capsys.readouterr().out
    assert _bound(result) == pytest.approx(0.6)
    assert "still needs verification" in result


def test_support_can_exclude_one_end_of_the_longest_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The longest pair is 1-2. Runs 2-3-4 on a circle centered at zero set
    # the radius. The first frequency is common to every run.
    r = np.array([-0.5, 0.6, -0.36 + 0.48j, -0.36 - 0.48j])
    z = (1 + r) / (1 - r)
    paths = [_csv(tmp_path / f"{i}.csv", [1, value]) for i, value in enumerate(z)]
    for order, support in [(paths, "2-3-4"), (paths[::-1], "1-2-3")]:
        # A common lossless front air path rotates every point equally.
        _run(monkeypatch, order, "--normalized", "--front-air-m", "0.031")
        report = capsys.readouterr().out
        assert f"Sweeps {support} | Covering radius" in report
        assert "1000 Hz" in report
        assert _bound(report) == pytest.approx(0.6)


@pytest.mark.parametrize("cosine", [0.1, 1e-10])
def test_only_oblique_triple_rules_out_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cosine: float,
) -> None:
    # At 1000 Hz the three reflections form an equilateral triangle at this
    # cosine. Every pair admits a radius below 0.09, but the triple needs 0.1.
    r = 0.1 * np.exp(2j * np.pi * np.arange(3) / 3)
    z = (1 + r) / (cosine * (1 - r))
    paths = [_csv(tmp_path / f"{i}.csv", [1, value]) for i, value in enumerate(z)]
    args = ("--normalized", "--max-reflection-error")
    _run(monkeypatch, paths, *args, "0.09")
    assert _bound(capsys.readouterr().out) < 0.09

    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, paths, *args, "0.09", "--all-angles")
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out
    assert "incompatible" not in result.err and _bound(result.err) == pytest.approx(0.1)
    prefix = "Local reaction | Sweeps 1-2-3 | Covering radius "
    line = next(s for s in result.err.splitlines() if s.startswith(prefix))
    radius, angle = line.removeprefix(prefix).split(" at 1000 Hz, cos(theta)=")
    assert float(radius) == pytest.approx(0.1)
    assert float(angle) == pytest.approx(cosine, rel=1e-8, abs=0)

    # Adding the center of the disk changes the supporting indices only.
    center = _csv(tmp_path / "center.csv", [1, 1 / cosine])
    for runs, support in [(paths, "1-2-3"), ([center, *paths], "2-3-4")]:
        _run(monkeypatch, runs, *args, "0.1", "--all-angles")
        report = capsys.readouterr().out
        assert f"Local reaction | Sweeps {support}" in report and "not ruled out" in report
        assert _bound(report) == pytest.approx(0.1)


def test_angular_pair_can_still_set_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [_csv(tmp_path / f"{n}.csv", [n]) for n in (25, 50, 100)]
    _run(monkeypatch, paths, "--normalized", "--all-angles")
    report = capsys.readouterr().out
    assert "cos(theta)=0.02\n" in report
    assert _bound(report) == pytest.approx(1 / 3)


@pytest.mark.parametrize("resistance", [1, 25])
def test_common_gain_does_not_establish_a_second_tube_measurement(
    resistance: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    f = np.arange(500, 2001, 100)
    k = 2 * np.pi * f / 340
    near = resistance * np.cos(k * 0.075) + 1j * np.sin(k * 0.075)
    far = resistance * np.cos(k * 0.125) + 1j * np.sin(k * 0.125)
    paths = [tmp_path / "a.csv", tmp_path / "b.csv"]
    for path, gain in zip(paths, (1, 5 + 3j), strict=True):
        h = (gain * near) / (gain * far)
        np.savetxt(path, np.column_stack((f, h.real, h.imag)), delimiter=",")
    assert paths[0].read_bytes() != paths[1].read_bytes()
    # A distinct first run must not hide a copy of the second.
    first = tmp_path / "first.csv"
    np.savetxt(first, np.column_stack((f, np.zeros_like(f), -np.ones_like(f))), delimiter=",")
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, [first, *paths], "--tube-transfer-m", "0.05", "0.075")
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out
    assert "b.csv: identical impedance" in result.err


def test_pressure_velocity_common_gain_and_relative_delay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    f = np.array([500, 1000, 2000, 4000])
    paths = [tmp_path / "a.csv", tmp_path / "b.csv"]

    def write(path: Path, p: np.ndarray, delay: float = 0.0, resistance: float = 408) -> None:
        u = p / resistance * np.exp(-2j * np.pi * f * delay)
        np.savetxt(path, np.column_stack((f, p.real, p.imag, u.real, u.imag)), delimiter=",")

    # Exactly the same load despite changing the drive in both channels.
    write(paths[0], np.array([1.0, 1j, 1e-180, 1e180]))
    drive = np.exp(1j * f / 1000)
    write(paths[1], drive)
    with pytest.raises(SystemExit):
        _run(monkeypatch, paths, "--pressure-velocity")
    assert "identical impedance" in capsys.readouterr().err

    # A one-sample lag in velocity alone gives R = j tan(π f / 48000).
    write(paths[1], drive, 1 / 48000)
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, paths, "--pressure-velocity", "--max-reflection-error", "0.1")
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out and "4000 Hz" in result.err
    assert _bound(result.err) == pytest.approx(np.tan(np.pi / 12) / 2)
    for path in paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest() in result.err

    # The same lag in both runs hides the timing error from a repeat check.
    write(paths[0], drive, 1 / 48000, resistance=410)
    _run(monkeypatch, paths, "--pressure-velocity", "--max-reflection-error", "0.1")
    assert _bound(capsys.readouterr().out) == pytest.approx(0.001310265)


def test_relative_plane_does_not_correct_the_nominal_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = np.array([0.5, -0.5j, -0.5])
    phase = 4 * np.pi * np.array([500, 1000, 1500]) / 340
    shifted = reference * np.exp(-1j * phase * 0.003)
    a = _csv(tmp_path / "a.csv", list(reference))
    b = _csv(tmp_path / "b.csv", list(shifted))
    options = ("--reflection", "--front-air-m", "0.01", "--max-reflection-error", "0.02")
    for paths, sign in (([a, b], 1), ([b, a], -1)):
        with pytest.raises(SystemExit) as exc:
            _run(monkeypatch, paths, *options, "--relative-plane-m", "0.005")
        report = capsys.readouterr()
        assert exc.value.code == 2 and not report.out
        assert "incompatible" in report.err and "nominal" in report.err
        assert _bound(report.err) == pytest.approx(0.5 * np.sin(phase[-1] * 0.003 / 2))
        best = re.search(
            r"Best half-distance in \[0\.0, (\S+)\] \| Tested shift (\S+) m", report.err
        )
        assert best and float(best[1]) < 5e-8
        assert float(best[2]) == pytest.approx(sign * 0.003)
        worst = re.search(r"Worst half-distance (\S+) at 1500 Hz", report.err)
        assert worst and float(worst[1]) == pytest.approx(0.5 * np.sin(phase[-1] * 0.008 / 2))

    # The worst allowed shift exceeds 0.05, but the nominal pair still passes.
    _run(monkeypatch, [a, b], *options[:-1], "0.05", "--relative-plane-m", "0.005")
    assert "not ruled out" in capsys.readouterr().out


def test_relative_plane_uses_one_shift_per_pair_and_keeps_the_joint_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The two frequencies of pair 1-2 align at opposite ends of the shift interval.
    a = np.pi / 6
    first = _csv(tmp_path / "a.csv", [-0.5, -0.5])
    second = _csv(tmp_path / "b.csv", [-0.5 * np.exp(-1j * a), -0.5 * np.exp(2j * a)])
    third = _csv(tmp_path / "c.csv", [0.0, 0.5 * np.exp(1j * a)])
    paths = [first, second, third]
    _run(monkeypatch, paths, "--reflection")
    nominal = capsys.readouterr().out
    _run(monkeypatch, paths, "--reflection", "--relative-plane-m", "0")
    assert capsys.readouterr().out == nominal
    distance = a * 340 / (4 * np.pi * 500)
    _run(monkeypatch, paths, "--reflection", "--relative-plane-m", str(distance))
    report = capsys.readouterr().out
    assert "Sweeps 1-2-3" in report and _bound(report) == _bound(nominal)
    assert report.count("Best half-distance") == report.count("Worst half-distance") == 3
    pair = re.search(r"Best half-distance in \[(\S+), (\S+)\] \| Tested shift (\S+) m", report)
    assert pair and float(pair[1]) <= np.sin(2 * a / 3) / 2 <= float(pair[2]) + 1e-15
    assert float(pair[3]) == pytest.approx(-distance / 3)


def test_plane_errors_cover_both_signs_and_interior_maxima() -> None:
    # The first two arcs straddle the phase wrap. The third reaches
    # opposition inside the interval, where testing just the ends fails.
    measured = np.array([-0.5 + 0.1j, -0.5 - 0.1j, 0.5j, 0.0, 0.3, 0.4, 0.5])
    predicted = np.array([-0.6 - 0.1j, -0.6 + 0.1j, 0.7, 0.8j, 0.0, 0.4, 0.5])
    radius = np.array([0.2, 0.2, np.pi, 0.2, 1.0, 1e-10, 4 * np.pi])
    offsets = np.linspace(-1, 1, 4097)[:, None]
    sampled = np.abs(measured * np.exp(1j * offsets * radius) - predicted)
    errors = plane_errors(measured, predicted, radius)
    np.testing.assert_allclose(errors, sampled.max(axis=0), rtol=1e-13)
    assert errors[2] == 1.2 and errors[2] > sampled[[0, -1], 2].max()
    np.testing.assert_array_equal(errors[3:5], [0.8, 0.3])
    np.testing.assert_allclose(
        plane_errors(measured, predicted, radius * 0), abs(measured - predicted)
    )


def test_one_plane_cannot_align_individually_correctable_frequencies() -> None:
    # Each bin alone aligns at an endpoint. A common shift minimizes
    # the larger chord where a(1-x) = 2a(1+x), including across ±π.
    a = np.pi / 6
    radius = np.array([a, 2 * a])
    predicted = np.array([-0.5, -0.5], complex)
    measured = predicted * np.exp(1j * np.array([-a, 2 * a]))
    lower, peak, x = shared_plane_bounds(measured, predicted, radius)
    assert lower <= np.sin(2 * a / 3) <= peak <= lower + 1e-7
    assert x == pytest.approx(-1 / 3)
    assert peak == np.max(np.abs(measured * np.exp(1j * x * radius) - predicted))


def test_one_shift_for_two_passive_reflection_disks() -> None:
    # Each bin can reach its center at a different endpoint. Choose unequal
    # radii so the decreasing and increasing distances meet at x = -1/4.
    a = np.pi / 6
    phase = np.array([a, 2 * a])
    centers = np.array([0.5, 0.5], complex)
    measured = centers * np.exp(1j * np.array([-a, 2 * a]))
    radii = np.sin([5 * a / 8, 3 * a / 4]) - 0.2
    lower, peak, x = shared_plane_bounds(measured, centers, phase, disk_radius=radii)
    assert lower <= 0.2 <= peak + 1e-15 and peak - lower <= 1e-7
    assert x == pytest.approx(-0.25)
    assert peak == np.max(np.abs(measured * np.exp(1j * x * phase) - centers) - radii)


@pytest.mark.parametrize("x", [-1.0, -0.37, 0.0, 1.0])
def test_shared_plane_recovers_a_shift_across_phase_wraps(x: float) -> None:
    radius = np.array([0.5, 7.0, 13.2, 26.8])
    predicted = np.array([0.5, -0.4j, 0.0, 0.9 + 0.1j])
    measured = predicted * np.exp(-1j * x * radius)
    lower, peak, shift = shared_plane_bounds(measured, predicted, radius)
    assert lower == 0 and peak <= 1e-7
    assert shift == pytest.approx(x)


def test_unresolved_plane_keeps_magnitude_bound_and_nominal_peak() -> None:
    measured = np.array([0.0, 0.5j])
    predicted = np.array([0.3j, 0.6])
    lower, peak, shift = shared_plane_bounds(measured, predicted, np.array([1e20, 2e20]))
    assert lower == pytest.approx(0.3) and shift == 0
    assert peak == np.max(abs(measured - predicted))
    lower, peak, shift = shared_plane_bounds(
        measured, predicted, np.array([1e20, 2e20]), disk_radius=np.array([0.25, 0.2])
    )
    assert lower == pytest.approx(0.05) and shift == 0
    assert peak == pytest.approx(abs(0.5j - 0.6) - 0.2)


def test_covering_radius_handles_degenerate_triangles() -> None:
    # Coincident, repeated, collinear, right, obtuse, nearly coincident and tiny acute.
    x = np.zeros(7, dtype=complex)
    y = np.array([0, 0, 0.2, 0.3, 0.3, 1e-16, 1e-180])
    z = np.array([0, 0.8, 0.8, 0.4j, -0.3 + 0.8j, 0.6j, 1e-180 * np.exp(1j * np.pi / 3)])
    with np.errstate(all="raise"):
        radii = covering_radius(x, y, z)
    np.testing.assert_allclose(radii, [0, 0.4, 0.4, 0.25, 0.5, 0.3, 1e-180 / np.sqrt(3)])


def test_oblique_support_with_a_displaced_circle() -> None:
    # At the peak the reflection circle's center is on the imaginary axis.
    # Make a triangle around 0.25j, then vary the incidence cosine by scaling Y.
    r = 0.25j + 0.2 * np.exp(2j * np.pi * np.arange(3) / 3)
    u = np.array([1e-180, 0.1, 0.99, 1.1])
    admittances = ((1 - r) / (1 + r))[:, None] * u
    for order in permutations(admittances):
        with np.errstate(all="raise"):
            radius, cosine = oblique_radius(*order)
        # The last stationary point lies outside the physical interval.
        np.testing.assert_allclose(radius, [0.2, 0.2, 0.2, 0], rtol=1e-13)
        np.testing.assert_allclose(cosine[:3], u[:3], rtol=1e-13)


def test_large_admittance_spread_preserves_the_peak_in_any_order() -> None:
    z = np.array([0.0006 - 0.0002j, 67 - 10000j, 441116 - 564218j])[:, None]
    # Even this rounded cosine rules out a budget of 0.9999562.
    uz = 0.037894 * z
    lower = covering_radius(*((uz - 1) / (uz + 1)))
    assert lower[0] > 0.9999562
    for order in permutations(1 / z):
        radius, _ = oblique_radius(*order)
        np.testing.assert_allclose(radius, lower, atol=2e-14, rtol=0)


def test_no_extra_oblique_candidate_for_degenerate_admittances() -> None:
    # Coincident, two equal, collinear and on a circle enclosing the origin.
    x = np.array([1, 1, 1, 1], dtype=complex)
    y = np.array([1, 1, 1 + 1j, 0.5 + 1j])
    z = np.array([1, 2, 1 + 2j, 0.5 - 1j])
    with np.errstate(all="raise"):
        radius, _ = oblique_radius(x, y, z)
    np.testing.assert_array_equal(radius, 0)


@pytest.mark.parametrize("normalized", [False, True])
def test_peak_at_oblique_incidence_after_front_air_correction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    normalized: bool,
) -> None:
    # A quarter wave of air at 500 Hz inverts each normalized resistance.
    scale = 1 if normalized else 408
    paths = [_csv(tmp_path / f"{r}.csv", [scale / r]) for r in (100, 25)]
    options = ["--front-air-m", "0.17"]
    if normalized:
        options.append("--normalized")
    _run(monkeypatch, paths, *options)
    normal = capsys.readouterr().out
    assert _bound(normal) == pytest.approx((99 / 101 - 24 / 26) / 2)
    assert "cos(theta)" not in normal
    with pytest.raises(SystemExit):
        _run(monkeypatch, paths, *options, "--all-angles", "--max-reflection-error", "0.15")
    angular = capsys.readouterr().err
    # For two real admittances, the maximum is at their geometric mean.
    assert "local reaction" in angular and "500 Hz" in angular
    assert re.search(r"cos\(theta\)=0\.02 ", angular)
    assert _bound(angular) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "other, flags, message",
    [
        (None, [], "at least two"),
        ("501,1,0", [], "same frequencies"),
        ("500,2,0", [], "identical"),
        ("500,1,0", ["--reflection"], "|R| < 1"),
        ("500,nan,1", [], "finite"),
        ("500,1,0", ["--max-reflection-error", "nan"], "finite positive"),
        ("500,1,0", ["--max-reflection-error", "0"], "finite positive"),
        ("500,1,0", ["--relative-plane-m", "-0.1"], "finite nonnegative"),
        ("500,1,0", ["--relative-plane-m", "nan"], "finite nonnegative"),
        ("500,1,0", ["--relative-plane-m", "inf"], "finite nonnegative"),
        ("500,1,0", ["--relative-plane-m", "1e308"], "comparison failed"),
        ("500,1,0", ["--relative-plane-m", "0", "--all-angles"], "cannot be used"),
        ("500,1,0", ["--relative-plane-m", "1", "--relative-plane-m=0"], "only once"),
    ],
)
def test_reject_invalid_comparisons(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    other: str | None,
    flags: list[str],
    message: str,
) -> None:
    paths = [_csv(tmp_path / "a.csv", [0.1])]
    if other is not None:
        paths += [_csv(tmp_path / "b.csv", [0.2 if flags else 2]), tmp_path / "c.csv"]
        paths[-1].write_text(other)
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, paths, *flags)
    result = capsys.readouterr()
    assert exc.value.code == 2 and message in result.err and not result.out
