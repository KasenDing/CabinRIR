"""Offline tests of paired measured yaw with frozen, synthetic steering."""

import csv
from dataclasses import replace
from itertools import permutations, product
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG as ANGLES
from cabinrir.calibration.mcvampire import MeasuredResponse

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def yaw(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _steering import yaw

    return yaw


def test_angles_are_independent_and_forward_slice_is_unchanged(yaw: ModuleType) -> None:
    from _steering.weights import evaluate

    rng = np.random.default_rng(19)
    shape = (3, len(ANGLES), 4, 5)
    measured = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    beams = measured[:, 0] + 0.5j
    delta = yaw.yaw_scores(beams, measured)
    zero = ANGLES.index(0)
    _, forward = evaluate(beams, measured[:, zero])
    np.testing.assert_allclose(delta[:, zero, zero], forward.ravel(), atol=1e-12)
    for k, (t, i) in enumerate(permutations(range(3), 2)):
        for a, b in ((90, -15), (0, 45), (-60, 0), (30, 30)):
            # Independently rebuild the two-source task, with one selected sweep per seat.
            pair = np.stack([measured[t, ANGLES.index(a)], measured[i, ANGLES.index(b)]])
            _, reference = evaluate(beams[[t, i]], pair)
            assert delta[k, ANGLES.index(a), ANGLES.index(b)] == pytest.approx(reference[0, 0])


def test_complete_signed_table_and_analytical_scores(yaw: ModuleType, tmp_path: Path) -> None:
    output = tmp_path / "turns.csv"
    measured = np.ones((8, len(ANGLES), 2, 1), dtype=complex)
    measured[:, :, 1, 0] = np.arange(1, 9)[:, None] + np.array(ANGLES) / 100
    first = np.zeros((8, 2, 1), dtype=complex)
    first[:, 0] = 1
    report = yaw.yaw_report({"Nearest": first, "Box": first[:, ::-1]}, measured, output)
    for changed, count in (("Neither", 56), ("Target", 560), ("Interferer", 560), ("Both", 5600)):
        assert any(f"| {changed} | Box |" in s and f"0/{count} |" in s for s in report.splitlines())
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = product(permutations(range(1, 9), 2), ANGLES, ANGLES)
    for row, ((t, i), a, b) in zip(rows, cases, strict=True):
        assert tuple(map(int, list(row.values())[:4])) == (t, i, a, b)
        x, y = t + a / 100, i + b / 100
        ratio = (1 + y**2) / (1 + x**2)
        assert float(row["nearest_db"]) == pytest.approx(10 * np.log10(ratio))
        assert float(row["box_db"]) == pytest.approx(10 * np.log10(ratio * (x / y) ** 2))
    with pytest.raises(FileExistsError):
        yaw.yaw_report({"Nearest": first, "Box": first}, measured, output)


def test_forward_comparison_preserves_the_seat_pair(yaw: ModuleType) -> None:
    # Differences of medians would give -2 instead of the paired median +1.
    a = np.zeros((6, len(ANGLES), len(ANGLES)))
    a[:] = np.array([0, 10, 11, 0, 10, 11])[:, None, None]
    a[:, np.array(ANGLES) != 0] += np.array([1, -2, 1, 1, -2, 1])[:, None, None]
    report = yaw.summarize({"Nearest": a, "Box": a})
    lines = [line for line in report.splitlines() if " | Box |" in line]
    assert [line.split("|")[-2].strip() for line in lines] == ["+0.00", "+1.00", "+0.00", "+1.00"]


def test_invalid_turned_sweep_aborts_whole_report(yaw: ModuleType, tmp_path: Path) -> None:
    output = tmp_path / "turns.csv"
    arrays = np.ones((2, len(ANGLES), 2, 1), dtype=complex)
    model = arrays[:, 0].copy()
    for bad in (arrays[:1], arrays[:, :-1], arrays[:, :, :1], arrays[:, 0]):
        with pytest.raises(ValueError, match="matching"):
            yaw.yaw_scores(model, bad)
    for value in (0, np.nan):
        arrays[1, -1] = value
        with pytest.raises(ValueError, match="silent|finite"):
            yaw.yaw_report({"Nearest": model, "Box": model}, arrays, output)
        assert not output.exists()


def test_signed_angle_order_per_seat(yaw: ModuleType) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    mics = np.zeros((14, 3))
    records = [
        MeasuredResponse(
            "synthetic",
            np.full(3, i),
            np.array([-np.cos(np.deg2rad(angle)), -np.sin(np.deg2rad(angle)), 0]),
            mics,
            angle,
            np.full((14, 1), i * 1000 + angle),
        )
        for i in range(8)
        for angle in (ANGLES if i % 2 else reversed(ANGLES))
    ]
    from _arrivals.early import ordered_mouths

    points = np.stack([r.source_m for r in ordered_mouths(records)]).reshape(8, len(ANGLES), 3)
    expected_y = np.arange(8)[:, None] - 0.07 * np.sin(np.deg2rad(ANGLES))
    np.testing.assert_allclose(points[:, :, 1], expected_y, rtol=0, atol=1e-14)
    raw = yaw.ordered_sweeps(records)
    np.testing.assert_array_equal(raw[:, :, 0, 0], np.arange(8)[:, None] * 1000 + ANGLES)
    with pytest.raises(ValueError, match="angles"):
        yaw.ordered_sweeps(records[1:])
    records[-1] = replace(records[-1], microphones_m=mics + 0.01)
    with pytest.raises(ValueError, match="microphone"):
        yaw.ordered_sweeps(records)


def test_no_overwrite_or_output_for_unverified_archive(
    yaw: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from archive import compare_wave_steering as cli

    monkeypatch.setenv("CABINRIR_PFFDTD_TRIAL", str(tmp_path))
    source = tmp_path / "uncertain.zip"
    source.write_bytes(b"invalid")
    dest = tmp_path / "results.csv"
    command = [str(source), "--hybrid", "--yaw-csv", str(dest)]
    with pytest.raises(SystemExit):
        cli.main(command)
    assert "wrong size" in capsys.readouterr().err and not dest.exists()
    with pytest.raises(SystemExit):
        cli.main([*command[:-1], str(tmp_path / "missing" / "scores.csv")])
    assert "existing directory" in capsys.readouterr().err
    dest.write_bytes(b"keep")
    with pytest.raises(SystemExit):
        cli.main(command)
    assert "new file" in capsys.readouterr().err and dest.read_bytes() == b"keep"


def test_target_position_changes_only_the_beam(yaw: ModuleType) -> None:
    from _steering.weights import evaluate

    rng = np.random.default_rng(223)
    shape = (3, len(ANGLES), 4, 5)
    measured = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    beams = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    fixed, matched, reversed_sign = yaw.target_scores(beams, measured)
    zero = ANGLES.index(0)
    reference = yaw.yaw_scores(beams[:, zero], measured)[:, :, zero]
    np.testing.assert_allclose(fixed, reference, atol=1e-12)
    for values in (matched, reversed_sign):
        assert values.shape == reference.shape
        np.testing.assert_allclose(values[:, zero], fixed[:, zero], atol=1e-12)

    for k, (t, i) in enumerate(permutations(range(3), 2)):
        for j, angle in enumerate(ANGLES):
            pair = np.stack([measured[t, j], measured[i, zero]])
            for scores, selected in ((matched, angle), (reversed_sign, -angle)):
                # The same target weights act on both measured sources.
                steering = np.stack([beams[t, ANGLES.index(selected)], beams[i, zero]])
                _, expected = evaluate(steering, pair)
                assert scores[k, j] == pytest.approx(expected[0, 0], abs=1e-12)


def test_invalid_target_positions_or_measurements(yaw: ModuleType) -> None:
    good = np.ones((2, len(ANGLES), 3, 4), dtype=complex)
    for bad in (good[:1], good[:, 0], good[:, :-1], good[:, :, :0]):
        with pytest.raises(ValueError):
            yaw.target_scores(bad, bad)
    with pytest.raises(ValueError):
        yaw.target_scores(good[..., :-1], good)
    for value in (0, np.nan):
        bad = good.copy()
        bad[1, ANGLES.index(-30)] = value
        with pytest.raises(ValueError):
            yaw.target_scores(bad, good)
        with pytest.raises(ValueError):
            yaw.target_scores(good, bad)


def test_phase_and_level_controls_preserve_each_microphone(yaw: ModuleType) -> None:
    from archive.compare_beamforming import free_controls

    # Change only one channel of a two-microphone beam away from forward.
    free = np.ones((2, len(ANGLES), 2, 1), dtype=complex)
    free[:, :, 1] = 2j
    free[1, ANGLES.index(-45), 1] = -3
    phase, level = free_controls(free)
    expected = free.copy()
    expected[1, ANGLES.index(-45), 1] = -2
    np.testing.assert_allclose(phase, expected)
    expected[1, ANGLES.index(-45), 1] = 3j
    np.testing.assert_allclose(level, expected)

    # Identical positions give no wins, including against a fixed nearest beam.
    flat = np.ones_like(free)
    models = dict.fromkeys(("Nearest", "Box", "MPV direct", "MPV"), flat)
    report = yaw.position_report(models, flat)
    assert report.count("| +0.00 | 0 | 0 | +0.00 | 0 | 0 |") == 4
    assert report.count("median of +0.00 dB, 0/20 better") == 2
