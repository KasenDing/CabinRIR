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


@pytest.fixture
def yaw(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _steering_yaw

    return _steering_yaw


def test_angles_are_independent_and_forward_slice_is_unchanged(yaw: ModuleType) -> None:
    from compare_beamforming import evaluate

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
            "synthetic", np.full(3, i), np.zeros(3), mics, angle, np.full((14, 1), i * 1000 + angle)
        )
        for i in range(8)
        for angle in (ANGLES if i % 2 else reversed(ANGLES))
    ]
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
    import compare_wave_steering as cli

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
