"""Offline checks with invented responses and geometry only."""

from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from zipfile import ZipFile

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np
import trimesh

from cabinrir.calibration.mcvampire import MeasuredResponse
from cabinrir.geometry.clearance import PointGap
from cabinrir.rendering import EarlyBandResponse
from cabinrir.solvers.pffdtd_adapter import PointClearance, required_clearance_m


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_measured_early

    return compare_measured_early


def test_common_offset_per_sweep_retains_microphone_delays(cli: ModuleType) -> None:
    flight = np.array([[12, 30, 48], [15, 42, 63]])
    expected = flight + np.array([[4], [8]])
    samples = np.zeros((2, 3, 120))
    # A late outlier at one microphone should leave the sweep offset unchanged.
    onset = (expected + [0, 0, 10])[..., None]
    np.put_along_axis(samples, onset, -0.1, axis=-1)
    np.put_along_axis(samples, onset + 5, 1.0, axis=-1)
    actual = cli.measured_arrivals(samples, flight / 24000)
    np.testing.assert_allclose(actual * 24000, expected)
    samples[1, 0] = 0
    with pytest.raises(ValueError, match="non-silent"):
        cli.measured_arrivals(samples, flight / 24000)


def test_half_open_windows_and_latency(cli: ModuleType) -> None:
    samples = np.zeros((1, 480))
    # The 15 ms latency puts the windows at [232, 280) and [280, 400).
    samples[0, [231, 232, 279, 280, 399, 400]] = [100, 3, -4, 6, -8, 100]
    arrival = np.zeros(1)
    assert cli.window_db(samples, arrival, 2.5)[0] == pytest.approx(10 * np.log10(4))
    with pytest.raises(ValueError, match="cover"):
        cli.window_db(samples[:, :399], arrival, 2.5)
    with pytest.raises(ValueError, match="positive"):
        cli.window_db(samples * 0, arrival, 2.5)


def test_common_visibility_coherent_sum_and_paired_medians(cli: ModuleType) -> None:
    measured = np.zeros((1, 5, 480))
    by_order = np.zeros((1, 5, 3, 480))
    measured[0, :3, 240] = by_order[0, :3, 0, 240] = 1
    measured[0, :3, 336] = [1, 2, 100]
    by_order[0, :3, 1, 336] = [2, 100, 2]
    by_order[0, :3, 2, 336] = [-1, -50, -1]
    times = np.zeros((1, 5))
    runs = []
    for z, blocked in [(1.3, 3), (1.2, 4)]:
        counts = np.ones((1, 5, 3), dtype=np.int64)
        counts[0, blocked, 0] = 0
        runs.append((z, 0.03, EarlyBandResponse(by_order, counts, 16000)))
    report = cli.summarize(measured, times, times, runs)
    assert "3 of 5 pairs" in report
    # The one-bounce paired median is +6.02 even though the group medians match.
    assert report.count("| +6.02 | +6.02 | +6.02 | +0.00 | +0.00 |") == 6
    # The third pair moves farther from the measurement despite the smaller median.
    assert report.count("| +0.00 | +0.00 | 2 |") == 6
    counts[..., 0] = 0
    with pytest.raises(ValueError, match="no common"):
        cli.summarize(measured, times, times, runs)


def test_third_order_uses_signed_pressure_and_common_pairs(cli: ModuleType) -> None:
    # Two equal visible channels per seat. Only the actual sign matches the reference.
    weights = np.zeros((2, 3, 4, 1280))
    weights[:, :2, 0, 240] = 1
    weights[:, :2, 1:3, 336] = 0.25
    weights[:, :2, 3, 336] = 0.25
    measured = weights.sum(axis=2)
    # Include this blocked microphone only in the full-array spatial score.
    measured[:, 2] = measured[:, 0]
    weights[:, 2, 3] = -measured[:, 0]
    counts = np.any(weights, axis=-1).astype(np.int64)
    runs = [(1.27, 0.03, EarlyBandResponse(weights, counts, 16000))]
    times = np.zeros((2, 3))
    report = cli.summarize(measured, times, times, runs)
    assert "4 of 6 pairs" in report
    assert "| 1.27 | 2.5 | -3.522 | +0.000 | +3.522 | 4 | -6.021 |" in report
    assert "1.27 m, +3.522, +3.522" in report
    # For all three microphones the steering vectors are proportional to
    # [1,1,0] and [1,1,-1]. Against [1,1,1] the losses are 1/3 and 8/9.
    assert "| 1.27 | 6 | Common | 0.000000 | 0.000000 |" in report
    assert "| 1.27 | 6 | All | 0.333333 | 0.888889 | 0 |" in report
    counts[0, 1, 0] = 0
    with pytest.raises(ValueError, match="two common"):
        cli.summarize(measured, times, times, runs)


def test_spatial_bins_keep_the_filtered_tail(cli: ModuleType) -> None:
    taps = np.zeros(1840)
    taps[-1] = 0.5
    target = 0.5 * np.exp(-2j * np.pi * np.arange(500, 4001, 10) * 1839 / 16000)
    np.testing.assert_allclose(cli._spectra(taps), target, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="200 ms"):
        cli._spectra(np.zeros(3201))


def test_rigid_placement_and_filtering(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = np.repeat([0.91, 1.81, 2.66], [2, 3, 3])
    mics = np.zeros((14, 3))
    mics[:, 0] = np.arange(14) * 0.1
    mics[1:, 1] = 0.2
    mouths = []
    for i, x in enumerate(rows):
        center = np.array([x - 0.75, 0.2, -0.25])
        source = center - [0.07, 0, 0]
        flight = np.linalg.norm(mics - source, axis=1) / 343
        samples = np.zeros((14, 2040))
        onset = np.round(flight * 24000).astype(int) + 24
        samples[np.arange(14), onset] = 1
        samples[np.arange(14), onset + 144] = 0.5
        mouths.append(
            MeasuredResponse(str(i), center, np.array([-1.0, 0.0, 0.0]), mics, 0, samples)
        )

    heights = []

    def render(shell, *, source_positions, receiver_positions, **kwargs):
        z = receiver_positions[0, 2]
        heights.append(z)
        np.testing.assert_allclose(receiver_positions, mics + [0.75, -0.2, z])
        np.testing.assert_allclose(
            source_positions, np.stack([m.source_m for m in mouths]) + [0.75, -0.2, z]
        )
        weights = np.zeros((8, 14, 3, 1280))
        flight = np.linalg.norm(source_positions[:, None] - receiver_positions, axis=-1) / 343
        direct = np.round(flight * 16000).astype(int)[..., None] + 240
        np.put_along_axis(weights[:, :, 0], direct, 1, axis=-1)
        np.put_along_axis(weights[:, :, 1], direct + 96, 0.5, axis=-1)
        return EarlyBandResponse(weights, np.ones((8, 14, 3), dtype=np.int64), 16000)

    box = trimesh.creation.box(extents=(3.4, 1.6, 1.6)).apply_translation([1.7, 0, 0.8])
    monkeypatch.setattr(cli, "build_cabin", lambda spec, **kwargs: SimpleNamespace(mesh=box))
    monkeypatch.setattr(cli, "early_impulses", render)
    summarize = cli.summarize

    def check_taps(measured: np.ndarray, *args: Any) -> str:
        # At 1 kHz the echo 6 ms later adds in phase, as does the 15 ms filter delay.
        delay = np.stack([m.rirs.argmax(axis=-1) for m in mouths])
        expected = 1.5 * np.exp(-2j * np.pi * delay / 24)
        np.testing.assert_allclose(np.fft.rfft(measured, n=3200)[..., 200], expected, rtol=0.0025)
        return summarize(measured, *args)

    monkeypatch.setattr(cli, "summarize", check_taps)
    report = cli.compare(mouths)
    np.testing.assert_allclose(heights, [1.27, 1.24, 1.21])
    assert "112 of 112 pairs" in report
    row = next(line for line in report.splitlines() if line.startswith("| 2.5 | 1.27 |"))
    # Filtering spreads some energy outside the first window. The mock has ideal impulses.
    measured, model = map(float, row.split("|")[3:5])
    assert model == -6.02
    assert 0 < measured - model < 0.15


def test_reject_unverified_file(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "fake.zip"
    archive.write_bytes(b"invalid")
    with pytest.raises(SystemExit):
        cli.main([str(archive)])
    assert "wrong size" in capsys.readouterr().err


def _mouth_sweeps() -> list[MeasuredResponse]:
    mics = np.arange(14)[:, None] * [0.10, 0.035, -0.003]
    mouths = []
    for seat, x in enumerate(np.repeat([0.91, 1.81, 2.66], [2, 3, 3])):
        center = np.array([x - 0.635, 0.13 * seat, -0.25])
        for angle in np.roll([0, 90, -90, 15, -15, 30, -30, 45, -45, 60, -60], seat):
            radians = np.deg2rad(angle)
            direction = np.array([-np.cos(radians), -np.sin(radians), 0])
            name = f"ir/ir_mouth_pos{seat + 1}_{angle}.wav"
            mouths.append(
                MeasuredResponse(name, center, direction, mics, int(angle), np.empty((14, 0)))
            )
    return mouths


def test_clearance_keeps_signed_mouth_motion(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    mouths = _mouth_sweeps()
    speaker = replace(mouths[0], member="ir/ir_ls1.wav", mouth_angle_deg=None)
    expected = np.stack([m.center_m + 0.07 * m.direction for m in mouths])
    heights = []

    def build(spec, *, seats, occupants, c0):
        assert seats and not occupants and c0 == 343.2
        return spec

    def check(shell, *, spec, source_positions, receiver_positions):
        assert shell is spec
        z = receiver_positions[0, 2]
        heights.append(z)
        shift = np.array([0.635, -0.420, z])
        np.testing.assert_allclose(source_positions, expected + shift, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            receiver_positions, mouths[0].microphones_m + shift, atol=1e-12, rtol=0
        )
        gaps = [PointClearance("source", i, 0.2) for i in range(88)]
        gaps += [PointClearance("receiver", i, 0.2) for i in range(14)]
        # Equality fails. S1 at −90° fails FCC 8 only, M1 fails FCC 8 and 10.
        gaps[2] = PointClearance("source", 2, required_clearance_m(8, fcc=True))
        gaps[88] = PointClearance("receiver", 0, required_clearance_m(10, fcc=True))
        return tuple(gaps)

    monkeypatch.setattr(cli, "build_cabin", build)
    monkeypatch.setattr(cli, "wave_clearance", check)
    monkeypatch.setattr(cli, "early_impulses", lambda *a, **kw: pytest.fail("unexpected rendering"))
    report = cli.clearance(iter([speaker, *mouths]))
    np.testing.assert_allclose(heights, [1.27, 1.24, 1.21])
    assert "| 8 PPW | 10 PPW | 12 PPW |" in report
    rows = report.splitlines()
    assert sum("| FCC |" in r and r.endswith("| S1@-90°, M1 | M1 | — |") for r in rows) == 3
    assert sum("| Cartesian |" in r and r.endswith("| — | — | — |") for r in rows) == 3


def test_clearance_checks_every_sweep(cli: ModuleType) -> None:
    mouths = _mouth_sweeps()
    last = mouths[-1]
    with pytest.raises(ValueError, match="angles"):
        cli.clearance(mouths[:-1])
    for bad, error in [
        (replace(last, mouth_angle_deg=mouths[-2].mouth_angle_deg), "angles"),
        (replace(last, center_m=last.center_m + [0.01, 0, 0]), "center"),
        (replace(last, microphones_m=last.microphones_m + [0, 0, 0.01]), "microphones"),
    ]:
        with pytest.raises(ValueError, match=error):
            cli.clearance([*mouths[:-1], bad])


def _speaker_sweeps() -> list[MeasuredResponse]:
    mouths = _mouth_sweeps()
    speakers = [
        replace(
            mouths[0],
            member=f"ir/ir_ls{i}.wav",
            center_m=np.array([0.1 * i, -0.3, -0.6]),
            mouth_angle_deg=None,
        )
        for i in range(1, 7)
    ]
    return speakers + mouths


def test_speaker_gaps_in_archive_order(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    responses = _speaker_sweeps()
    positions = np.vstack([[r.center_m for r in responses[:6]], responses[0].microphones_m])
    calls = []

    def build(spec, *, seats, occupants, c0):
        assert seats and not occupants and c0 == 343.2
        return spec

    def inspect(shell, *, spec, positions, c0):
        assert shell is spec and c0 == 343.2
        calls.append(positions)
        sign, tag = (-1, "door_panel") if len(calls) == 1 else (1, "headliner")
        return tuple(PointGap(sign * i / 1000, (0, 0, 0), tag) for i in range(1, 21))

    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w"):
        pass
    monkeypatch.setattr(cli, "verify_archive", lambda path: None)
    monkeypatch.setattr(cli, "iter_responses", lambda archive: iter(responses))
    monkeypatch.setattr(cli, "build_cabin", build)
    monkeypatch.setattr(cli, "inspect_points", inspect)
    cli.main([str(archive), "--speaker-gaps"])
    report = capsys.readouterr().out
    assert cli.CREDIT in report and "resampled" not in report
    first, second = calls
    np.testing.assert_allclose(first, positions + [0.635, -0.420, 1.27], atol=1e-12)
    np.testing.assert_allclose(second, first - [0, 0, 0.06], atol=1e-12)
    labels = [f"LS{i}" for i in range(1, 7)] + [f"M{i}" for i in range(1, 15)]
    assert report.splitlines()[-20:] == [
        f"| {label} | -{i}.00 | door_panel | +{i}.00 | headliner |"
        for i, label in enumerate(labels, 1)
    ]
    with pytest.raises(SystemExit):
        cli.main(["--clearance", "--speaker-gaps"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_speaker_gaps_requires_complete_ordered_geometry(cli: ModuleType) -> None:
    records = [r for r in _speaker_sweeps() if r.mouth_angle_deg in (None, 0)]
    for bad, error in [
        (records[1:], "LS1"),
        ([records[1], records[0], *records[2:]], "LS1"),
        (records[:-1], "mouths"),
        ([*records[:6], *reversed(records[6:])], "mouths"),
    ]:
        with pytest.raises(ValueError, match=error):
            cli.speaker_gaps(bad)
    for i in (5, 13):
        bad = records.copy()
        bad[i] = replace(records[i], microphones_m=records[i].microphones_m + [0, 0, 0.01])
        with pytest.raises(ValueError, match="microphones"):
            cli.speaker_gaps(bad)
