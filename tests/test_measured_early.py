"""Offline checks with invented responses and geometry only."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np
import trimesh

from cabinrir.calibration.mcvampire import MeasuredResponse
from cabinrir.rendering import EarlyBandResponse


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
