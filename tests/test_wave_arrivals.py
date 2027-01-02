"""Offline checks of the shared analysis clock and within-seat arrival differences."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
import numpy as np

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import compare_wave_arrivals

    return compare_wave_arrivals


@pytest.mark.parametrize("rate", [16000, 24000])
def test_band_retains_impulse_gain_and_delay(cli: ModuleType, rate: int) -> None:
    samples = np.zeros((2, rate // 50 + 1))
    indices = np.array([80, 133])  # The second 16 kHz impulse falls between output ticks.
    gains = np.array([1.0, -2.0])
    samples[np.arange(2), indices] = gains
    filtered = cli.analysis_band(samples, rate)
    assert filtered.shape == (2, int(np.ceil(samples.shape[1] * 24000 / rate)) + 720)
    hz = np.array([300, 600, 750, 1100, 1450, 1600, 1900])
    expected = gains[:, None] * np.exp(-2j * np.pi * hz * (indices[:, None] / rate + 0.015))
    ratio = np.fft.rfft(filtered, n=24000)[:, hz] / expected
    assert np.max(abs(ratio[:, [0, -1]])) < 1e-4
    # Unit passband and half-amplitude cutoffs, allowing for polyphase ripple.
    np.testing.assert_allclose(ratio[:, 1:-1], np.tile([0.5, 1, 1, 1, 0.5], (2, 1)), atol=0.002)


def test_reject_unsupported_rate(cli: ModuleType) -> None:
    with pytest.raises(ValueError):
        cli.analysis_band(np.ones((2, 100)), 48000)


def test_lags_keep_pair_order_and_cancel_sweep_offsets(cli: ModuleType) -> None:
    seat = np.array([4, 2, 4, 2, 4])
    for offset in (0, np.where(seat == 4, 7, 13)):
        samples = np.zeros((5, 32))
        gains = np.array([1, -5, 0.04, -0.25, 4])
        samples[np.arange(5), np.array([4, 1, 7, 6, 4]) + offset] = -0.25 * gains
        samples[np.arange(5), np.array([8, 10, 9, 11, 12]) + offset] = gains
        # Pairs (0,2), (0,4), (1,3), (2,4) include coincident first arrivals.
        np.testing.assert_array_equal(cli.lags(samples, seat, 0.25), [-3, 0, -5, 3])
        np.testing.assert_array_equal(cli.lags(samples, seat, 0.5), [-1, -4, -1, -3])


def test_reject_undefined_lags(cli: ModuleType) -> None:
    samples = np.eye(2)
    with pytest.raises(ValueError):
        cli.lags(samples, np.array([0, 1]), 0.1)
    for value in (0, np.nan, np.inf):
        samples[0, 0] = value
        with pytest.raises(ValueError):
            cli.lags(samples, np.array([0, 0]), 0.1)


def test_half_open_windows_at_fractional_arrival(cli: ModuleType) -> None:
    from _arrivals.early import window_db

    samples = np.zeros((2, 620))
    # At 15 ms latency the edges are 348, 420 and 600. A quarter tick moves all three.
    samples[:, [348, 419, 420, 599, 600]] = [3, -4, 6, -8, 10]
    actual = window_db(samples, np.array([0, 0.25]) / 24000, 2.5, rate=24000)
    np.testing.assert_allclose(actual, 10 * np.log10([100 / 25, 164 / 52]))


def test_compare_only_runs_wave_at_lowest_common_layout(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from cabinrir.rendering import EarlyBandResponse

    raw = np.zeros((1, 3, 2040))
    raw[0, :, [240, 336]] = 1
    orders = np.zeros((1, 3, 3, 1280))
    orders[0, :, 0, [400, 464]] = 1  # 10 and 14 ms plus 15 ms latency
    counts = np.zeros((1, 3, 3), dtype=int)
    counts[..., 0] = 1
    runs = []
    for z in (1.21, 1.27, 1.24):
        response = EarlyBandResponse(orders.copy(), counts.copy(), 16000)
        if z == 1.24:
            response.path_counts[0, 2, 0] = 0
            response.by_order[0, 2] = 0
        runs.append((np.array([0, 0, z]), 0.06, response))
    data = cli.Experiment(np.array([[3.432, 0, 0]]), np.zeros((3, 3)), raw, np.ones(3), runs, 343.2)
    monkeypatch.setattr(cli, "iter_responses", lambda z: [])
    monkeypatch.setattr(cli, "seated_mpv", lambda air: None)
    monkeypatch.setattr(cli, "experiment", lambda *a, **kw: data)

    def grid(mpv, layout, trial, ppw):
        assert len(layout.runs) == 1 and layout.runs[0][0][2] == 1.21
        assert ppw == 10 and trial == tmp_path

        def wave(x):
            return SimpleNamespace(
                latency_s=0.015, passband_hz=(400, 1800), native_samples=x, at_rate=lambda rate: x
            )

        x = layout.runs[0][2].samples
        return wave(x), wave(x[:, :1])

    monkeypatch.setattr(cli, "run_grid", grid)
    report = cli.compare(None, tmp_path, [10])
    assert "2 visible paths" in report and "Wave and MPV 1.21 m share" in report
    assert "| 0.1 | Wave 10 | 1 | 0.0 | 0.0 | 0.00 |" in report
    for split in (2.5, 2.0, 3.0):
        assert f"| {split} | Wave 10 |" in report
    runs[0][2].by_order[:, 0] = 0
    with pytest.raises(ValueError, match="M1 waveform"):
        cli.compare(None, tmp_path, [10])


def test_blocked_timing_uses_separate_visible_clocks_and_strict_wins(cli: ModuleType) -> None:
    visible = np.array([[True, False, False, False], [False, True, False, False]])
    blocked = np.array([[False, True, False, True], [True, False, False, False]])
    flight = np.array([[1, 4, 10, 8], [2, 1, 3, 4]], dtype=float)
    late = np.array([[0, 3, 7, -2], [0, 0, 3, 8]])

    def record(offsets: list[int], delay: np.ndarray) -> np.ndarray:
        ticks = flight.astype(int) + np.array(offsets)[:, None] + delay
        return np.eye(64)[ticks]

    measured = record([7, 17], late)
    recovered = record([23, 11], late)
    same_as_flight = record([9, 8], np.zeros_like(late))
    models = {"Early": same_as_flight, "Wave": recovered}
    report = cli.blocked_timing(measured, models, flight, visible, blocked)
    assert "| 0.10 | Straight | 2.00 | 2.80 | — |" in report
    assert "| 0.10 | Early | 2.00 | 2.80 | 0 |" in report
    assert "| 0.10 | Wave | 0.00 | 0.00 | 2 |" in report  # One tie at zero.
    with pytest.raises(ValueError, match="disjoint"):
        cli.blocked_timing(measured, models, flight, visible, visible)
