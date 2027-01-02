"""Offline checks of low-frequency spectra from synthetic 85 ms responses."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

PULSE = np.r_[1.0, np.zeros(2039)]


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from archive import check_measured_peaks

    return check_measured_peaks


def test_power_normalizes_each_path_before_averaging(cli: ModuleType) -> None:
    paths = np.zeros((2, 2040))
    paths[0, [0, 120]] = [1, 0.5]  # A 5 ms echo.
    paths[1, 12] = 30
    batch = np.stack([paths, np.roll(-0.01 * paths, 113, axis=-1)])
    result = cli.powers(batch)
    assert result.shape == (2, 2, 361) and result.dtype.kind == "f" and np.all(result >= 0)
    expected = 1.25 + np.cos(2 * np.pi * 0.005 * np.arange(40, 401))
    expected /= expected.mean()
    np.testing.assert_allclose(result[0, 0], expected)
    np.testing.assert_allclose(result[1], result[0])
    np.testing.assert_allclose(result.mean(axis=(0, 1)), (expected + 1) / 2)


def test_crop_then_fade_without_mutating_input(cli: ModuleType) -> None:
    path = np.zeros(2040)
    end = 60 * 24
    path[[0, end - 1, end]] = [1, 0.5, 10]
    original = path.copy()
    faded = cli.powers(path, duration_ms=60, fade_ms=10)
    np.testing.assert_allclose(faded, 1, atol=1e-4)
    path_power = cli.powers(path, duration_ms=60)
    assert np.ptp(path_power) > 1
    np.testing.assert_array_equal(path, original)
    with pytest.raises(ValueError):
        cli.powers(np.roll(PULSE, end), duration_ms=60)


@pytest.mark.parametrize("tones, resolved", [((232, 240), {236}), ((160, 290), {160, 290})])
def test_two_tones_against_flat_reference(cli: ModuleType, tones: tuple, resolved: set) -> None:
    t = (np.arange(2040) - 1020) / 24000
    pair = np.exp(-0.5 * (t / 0.008) ** 2) * sum(np.cos(2 * np.pi * f * t) for f in tones)
    power = cli.powers(np.stack([pair, PULSE])).mean(axis=0)
    assert set(cli.peaks(power)) == resolved


def test_prominence_in_db_and_duration_dependent_spacing(cli: ModuleType) -> None:
    db = np.zeros(361)
    db[np.array([51, 100, 111, 135, 147, 180, 389]) - 40] = [8, 10, 4, 2, 6, 0.3, 8]
    power = 10 ** (db / 10)
    assert cli.peaks(power) == pytest.approx({100: 10, 135: 2, 147: 6})
    assert cli.peaks(power, duration_ms=60) == pytest.approx({100: 10, 147: 6})
    assert cli.peaks(power, prominence_db=7) == pytest.approx({100: 10})
    edge = np.ones(361)
    edge[[12, -13]] = 10
    assert cli.peaks(edge) == pytest.approx({52: 10, 388: 10})


def test_reject_invalid_or_silent_paths_and_windows(cli: ModuleType) -> None:
    path = np.ones(2040)
    for bad in (path[:-1], path.astype(bool), path + 0j, path * np.nan, np.stack([path, path * 0])):
        with pytest.raises(ValueError):
            cli.powers(bad)
    for duration, fade in ((0, 0), (86, 0), (True, 0), (85, -1), (60, 60), (60, True)):
        with pytest.raises(ValueError):
            cli.powers(path, duration_ms=duration, fade_ms=fade)


def test_reject_invalid_spectra(cli: ModuleType) -> None:
    power = np.ones(361)
    for bad in (power[:-1], power[None, :], -power, power * 0, power * np.nan):
        with pytest.raises(ValueError):
            cli.peaks(bad)


def test_match_maximizes_support_before_minimizing_distance(cli: ModuleType) -> None:
    assert cli.match([100, 112], [111, 124], 12) == {100: 111, 112: 124}
    assert cli.match([112, 100], [107], 12) == {112: 107}
    assert cli.match([112, 100], [107], 6) == {112: 107}
    assert not cli.match([112], [125], 12)
    assert not cli.match([], [125], 12)


def test_site_weights_and_records(cli: ModuleType) -> None:
    signals = np.broadcast_to(np.arange(1, 15)[:, None], (14, 361))
    pooled = cli.site_powers(signals)
    np.testing.assert_array_equal(pooled[:, 0], [1.5, 3.5, 5.5, 7.5, 9.5, 11.5, 13, 14])
    with pytest.raises(ValueError, match="14 microphone"):
        cli.site_powers(signals[:-1])
    with pytest.raises(ValueError, match="six built-in"):
        cli.groups([], 85, 0)


def test_single_echo_can_mimic_recurring_peaks(cli: ModuleType) -> None:
    # Only two pulses, with 160 samples of separation. There is no resonant tail.
    echo = PULSE + 0.5 * np.roll(PULSE, 160)
    for duration in (85, 60):
        for fade in (0, 10):
            spectrum = cli.powers(echo, duration, fade)
            assert set(cli.peaks(spectrum, duration, 1.0)) == {150, 300}


@pytest.mark.parametrize("options", [[], ["--patterns"]])
def test_wrong_archive_fails_before_analysis(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    bad = tmp_path / "archive.zip"
    bad.write_bytes(b"not a measurement")
    with pytest.raises(SystemExit) as exc:
        cli.main([*options, str(bad)])
    assert exc.value.code == 2
    assert "wrong size" in capsys.readouterr().err


def test_group_by_seat_and_signed_angle_before_pooling(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    # Pass through precomputed spectra so this checks grouping independently of the FFT.
    monkeypatch.setattr(cli, "powers", lambda x, duration_ms, fade_ms: x)
    speakers = [SimpleNamespace(mouth_angle_deg=None, rirs=np.full((14, 361), i)) for i in range(6)]
    mouths = [
        SimpleNamespace(
            center_m=(seat, 0, 0),
            mouth_angle_deg=yaw,
            rirs=np.full((14, 361), 100 * (seat + 1) + yaw),
        )
        for yaw in (0, 90, -15, 45, -30, 15, -45, 30, -60, -90, 60)
        for seat in range(8)
    ]
    built_in, mouth = cli.groups(mouths + speakers, 85, 0)
    assert built_in.shape == (6, 1, 8, 361)
    assert mouth.shape == (8, 11, 8, 361)
    np.testing.assert_array_equal(mouth[:, 5, 0, 0], 100 * np.arange(1, 9))
    assert mouth[3, 0, 5, 90] == 310
    with pytest.raises(ValueError, match="duplicate"):
        cli.groups(mouths + [mouths[0]], 85, 0)
    with pytest.raises(ValueError, match="eleven angles"):
        cli.groups(mouths[:-1] + speakers, 85, 0)


def test_support_is_counted_on_averages_by_axis(cli: ModuleType) -> None:
    # At 150 Hz, a feature confined to one position, two sites and three angles.
    data = np.ones((8, 11, 8, 361))
    data[0, :3, :2, 150 - 40] = 100
    rows = cli._support("Mouth", data)
    assert len(rows) == 1
    assert rows[0].startswith("| Mouth | 150 |")
    assert rows[0].endswith("| 1, 1 of 8 | 2, 2 of 8 | 3, 3 of 11 |")


def test_equal_power_peaks_can_have_orthogonal_patterns(cli: ModuleType) -> None:
    # The first pair and the first single have equal total weight. Reversing
    # just that single in one family changes no individual power spectrum.
    x = np.zeros((14, 14, 2), complex)
    x[:, :2] = 1
    x[:, 12] = 1j
    gains = np.geomspace(1e-175, 1e175, 14)[:, None, None] * np.array([1j, -0.01])
    x *= gains
    assert cli.pattern_scores(x) == pytest.approx((1, 1, 1))
    x[6:, 12] *= -1
    assert cli.pattern_scores(x) == pytest.approx((1, 1, 0))
    for site in ((12,), (0, 1)):
        assert cli.pattern_scores(x, site) == pytest.approx((1, 1, 1))
    # Both families now contain the same two equally frequent patterns.
    x[3:10, 12] *= -1
    assert cli.pattern_scores(x) == pytest.approx((0.5, 0.5, 0.5))
    x[:, 12] *= -1
    assert cli.pattern_scores(x) == pytest.approx((0.5, 0.5, 0.5))
    x[:, 12, 0] = 0
    assert cli.pattern_scores(x) == pytest.approx((0.75, 0.75, 0.75))


def test_patterns_require_every_source_and_frequency_after_omission(cli: ModuleType) -> None:
    x = np.ones((14, 14, 2))
    for bad in (x[:-1], x[:, :-1], x * np.nan, np.ma.asarray(x)):
        with pytest.raises(ValueError):
            cli.pattern_scores(bad)
    with pytest.raises(ValueError, match="whole site"):
        cli.pattern_scores(x, (0,))
    x[-1, 2:, 1] = 0
    with pytest.raises(ValueError, match="energy"):
        cli.pattern_scores(x, (0, 1))
    for hz in (np.array([0]), np.array([12000]), np.array([np.nan])):
        with pytest.raises(ValueError):
            cli.spectra(np.ones((1, 14, 2040)), 85, hz)
    with pytest.raises(ValueError, match="distance"):
        cli.spherical_field(np.ones((6, 3)), np.ones((14, 3)), np.array([150]))


def test_pattern_report_retains_timing_and_yaw(cli: ModuleType) -> None:
    from types import SimpleNamespace

    # Opposite sides give different phase slopes and exact delays in samples.
    # Only turned mouths have an additional arrival at the 60 ms stop tick.
    ticks = np.arange(14) * 20 + 320
    axis = np.array([343.2 / 24000, 0, 0])
    records = []
    for i in range(14):
        center = 800 - 10 * i if i < 6 else 10 * i
        for angle in [None] if i < 6 else cli.ANGLES:
            source = center + (1 if angle else 0)
            delay = abs(ticks - source)
            rirs = np.zeros((14, 2040))
            rirs[np.arange(14), delay] = 1 / delay
            if angle:
                rirs[0, 1440] = 1
            records.append(
                SimpleNamespace(
                    center_m=center * axis,
                    mouth_angle_deg=angle,
                    source_m=source * axis,
                    microphones_m=ticks[:, None] * axis,
                    rirs=rirs,
                )
            )
    report = cli.pattern_report(reversed(records))
    for band, expected in (("140–160", 0.02566), ("293–313", 0.00108)):
        for yaw in ("0°", "All"):
            direct, full, short = [
                line.split(" | ")
                for line in report.splitlines()
                if line.startswith(f"| {band} | {yaw} |")
            ]
            assert [row[2] for row in (direct, full, short)] == ["Direct", "85", "60"]
            if yaw == "0°":
                assert float(direct[5]) == expected
            assert short[3:6] == direct[3:6]
            assert (direct[5] == full[5]) == (yaw == "0°")
            assert all(float(x) == 0 for x in short[6].rstrip(" |").split(" to "))
