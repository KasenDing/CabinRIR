"""Synthetic checks for the KEMAR comparisons, without external data."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import pytest

pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np
from scipy.io import wavfile


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "archive"))
    import check_receiver_bearings

    return check_receiver_bearings


def test_verify_both_inputs_before_decoding(
    cli: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    archive, sofa = tmp_path / "full.zip", tmp_path / "normal.sofa"
    archive.write_bytes(b"unverified")
    sofa.write_bytes(b"unverified")
    for path in (archive, sofa):
        with pytest.raises(SystemExit):
            cli.main([str(archive), str(sofa)])
        assert f"SHA-256 for {path}" in capsys.readouterr().err
        monkeypatch.setattr(cli, "MIT_SHA256", sha256(archive.read_bytes()).hexdigest())


def test_native_clock_and_rounded_mit_filename(cli: ModuleType) -> None:
    pcm = np.zeros(512, dtype=np.int16)
    pcm[-1] = -16384
    with ZipFile(BytesIO(), "w") as data:
        for ear, rate in (("L", 44100), ("R", 48000)):
            stream = BytesIO()
            wavfile.write(stream, rate, pcm)
            data.writestr(f"elev-40/{ear}-40e013a.wav", stream.getvalue())
        result = cli._impulse(data, -40, 2 * 360 / 56, "L")
        np.testing.assert_array_equal(result, pcm / 32768)
        with pytest.raises(ValueError, match="44100"):
            cli._impulse(data, -40, 2 * 360 / 56, "R")


def test_sofa_left_and_mirror_are_not_two_measurements(cli: ModuleType) -> None:
    # Four source bearings, beginning in front. MIT +90° is the listener's right.
    measured = np.arange(8).reshape(2, 4, 1)
    sofa = np.array([[0, 0], [3, 1], [2, 2], [1, 3]])[..., None]
    cli.check_mirror(measured, sofa)
    for bad in (sofa[:, ::-1], np.roll(sofa, 1, axis=0), measured.transpose(1, 0, 2)):
        with pytest.raises(ValueError):
            cli.check_mirror(measured, bad)


def test_on_axis_phase_scale_and_holdout_isolation(cli: ModuleType) -> None:
    taps = np.zeros((2, 72, 512))
    taps[0, :, 21] = 1
    taps[1, :, 40] = -2
    taps[:, 2] = np.roll(taps[:, 2], 3, axis=-1)
    gains = cli.gains(taps)
    phase = np.exp(-2j * np.pi * np.arange(400, 6001) * 3 / 44100)
    for ear in gains:
        np.testing.assert_allclose(ear[0], 1, atol=1e-12)
        np.testing.assert_allclose(ear[2], phase, atol=1e-12)
    # Put a null in every test direction. Neither the reference nor prediction uses them.
    taps[:, 1::2] = 0
    changed = cli.gains(taps * 1e-9)
    for before, after in zip(gains, changed, strict=True):
        means = cli.predictions(after[::2])["Mean"]
        expected = (before[::2] + np.roll(before[::2], -1, axis=0)) / 2
        np.testing.assert_allclose(means, expected, atol=1e-12)
    taps[0, 0] = 0
    with pytest.raises(ValueError, match="on-axis"):
        cli.gains(taps)


def test_midpoints_wrap_and_preserve_both_tie_choices(cli: ModuleType) -> None:
    train = np.arange(36)[:, None] + 1j
    result = cli.predictions(train)
    assert result["−5°"][-1, 0] == 35 + 1j
    assert result["+5°"][-1, 0] == 1j
    assert result["Mean"][-1, 0] == 17.5 + 1j
    with pytest.raises(ValueError, match="36"):
        cli.predictions(train[:-1])


def test_report_scores_only_odd_bearings_against_even_neighbors(cli: ModuleType) -> None:
    taps = np.zeros((2, 72, 512))
    taps[:, ::2, 10] = 1
    taps[0, 1::2, 10] = 2
    taps[1, 1::2, 10] = -1
    taps[0, -1, 10] = 4
    result = cli.report(taps)
    assert result.count("| 0.500000 | 0.750000 | 355° |") == 3
    assert result.count("| 2.000000 | 2.000000 |") == 3
    assert result.count("| 180.0000/180.0000 | 0/201636 |") == 3


def test_elevation_grid_and_nearest_ties(cli: ModuleType) -> None:
    positions = list(zip(cli.ELEVATION, cli.AZIMUTH, strict=True))
    np.testing.assert_allclose(cli._directions()[positions.index((0, 90))], [0, -1, 0], atol=1e-15)
    values = 1 + (cli.ELEVATION + 1j * cli.AZIMUTH) / 100
    predictions = cli.elevation_predictions(np.broadcast_to(values[~cli.HELD, None], (377, 561)))
    queries = [p for p, held in zip(positions, cli.HELD, strict=True) if held]
    # At −30° the nearest elevation is tied. At +70° the +60° ring's 10° and 20° tie.
    for point, expected in [((-30, 0), 0.6), ((70, 15), 1.6 + 0.1j)]:
        i = queries.index(point)
        np.testing.assert_allclose(predictions["Nearest"][i], expected)
        np.testing.assert_allclose(predictions["Linear"][i], values[positions.index(point)])


def test_elevation_reference_is_horizontal_front_at_the_original_clock(cli: ModuleType) -> None:
    taps = np.zeros((2, 710, 512))
    taps[0, :, 11], taps[1, :, 28] = 1, -2
    front = (cli.ELEVATION == 0) & (cli.AZIMUTH == 0)
    taps[:, front] = np.roll(taps[:, front], -3, axis=-1)
    ratios = cli.gains(taps, elevations=True)
    phase = np.exp(-2j * np.pi * np.arange(400, 6001, 10) * 3 / 44100)
    for ear in ratios:
        np.testing.assert_allclose(ear[0], phase, atol=1e-12)
        np.testing.assert_allclose(ear[front], 1, atol=1e-12)


def test_whole_rings_are_held_out_of_both_estimates(cli: ModuleType) -> None:
    taps = np.zeros((2, 710, 512))
    taps[:, :, 10] = 1
    withheld = np.isin(cli.ELEVATION, [-30, -10, 10, 30, 50, 70])
    taps[0, withheld] *= 2
    taps[1, withheld] *= -1
    taps[0, (cli.ELEVATION == 70) & (cli.AZIMUTH == 270)] *= 2
    result = cli.report(taps, elevations=True)
    assert result.count("| 0.500000 | 0.750000 | 70°, 270° |") == 2
    assert result.count("| 2.000000 | 2.000000 |") == 2
    assert result.count("| 180.0000/180.0000 | 0/186813 |") == 2


@pytest.mark.parametrize("elevations", [False, True])
def test_ear_alignment_uses_only_training_directions(cli: ModuleType, elevations: bool) -> None:
    directions = cli._directions()
    if elevations:
        held = cli.HELD
    else:
        directions = directions[cli.ELEVATION == 0]
        held = np.arange(72) % 2 == 1
    f = np.arange(400, 6001, 10 if elevations else 1)
    for ear, side in (("L", 1), ("R", -1)):
        advance = side * 0.09 * directions[:, 1] / 343
        measured = np.exp(2j * np.pi * f * advance[:, None])
        result = cli.phase_center_predictions(measured[~held], ear, elevations=elevations)
        np.testing.assert_allclose(result["Aligned"], measured[held], atol=1e-13)
        assert abs(result["Reversed"] - measured[held]).max() > 1


def test_wrapped_phase_and_floor_keep_all_bins_in_complex_error(cli: ModuleType) -> None:
    truth = np.array([[np.exp(1j * np.deg2rad(179)), 1, 0.001]])
    estimate = np.array([[2 * truth[0, 0] * np.exp(1j * np.deg2rad(2)), 0, 1]])
    result = cli.errors(estimate, truth)
    np.testing.assert_allclose(result.phase_deg, [2])
    np.testing.assert_allclose(result.level_db, [[20 * np.log10(2), 60, 60]])
    np.testing.assert_allclose(
        result.relative, [np.linalg.norm(estimate - truth) / np.linalg.norm(truth)]
    )
    for bad in (truth[:, :2], truth * np.nan, truth * 0):
        with pytest.raises(ValueError):
            cli.errors(estimate, bad)
