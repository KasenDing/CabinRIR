"""Relative signs from invented snapshots. No archive or cabin model required."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def check(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from archive import check_microphone_polarity

    return check_microphone_polarity


@pytest.mark.parametrize("length", [6, 12, 24])
def test_signed_arrivals_keep_only_relative_polarity(check: ModuleType, length: int) -> None:
    x = np.zeros((2, 14, 48))
    for mic in range(14):
        x[:, mic, mic : mic + 4] = (mic + 1) * np.array([0.15, -1, 0.6, 0.1])
    x[0, 12] *= -1
    x[1] *= -1
    x[1, 3] *= -1
    expected = np.ones((2, 14))
    expected[0, 12] = expected[1, 3] = -1
    x.setflags(write=False)
    for threshold in (0.1, 0.2):
        np.testing.assert_allclose(check.onset_cosines(x, threshold, length), expected)


def test_onset_reference_excludes_the_channel_it_scores(check: ModuleType) -> None:
    x = np.zeros((1, 14, 12))
    x[..., :2] = [1, -1]
    x[0, 4, :2] = [1, 1]
    scores = check.onset_cosines(x, 0.2, 12)
    assert scores[0, 4] == pytest.approx(0)
    assert scores[0, 5] == pytest.approx(12 / np.sqrt(145))
    x[0, 0] = 0
    with pytest.raises(ValueError, match="energy"):
        check.onset_cosines(x, 0.1, 12)
    x[0, 0, -1] = 1
    with pytest.raises(ValueError, match="incomplete"):
        check.onset_cosines(x, 0.1, 6)


def test_noise_preserves_phase_and_ignores_out_of_band_tone(check: ModuleType) -> None:
    t = np.arange(2 * 24000) / 24000
    tone = 2 * np.pi * 30 * t
    noise = np.arange(1, 15)[:, None] * np.sin(tone)
    noise[2] = np.cos(tone)
    noise[9] *= -1
    noise += 20 * np.sin(2 * np.pi * 100 * t)
    expected = np.ones(14)
    expected[2], expected[9] = 0, -1
    np.testing.assert_allclose(check.noise_cosines(noise), expected, atol=1e-6)
    with pytest.raises(ValueError, match="complete seconds"):
        check.noise_cosines(noise[:, :-1])
    with pytest.raises(ValueError, match="energy"):
        check.noise_cosines(0 * noise)


def test_companion_must_match_the_release(check: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "unverified.zip"
    with path.open("wb") as stream:
        stream.truncate(13_141_201)
    with pytest.raises(ValueError, match="checksum"):
        check.anechoic(path)
