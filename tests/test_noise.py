"""Array-wide noise calibration on synthetic synchronized microphone tracks."""

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.augmentation import NoiseMix, mix_noise

RATES = {"sample_rate_hz": 16000, "noise_sample_rate_hz": 16000}


@pytest.mark.parametrize("snr_db", [-6.0, 0.0, np.float32(17.5)])
def test_global_snr_and_shared_segment(snr_db: float) -> None:
    clean = np.array([[0, 1, 2, 0, 0], [-4, 0, 0, 1, -2]], dtype=np.float32)
    noise = np.array([[2, 0, -1, 4, 3, 0], [0, -6, 0, 3, -12, -9]], dtype=np.int16)
    clean.setflags(write=False)
    noise.setflags(write=False)
    offsets = set()
    for seed in range(8):
        result = mix_noise(clean, noise, snr_db=snr_db, seed=seed, **RATES)
        assert isinstance(result, NoiseMix)
        assert result.samples.dtype == np.float64 and result.samples.shape == clean.shape
        start = result.offset_samples
        offsets.add(start)
        added = result.samples - clean
        np.testing.assert_allclose(added, result.gain * noise[:, start : start + 5], atol=1e-14)
        ratio = np.sum(clean**2) / np.sum(added**2)
        assert 10 * np.log10(ratio) == pytest.approx(snr_db, abs=1e-12)
        repeat = mix_noise(clean, noise, snr_db=snr_db, seed=seed, **RATES)
        assert (repeat.gain, repeat.offset_samples) == (result.gain, start)
        np.testing.assert_array_equal(repeat.samples, result.samples)
    assert offsets == {0, 1}


def test_single_sample_and_individually_silent_channels() -> None:
    result = mix_noise(
        [[3], [0]], [[0], [-2]], sample_rate_hz=48000, noise_sample_rate_hz=48000, snr_db=0, seed=0
    )
    assert result.offset_samples == 0
    assert result.gain == pytest.approx(1.5)
    np.testing.assert_allclose(result.samples, [[3], [-3]])


def test_silent_selection_does_not_trigger_a_redraw() -> None:
    first = mix_noise([[1]], [[1, 1]], snr_db=0, seed=13, **RATES)
    noise = np.ones((1, 2))
    noise[0, first.offset_samples] = 0
    with pytest.raises(ValueError, match="noise segment"):
        mix_noise([[1]], noise, snr_db=0, seed=13, **RATES)


@pytest.mark.parametrize("scale", [1e-250, 1e250])
def test_rms_avoids_underflow_and_overflow(scale: float) -> None:
    result = mix_noise([[scale]], [[-scale]], snr_db=20, seed=0, **RATES)
    assert result.gain == pytest.approx(0.1)
    np.testing.assert_allclose(result.samples / scale, [[0.9]])


@pytest.mark.parametrize(
    ("clean", "noise"),
    [
        ([[0]], [[1]]),
        ([[1]], [[0]]),
        ([1], [[1]]),
        ([[1]], [1]),
        ([[1]], [[[1]]]),
        ([[]], [[1]]),
        (np.empty((0, 1)), np.empty((0, 1))),
        ([[1, 2]], [[1]]),
        ([[1], [2]], [[1]]),
        ([[1]], [[1], [2]]),
        ([[True, 1]], [[2, 3]]),
        ([[1]], [[False]]),
        ([[1j]], [[1]]),
        ([[1]], [[np.nan]]),
        ([[np.inf]], [[1]]),
        ([[1]], np.ma.masked_all((1, 1))),
        ([[1e308]], [[1e308]]),
    ],
)
def test_invalid_tracks_or_mix(clean: object, noise: object) -> None:
    with pytest.raises(ValueError):
        mix_noise(clean, noise, snr_db=0, seed=0, **RATES)


@pytest.mark.parametrize(
    "change",
    [
        {"sample_rate_hz": 48000},
        {"sample_rate_hz": 0, "noise_sample_rate_hz": 0},
        {"sample_rate_hz": 16000.0},
        {"noise_sample_rate_hz": 16000.0},
        {"seed": True},
        {"seed": -1},
        {"seed": 1.5},
        {"snr_db": False},
        {"snr_db": [5]},
        {"snr_db": np.nan},
        {"snr_db": np.inf},
        {"snr_db": -10000},
        {"snr_db": 1000},
    ],
)
def test_invalid_settings(change: dict[str, object]) -> None:
    settings = {**RATES, "seed": 0, "snr_db": 5, **change}
    with pytest.raises(ValueError):
        mix_noise([[1]], [[1]], **settings)
