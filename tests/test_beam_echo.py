"""Offline checks of coherent echo reduction after fixed steering."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import compare_beam_echo

    return compare_beam_echo


@pytest.mark.parametrize("length", [1, 800, 801, 1907])
def test_last_sample_has_two_frames_and_unit_energy(cli: ModuleType, length: int) -> None:
    samples = np.zeros((1, 1, length))
    samples[0, 0, -1] = 1
    frames = cli._frames(samples)
    hop, offset = divmod(length - 1, 800)
    assert frames.shape == (1, 1, hop + 2, 351)
    positions = np.array([800 + offset, offset])[:, None]
    window = np.sin(np.pi * (positions + 0.5) / 1600)
    expected = window * np.exp(-2j * np.pi * positions * np.arange(50, 401) / 1600)
    np.testing.assert_allclose(frames[0, 0, -2:], expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.sum(abs(frames) ** 2, axis=2), 1, atol=1e-14, rtol=0)


def test_conjugate_steering_before_power_sum(cli: ModuleType) -> None:
    speech = np.array([1.0, 2.0])
    plant = np.array([[[1.0, 0.0], [0.0, 2.0]]])
    taps = np.array([[[0.0, 0.0], [0.0, 3.0]]])
    z = np.exp(-2j * np.pi * np.arange(50, 401) / 1600)
    weights = np.stack([np.ones_like(z), z])[None] / np.sqrt(2)
    mic, beam = cli.scores(speech, plant, taps, weights)
    # Direct convolution gives [1,2,0] and [0,2,4]. The latter becomes [0,-1,-2].
    # The conjugate steering phase advances mic 2 by one sample after windowing.
    echo = residual = 0.0
    phase = np.pi * (np.arange(3) + 0.5) / 1600
    for a, b, c in (np.cos(phase), np.sin(phase)):
        left = a + 2 * b * z
        right = b + 2 * c * z
        echo += np.sum(abs(left + 2 * right) ** 2)
        residual += np.sum(abs(left - right) ** 2)
    np.testing.assert_allclose(mic, [[0, 10 * np.log10(4)]], atol=1e-12)
    np.testing.assert_allclose(beam, [[10 * np.log10(echo / residual)]], atol=1e-10, rtol=0)


def test_nearest_retains_full_tail_for_each_speaker(cli: ModuleType) -> None:
    # All four impulses in the convolution are farther apart than a frame.
    speech = np.zeros(1761)
    speech[[0, -1]] = [1, 2]
    plant = np.zeros((2, 3, 3616))
    plant[:, :, 0] = 1
    late = np.arange(1, 7).reshape(2, 3)
    plant[:, :, -1] = late
    taps = np.zeros_like(plant)
    taps[0, :, 0] = -late[0]  # A poor estimate increases energy on speaker 1.
    taps[:, :, -1] = late
    weights = np.broadcast_to(np.eye(3, dtype=complex)[[2, 0], :, None], (2, 3, 351))
    mic, beam = cli.scores(speech, plant, taps, weights)
    ratio = (1 + late**2) / (1 - taps[:, :, 0]) ** 2
    np.testing.assert_allclose(mic, 10 * np.log10(ratio), atol=1e-12, rtol=0)
    np.testing.assert_allclose(beam, mic[:, [2, 0]], atol=1e-12, rtol=0)


def test_invalid_inputs_or_undefined_ratios_stop_the_run(cli: ModuleType) -> None:
    x = np.ones(3)
    h = np.ones((1, 2, 2))
    taps = np.zeros_like(h)
    w = np.ones((1, 2, 351), dtype=complex) / np.sqrt(2)
    for bad in (h[0], h[..., :0], h * np.nan):
        with pytest.raises(ValueError):
            cli._frames(bad)
    for bad in (x[:0], x[:, None], x * np.inf, x * 0):
        with pytest.raises(ValueError):
            cli.scores(bad, h, taps, w)
    for bad in (h[..., :1], h * np.nan, h, h * np.array([[0], [1]])):
        with pytest.raises(ValueError):
            cli.scores(x, h, bad, w)
    for bad in (w[..., :350], w[:, :1], w * 2, w * np.nan, w * np.array([[1], [-1]])):
        with pytest.raises(ValueError):
            cli.scores(x, h, taps, bad)
