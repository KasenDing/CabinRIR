"""Synthetic checks of complete digit replays and per-path mel features."""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("scipy")
import numpy as np
from scipy.signal import resample_poly

pytestmark = pytest.mark.solvers_cpu

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/_digit_features.py"
features = runpy.run_path(str(SCRIPT))["features"]


def test_matches_direct_convolution_and_framewise_log_bands() -> None:
    clip = np.random.default_rng(37).uniform(-1, 1, 902)
    taps = np.zeros(1840)
    taps[[440, 508, -1]] = [1, -0.6, 0.2]  # A silent first frame exercises the relative floor.
    audio = np.convolve(resample_poly(clip, 2, 1), taps)
    # 3643 samples give 22 frames, with zero extension on the right.
    edges = 700 * (10 ** np.linspace(np.log10(1 + 400 / 700), np.log10(6), 26) - 1)
    hz = np.arange(257) * 16000 / 512
    triangles = [np.interp(hz, edges[i : i + 3], [0, 1, 0]) for i in range(24)]
    frame_power = []
    for start in range(0, 22 * 160, 160):
        samples = audio[start : start + 320]
        frame = np.pad(samples, (0, 320 - len(samples))) * np.hanning(321)[:-1]
        frame_power.append(triangles @ (abs(np.fft.rfft(frame, n=512)) ** 2))
    levels = np.log(np.maximum(frame_power, np.max(frame_power) * 1e-8))
    groups = np.split(levels, [3, 6, 9, 12, 15, 18, 20])
    expected = np.concatenate([x.mean(axis=0) for x in groups])
    np.testing.assert_allclose(
        features(clip, taps[None])[0], expected - expected.mean(), rtol=0, atol=1e-10
    )


def test_gain_and_path_order_are_independent() -> None:
    clip = np.sin(2 * np.pi * 900 * np.arange(1040) / 8000)
    paths = np.zeros((3, 1840))
    paths[np.arange(3), [240, 800, 1660]] = [1, -2, 0.125]
    actual = features(clip, paths)
    assert actual.shape == (3, 192)
    np.testing.assert_allclose(actual.mean(axis=1), 0, atol=1e-13)
    assert not np.allclose(actual[0], actual[-1])
    for row in (2, 0, 1):
        alone = features(-0.3 * clip, paths[[row]] * 1e-190)
        np.testing.assert_allclose(alone[0], actual[row], atol=1e-9)


def test_last_clip_sample_after_two_seconds_and_final_tap_survive() -> None:
    clip = np.zeros(16001)
    taps = np.zeros((1, 1840))
    clip[-1] = taps[0, -1] = 1
    # Only the final partial frame contains the delayed pulse.
    blocks = features(clip, taps).reshape(8, 24)
    np.testing.assert_allclose(blocks[:7], blocks[0, 0], atol=1e-12)
    assert blocks[-1].min() > blocks[0, 0]


def test_reject_invalid_or_silent_inputs() -> None:
    clip = np.ones(1000)
    paths = np.ones((2, 1840))
    for bad in (clip[:0], clip[None], clip * 0, clip * np.nan, clip.astype(complex)):
        with pytest.raises(ValueError):
            features(bad, paths)
    for bad in (paths[:0], paths[:, :0], paths[0], paths * np.inf, paths.astype(bool)):
        with pytest.raises(ValueError):
            features(clip, bad)
    paths[1] = 0
    with pytest.raises(ValueError, match="silent"):
        features(clip, paths)
