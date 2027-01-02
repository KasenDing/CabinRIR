"""Synthetic playback checks independent of the acoustic path."""

import math

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.augmentation import clip_playback, dc_block_playback, memory_polynomial


def test_identity_and_per_source_memory() -> None:
    dry = np.array([[2, -1, 0, 3], [1, 0, -2, 0]], dtype=np.int16)
    before = dry.copy()
    identity = memory_polynomial(dry, coefficients=np.ones((2, 1, 1)))
    assert identity.dtype == np.float64
    np.testing.assert_array_equal(identity, dry)

    # First speaker mixes three delayed powers. The second only inverts and delays.
    bank = np.zeros((2, 3, 3))
    bank[0] = np.diag([1, 0.5, -0.25])
    bank[1, 0, 1] = -0.5
    wet = memory_polynomial(dry, coefficients=bank)
    np.testing.assert_array_equal(wet, [[2, 1, -1.5, 3.25, 4.5, -6.75], [0, -0.5, 0, 1, 0, 0]])
    np.testing.assert_array_equal(memory_polynomial(dry, coefficients=bank), wet)
    np.testing.assert_array_equal(dry, before)


def test_linear_superposition_and_longer_filter() -> None:
    def process(x: np.ndarray) -> np.ndarray:
        return memory_polynomial(x, coefficients=[[[0, 1, 0, -0.25]]])

    a, b = np.array([[1, 0]]), np.array([[0, -2]])
    np.testing.assert_array_equal(process(a), [[0, 1, 0, -0.25, 0]])
    np.testing.assert_array_equal(process(2 * a + b), 2 * process(a) + process(b))


@pytest.mark.parametrize("rate", [16000, 48000])
def test_analytic_cubic_thd(rate: int) -> None:
    # 100 whole cycles in 100 ms, with the third harmonic below Nyquist.
    amplitude, cubic = 0.5, -0.4
    x = amplitude * np.cos(2 * np.pi * 1000 * np.arange(rate // 10) / rate)
    (wet,) = memory_polynomial([x], coefficients=[[[1], [0], [cubic]]])
    harmonics = (2 / x.size) * np.fft.rfft(wet)[100::100]
    third = cubic * amplitude**3 / 4
    fundamental = amplitude + 3 * third
    assert harmonics[0] == pytest.approx(fundamental, abs=1e-12)
    assert harmonics[2] == pytest.approx(third, abs=1e-12)
    thd = np.linalg.norm(harmonics[1:]) / abs(harmonics[0])
    assert thd == pytest.approx(abs(third / fundamental), abs=1e-12)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_clipping_bounds_and_source_order(rate: int) -> None:
    tone = 2 * np.cos(2 * np.pi * 1000 * np.arange(rate // 100) / rate)
    dry = np.stack([tone, -tone / 8])
    for mode in ("hard", "soft"):
        y = clip_playback(dry, mode=mode, threshold=0.5)
        assert y.dtype == np.float64 and y.shape == dry.shape
        assert np.max(np.abs(y)) <= 0.5
        np.testing.assert_array_equal(clip_playback(dry, mode=mode, threshold=0.5), y)
        if mode == "hard":
            assert y[0].min() == -0.5 and y[0].max() == 0.5
            np.testing.assert_array_equal(y[1], dry[1])
        else:
            np.testing.assert_allclose(y[:, 0], [0.5 * math.tanh(4), -0.5 * math.tanh(0.5)])
    np.testing.assert_array_equal(dry[0], tone)


@pytest.mark.parametrize(
    "signals", [[1], [[]], [[[0]]], [[1, True]], [[1j]], [[np.inf]], np.ma.array([[0]])]
)
def test_invalid_tracks(signals: object) -> None:
    with pytest.raises(ValueError):
        memory_polynomial(signals, coefficients=[[[1]]])
    with pytest.raises(ValueError):
        clip_playback(signals, mode="hard", threshold=1)


@pytest.mark.parametrize(
    "bank", [[[1]], [[], []], [[[]]], [[[1]], [[2]]], [[[True]]], [[[np.nan]]], [[[1j]]]]
)
def test_invalid_coefficients(bank: object) -> None:
    with pytest.raises(ValueError, match="coefficients"):
        memory_polynomial([[1]], coefficients=bank)


def test_invalid_levels_and_overflow() -> None:
    for threshold in (0, -1, True, np.nan, np.inf, [1]):
        with pytest.raises(ValueError, match="threshold"):
            clip_playback([[1]], mode="soft", threshold=threshold)
    with pytest.raises(ValueError, match="mode"):
        clip_playback([[1]], mode="compress", threshold=1)
    with pytest.raises(ValueError, match="nonfinite"):
        memory_polynomial([[1e200]], coefficients=[[[1], [1]]])


def test_asymmetric_clipping_and_dc_block() -> None:
    x = np.array([[2.0, -2.0, 0.2, -0.2]], dtype=np.float64)
    y_hard = clip_playback(x, mode="hard", threshold=0.8, neg_threshold=0.5)
    np.testing.assert_allclose(y_hard, [[0.8, -0.5, 0.2, -0.2]])
    y_soft = clip_playback(x, mode="soft", threshold=0.8, neg_threshold=0.5)
    assert y_soft[0, 0] > 0.0 and y_soft[0, 0] < 0.8
    assert y_soft[0, 1] < 0.0 and y_soft[0, 1] > -0.5

    pytest.importorskip("scipy")
    dc_sig = np.full((1, 4000), 0.5, dtype=np.float64)
    blocked = dc_block_playback(dc_sig, pole=0.99)
    assert abs(float(blocked[0, -1])) < 1e-6
    with pytest.raises(ValueError, match="pole"):
        dc_block_playback(dc_sig, pole=1.0)
