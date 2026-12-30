"""Offline microphone renders using synthetic responses in physical channel order."""

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.augmentation import clip_playback, memory_polynomial, mix_noise
from cabinrir.rendering import render_microphones
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5, save_hdf5


def _tensor(rirs: np.ndarray, rate: int = 16000, direction: str = "forward") -> RIRTensor:
    metadata = {
        "cabin_spec": {"fixture": "synthetic"},
        "material_spec": {"fixture": "synthetic"},
        "source_positions": [[0.7, 0.4, 0.5], [0.7, -0.4, 0.5]],
        "receiver_positions": [[1.2, 0, 1], [1.2, 0.2, 1], [1.2, -0.2, 1]],
        "direction": direction,
        "solver_version": "render-fixture 1",
        "seed": 13,
        "c0": 343.0,
        "crossover_hz": None,
    }
    return RIRTensor(rirs, rate, metadata)


@pytest.mark.parametrize(("rate", "direction"), [(16000, "forward"), (48000, "reciprocal")])
def test_physical_channel_order_after_hdf5(tmp_path: Path, rate: int, direction: str) -> None:
    h = np.zeros((2, 3, 4), dtype=np.float32)
    h[0, 0, 1], h[1, 0, 0] = 2, -0.5
    h[1, 1, 3], h[0, 2, 0] = -0.25, -1
    path = tmp_path / "paths.h5"
    save_hdf5(path, _tensor(h, rate, direction))
    signals = [[3, 0, 0], [0, 4, 2]]
    actual = render_microphones(load_hdf5(path), signals, sample_rate_hz=rate)
    expected = [
        [0, 4, -1, 0, 0, 0],  # Both sources arrive at the first microphone at sample 1.
        [0, 0, 0, 0, -1, -0.5],
        [-3, 0, 0, 0, 0, 0],
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-13)


@pytest.mark.parametrize(("n", "length"), [(1, 1), (1, 17), (9, 1), (4093, 41), (11, 283)])
def test_full_linear_convolution(n: int, length: int) -> None:
    rng = np.random.default_rng(13)
    h = rng.normal(size=(2, 3, length)).astype(np.float32)
    signals = rng.normal(size=(2, n)).astype(np.float32)
    expected = [
        sum(np.convolve(signals[s].astype(np.float64), h[s, r]) for s in range(2)) for r in range(3)
    ]
    tensor = _tensor(h)
    before = signals.copy(), h.copy()
    actual = render_microphones(tensor, signals, sample_rate_hz=16000)
    np.testing.assert_array_equal(signals, before[0])
    np.testing.assert_array_equal(h, before[1])
    np.testing.assert_array_equal(render_microphones(tensor, signals, sample_rate_hz=16000), actual)
    assert actual.dtype == np.float64
    assert actual.shape == (3, n + length - 1)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "signals",
    [
        np.zeros(2),
        np.zeros((2, 1, 1)),
        np.zeros((3, 2)),
        np.zeros((2, 0)),
        [[1, 2], [3]],
        np.ones((2, 1), dtype=bool),
        [[0, True], [1, 2]],
        [[1j], [2]],
        [[1], [np.nan]],
        [[np.inf], [1]],
        np.ma.array([[1], [2]], mask=[[True], [False]]),
    ],
)
def test_invalid_signals(signals: object) -> None:
    tensor = _tensor(np.zeros((2, 3, 1), dtype=np.float32))
    with pytest.raises(ValueError):
        render_microphones(tensor, signals, sample_rate_hz=16000)


@pytest.mark.parametrize("rate", [48000, 16000.0, True])
def test_rate_must_match_exactly(rate: int) -> None:
    tensor = _tensor(np.ones((2, 3, 1), dtype=np.float32))
    with pytest.raises(ValueError):
        render_microphones(tensor, [[1], [2]], sample_rate_hz=rate)


def test_finite_inputs_that_overflow_during_mixing() -> None:
    tensor = _tensor(np.ones((2, 3, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="nonfinite"):
        render_microphones(tensor, [[1e308], [1e308]], sample_rate_hz=16000)


def test_revalidate_mutable_paths_and_metadata() -> None:
    tensor = _tensor(np.zeros((2, 3, 2), dtype=np.float32))
    tensor.rirs[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        render_microphones(tensor, [[1], [2]], sample_rate_hz=16000)
    tensor.rirs[0, 0, 0] = 0
    tensor.metadata["receiver_positions"].pop()
    with pytest.raises(ValueError):
        render_microphones(tensor, [[1], [2]], sample_rate_hz=16000)


@pytest.mark.parametrize("rate", [16000, 48000])
def test_loudspeaker_and_dry_talker_with_microphone_noise(rate: int) -> None:
    h = np.zeros((2, 3, 2), dtype=np.float32)
    h[0, 0, 1], h[1, 1, 0], h[:, 2, 0] = 2, 1, [1, -1]
    # Only the loudspeaker sees the limiter and delayed cubic term.
    limited = clip_playback([[2, -2]], mode="hard", threshold=1)
    speaker = memory_polynomial(limited, coefficients=[[[1, 0], [0, 0], [0, -0.25]]])
    signals = np.vstack((speaker, [3, 0, 0]))
    clean = render_microphones(_tensor(h, rate), signals, sample_rate_hz=rate)
    expected = [[0, 2, -2.5, 0.5], [3, 0, 0, 0], [-2, -1.25, 0.25, 0]]
    np.testing.assert_allclose(clean, expected, atol=1e-13)
    noise = np.arange(12).reshape(3, 4)
    result = mix_noise(
        clean, noise, sample_rate_hz=rate, noise_sample_rate_hz=rate, snr_db=10, seed=23
    )
    gain = np.linalg.norm(expected) / (np.sqrt(10) * np.linalg.norm(noise))
    np.testing.assert_allclose(result.samples, expected + gain * noise, atol=1e-13)
