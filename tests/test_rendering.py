"""Offline microphone renders using synthetic responses in physical channel order."""

import sys
import wave
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np
from scipy.io import wavfile

from cabinrir.__main__ import main
from cabinrir.augmentation import clip_playback, memory_polynomial, mix_noise
from cabinrir.rendering import render_microphones
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5, save_hdf5


def _tensor(rirs: np.ndarray, rate: int = 16000, direction: str = "forward") -> RIRTensor:
    metadata = {
        "cabin_spec": {"fixture": "synthetic"},
        "material_spec": {"fixture": "synthetic"},
        "source_positions": [[0.7, 0.4, 0.5], [0.7, -0.4, 0.5]][: rirs.shape[0]],
        "receiver_positions": [[1.2, 0, 1], [1.2, 0.2, 1], [1.2, -0.2, 1]][: rirs.shape[1]],
        "direction": direction,
        "solver_version": "render-fixture 1",
        "seed": 13,
        "c0": 343.0,
        "crossover_hz": None,
    }
    return RIRTensor(rirs, rate, metadata)


def _delayed_mix() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = np.zeros((2, 3, 4), dtype=np.float32)
    h[0, 0, 1], h[1, 0, 0] = 2, -0.5
    h[1, 1, 3], h[0, 2, 0] = -0.25, -1
    signals = np.array([[3, 0, 0], [0, 4, 2]])
    expected = np.array(
        [
            [0, 4, -1, 0, 0, 0],  # Both sources arrive at the first microphone at sample 1.
            [0, 0, 0, 0, -1, -0.5],
            [-3, 0, 0, 0, 0, 0],
        ]
    )
    return h, signals, expected


@pytest.mark.parametrize(("rate", "direction"), [(16000, "forward"), (48000, "reciprocal")])
def test_physical_channel_order_after_hdf5(tmp_path: Path, rate: int, direction: str) -> None:
    h, signals, expected = _delayed_mix()
    path = tmp_path / "paths.h5"
    save_hdf5(path, _tensor(h, rate, direction))
    actual = render_microphones(load_hdf5(path), signals, sample_rate_hz=rate)
    np.testing.assert_allclose(actual, expected, atol=1e-13)


@pytest.fixture
def render_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    paths, dry, out = tmp_path / "paths.h5", tmp_path / "sources.wav", tmp_path / "mics.wav"
    args = ["cabinrir", "render-mics", str(paths), str(dry), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    return paths, dry, out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("convention", "label"),
    [
        (None, "unspecified"),
        ("custom", "unspecified"),
        ("pra", "pra (1/r)"),
        ("green", "green (1/(4*pi*r))"),
    ],
)
def test_render_mics_reciprocal_float_wav(
    render_files: tuple[Path, Path, Path],
    dtype: type,
    capsys: pytest.CaptureFixture[str],
    convention: str | None,
    label: str,
) -> None:
    paths, dry, out = render_files
    h, signals, expected = _delayed_mix()
    tensor = _tensor(h, direction="reciprocal")
    if convention is not None:
        tensor.metadata["source_normalization"] = convention
    save_hdf5(paths, tensor)
    wavfile.write(dry, 16000, signals.T.astype(dtype))
    main()
    message = capsys.readouterr().out
    assert "Rendered 3 microphones | 6 samples at 16000 Hz | peak 4" in message
    assert f"source normalization {label} |" in message
    rate, data = wavfile.read(out)
    assert rate == 16000 and data.dtype == np.float32
    np.testing.assert_allclose(data, expected.T, atol=1e-7)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_render_mics_mono_pcm_scale(render_files: tuple[Path, Path, Path], width: int) -> None:
    paths, dry, out = render_files
    save_hdf5(paths, _tensor(np.ones((1, 1, 1), dtype=np.float32), rate=48000))
    # Pack the original PCM width, including 24-bit samples that SciPy left-justifies.
    scale = 1 << (8 * width - 1)
    values = [-scale, -1, 0, 1, scale // 2, scale - 1]
    bias = 128 if width == 1 else 0
    with wave.open(str(dry), "wb") as stream:
        stream.setparams((1, width, 48000, len(values), "NONE", "not compressed"))
        stream.writeframes(
            b"".join((v + bias).to_bytes(width, "little", signed=width > 1) for v in values)
        )
    main()
    rate, data = wavfile.read(out)
    assert rate == 48000 and data.dtype == np.float32
    np.testing.assert_array_equal(data, (np.array(values) / scale).astype(np.float32))


@pytest.mark.parametrize(
    "problem", ["rate", "channels", "nonfinite", "overflow", "wav", "truncated", "hdf5", "exists"]
)
def test_render_mics_rejects_invalid_files_without_overwrite(
    render_files: tuple[Path, Path, Path], problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    paths, dry, out = render_files
    save_hdf5(paths, _tensor(np.ones((2, 3, 1), dtype=np.float32)))
    data = np.ones((6, 1 if problem == "channels" else 2), dtype=np.float64)
    if problem == "nonfinite":
        data[0, 0] = np.nan
    elif problem == "overflow":
        data[0, :] = np.finfo(np.float32).max
    wavfile.write(dry, 48000 if problem == "rate" else 16000, data)
    if problem == "wav":
        dry.write_bytes(b"not a WAV")
    elif problem == "truncated":
        # Drop one whole frame. Readers may return an apparently valid shorter track.
        dry.write_bytes(dry.read_bytes()[: -data.strides[0]])
    elif problem == "hdf5":
        paths.write_bytes(b"not HDF5")
    elif problem == "exists":
        out.write_bytes(b"keep")
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "Traceback" not in capsys.readouterr().err
    if problem == "exists":
        assert out.read_bytes() == b"keep"
    else:
        assert not out.exists()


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
