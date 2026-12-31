"""WAV adapter for synchronized source tracks and stored physical microphone paths."""

import struct
import warnings
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from ..solvers.rir_tensor import load_hdf5
from .linear import render_microphones


def _read_sources(path: Path) -> tuple[int, np.ndarray]:
    """Convert interleaved frames to [source, sample] digital amplitudes."""
    try:
        with warnings.catch_warnings():
            # SciPy otherwise accepts a short data chunk and returns only the prefix.
            warnings.filterwarnings("error", "Reached EOF|Incomplete chunk", wavfile.WavFileWarning)
            rate, samples = wavfile.read(path)
    except (
        ValueError,
        struct.error,
        UnboundLocalError,
        ZeroDivisionError,
        wavfile.WavFileWarning,
    ) as exc:
        raise ValueError(f"invalid source WAV {path}: {exc}") from exc

    if samples.ndim == 1:
        samples = samples[:, None]
    tracks = samples.T.astype(np.float64)
    if samples.dtype.kind in "iu":
        # SciPy left-justifies PCM (including 24-bit in int32). Unsigned PCM is offset.
        scale = 2 ** (8 * samples.itemsize - 1)
        if samples.dtype.kind == "u":
            tracks -= scale
        tracks /= scale
    return rate, tracks


def render_wav(paths: Path, sources: Path, output: Path) -> tuple[int, int, int, float, str]:
    """Write exclusive float32 WAV and report shape, rate, peak and stored source reference."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output file: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"output directory does not exist: {output.parent}")
    tensor = load_hdf5(paths)
    rate, tracks = _read_sources(sources)
    signals = render_microphones(tensor, tracks, sample_rate_hz=rate)
    peak = float(np.max(np.abs(signals)))
    if peak > float(np.finfo(np.float32).max):
        raise ValueError("microphone peak exceeds float32 WAV range")
    frames = signals.T.astype(np.float32)
    with output.open("xb") as stream:
        wavfile.write(stream, rate, frames)
    convention = tensor.metadata.get("source_normalization")
    reference = "unspecified"
    if convention == "pra":
        reference = "pra (1/r)"
    elif convention == "green":
        reference = "green (1/(4*pi*r))"
    return signals.shape[0], signals.shape[1], rate, peak, reference
