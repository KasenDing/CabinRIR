"""Convolve synchronized dry source tracks with physical source-to-receiver paths."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import oaconvolve

from ..solvers._arrays import finite_numbers
from ..solvers.rir_tensor import RIRTensor


def render_microphones(
    tensor: RIRTensor, signals: ArrayLike, *, sample_rate_hz: int
) -> NDArray[np.float64]:
    """Render [source, sample] tracks to [receiver, sample] with the full response tail.

    Both forward and reciprocal tensors already use physical channel order.
    All tracks start at sample zero. Supply any intended offsets as leading silence.
    Levels and delays are preserved without resampling, clipping or normalization.
    """
    if not isinstance(tensor, RIRTensor):
        raise ValueError("expected an RIRTensor")
    tensor._validate()  # The caller can still mutate samples and metadata after loading.
    if type(sample_rate_hz) is not int or sample_rate_hz != tensor.sample_rate_hz:
        raise ValueError("sample_rate_hz must match the RIRTensor")
    tracks = finite_numbers(signals, "signals")
    sources, receivers, taps = tensor.rirs.shape
    if tracks.ndim != 2 or tracks.shape[0] != sources or not tracks.shape[1]:
        raise ValueError(f"expected {sources} source tracks with shape [sources, samples]")

    # Accumulate one path at a time so long clips need no [source, receiver, time] buffer.
    output = np.zeros((receivers, tracks.shape[1] + taps - 1), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for track, paths in zip(tracks, tensor.rirs):
            for channel, response in zip(output, paths):
                channel += oaconvolve(track, response.astype(np.float64), mode="full")
    if not np.isfinite(output).all():
        raise ValueError("nonfinite rendered samples, check source levels and RIR gains")
    return output
