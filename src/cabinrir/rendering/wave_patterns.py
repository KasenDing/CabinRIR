"""Ideal first-order pressure patterns at one physical wave endpoint."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..solvers._arrays import finite_numbers
from ..solvers._pffdtd_cpu import C0
from ..solvers.wave_gradient import Endpoint, WaveGradientResponse


@dataclass(frozen=True, eq=False)
class WavePatternResponse:
    """Finite-record complex weights in [source, receiver, frequency] order."""

    frequencies_hz: NDArray[np.float64]
    transfer: NDArray[np.complex128]
    latency_s: float


def _first_order(
    pressure: NDArray[np.complex128],
    gradient: NDArray[np.complex128],
    frequencies_hz: NDArray[np.float64],
    axes: NDArray[np.float64],
    endpoint: Endpoint,
    alpha: float,
) -> NDArray[np.complex128]:
    """Combine complex pressure and a projected derivative using exp(+iωt)."""
    projection = "smcf,sc->smf" if endpoint == "source" else "smcf,mc->smf"
    dipole = np.einsum(projection, gradient, axes) / (2j * np.pi * frequencies_hz / C0)
    return alpha * pressure + (1 - alpha) * dipole


def first_order_wave(
    field: WaveGradientResponse,
    axes: ArrayLike,
    *,
    alpha: float = 0.5,
    sample_rate_hz: int = 16000,
) -> WavePatternResponse:
    """Project one physical gradient batch on fixed cabin-frame unit vectors.

    Supply one XYZ axis per differentiated device. The pressure weight alpha
    ranges from 0 (dipole) through 0.5 (cardioid) to 1 (omni). Keep the
    15 ms delay and only the positive 400–1800 Hz bins of the 80 ms record.
    """
    if not isinstance(field, WaveGradientResponse) or field.endpoint not in ("source", "receiver"):
        raise ValueError("expected a wave gradient at the source or receiver")
    weight = finite_numbers(alpha, "alpha")
    if weight.ndim or not 0 <= weight <= 1:
        raise ValueError("alpha must be a scalar between zero and one")
    shape = field.pressure.native_samples.shape
    if len(shape) != 3 or field.native_gradient.shape != (*shape[:2], 3, shape[-1]):
        raise ValueError("expected matching pressure and XYZ gradient traces")
    count = shape[0] if field.endpoint == "source" else shape[1]
    axis = finite_numbers(axes, "axes")
    if axis.shape != (count, 3) or not np.allclose(
        np.linalg.norm(axis, axis=1), 1, rtol=0, atol=1e-8
    ):
        raise ValueError(f"expected one cabin-frame unit vector per {field.endpoint}")

    pressure = field.pressure.at_rate(sample_rate_hz)
    gradient = field.gradient_at_rate(sample_rate_hz)
    frequencies = np.fft.rfftfreq(pressure.shape[-1], 1 / sample_rate_hz)
    lo, hi = field.pressure.passband_hz
    band = (frequencies >= lo) & (frequencies <= hi)
    transfer = _first_order(
        np.fft.rfft(pressure)[..., band],
        np.fft.rfft(gradient)[..., band],
        frequencies[band],
        axis,
        field.endpoint,
        float(weight),
    )
    return WavePatternResponse(frequencies[band], transfer, field.pressure.latency_s)
