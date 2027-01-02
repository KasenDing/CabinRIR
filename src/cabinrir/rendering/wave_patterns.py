"""Ideal first-order pressure patterns at either or both physical wave endpoints."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import lfilter

from ..solvers import _wave_signal as wave
from ..solvers._arrays import finite_numbers
from ..solvers._pffdtd_cpu import C0
from ..solvers.pffdtd_adapter import WaveBandResponse
from ..solvers.wave_gradient import Endpoint, WaveGradientPair, WaveGradientResponse


@dataclass(frozen=True, eq=False)
class WavePatternResponse:
    """Finite-record complex weights in [source, receiver, frequency] order."""

    frequencies_hz: NDArray[np.float64]
    transfer: NDArray[np.complex128]
    latency_s: float


def _integrate(values: NDArray[np.float64], dt: float) -> NDArray[np.float64]:
    # 1/(ik) integrates from rest with a factor c. Six-point Adams–Moulton
    # uses the current sample and five past samples, including zero prehistory.
    taps = np.array([475, 1427, -798, 482, -173, 27]) * (C0 * dt / 1440)
    return lfilter(taps, [1.0, -1.0], values, axis=-1)


def _resample_for_pressure(
    samples: NDArray[np.float64], pressure: WaveBandResponse, sample_rate_hz: int
) -> NDArray[np.float64]:
    cutoff = (
        4000.0
        if pressure.design_band_hz[1] <= 3500
        else min(float(pressure.design_band_hz[1]) + 1000.0, 0.45 * sample_rate_hz)
    )
    return wave.resample(
        samples,
        pressure.native_time_step_s,
        sample_rate_hz,
        cutoff_hz=cutoff,
        duration_s=pressure.duration_s,
    )


def _first_order_samples(
    field: WaveGradientResponse,
    axes: NDArray[np.float64],
    alpha: NDArray[np.float64],
    sample_rate_hz: int,
) -> NDArray[np.float64]:
    """Apply per-device weights on the native clock before the output cut."""
    pressure = field.pressure
    source = field.endpoint == "source"
    projection = "smct,sc->smt" if source else "smct,mc->smt"
    gradient = np.einsum(projection, field.native_gradient, axes)
    dt = pressure.native_time_step_s
    dipole = _integrate(gradient, dt)
    weight = alpha[:, None, None] if source else alpha[None, :, None]
    samples = weight * pressure.native_samples + (1 - weight) * dipole
    return _resample_for_pressure(samples, pressure, sample_rate_hz)


def _first_order_pair_samples(
    field: WaveGradientPair,
    source_axes: NDArray[np.float64],
    receiver_axes: NDArray[np.float64],
    source_alpha: NDArray[np.float64],
    receiver_alpha: NDArray[np.float64],
    sample_rate_hz: int,
) -> NDArray[np.float64]:
    """Combine both projected gradients and their mixed term in physical order."""
    dt = field.pressure.native_time_step_s
    a, b = source_alpha[:, None, None], receiver_alpha[None, :, None]
    source = np.einsum("smct,sc->smt", field.native_source_gradient, source_axes)
    receiver = np.einsum("smct,mc->smt", field.native_receiver_gradient, receiver_axes)
    mixed = np.einsum("smijt,si,mj->smt", field.native_mixed_gradient, source_axes, receiver_axes)
    # Each dipole contributes one 1/(ik). The mixed term shares its second
    # integral with the first derivatives, before any cut or rate conversion.
    first = (1 - a) * b * source + a * (1 - b) * receiver
    second = (1 - a) * (1 - b) * _integrate(mixed, dt)
    samples = a * b * field.pressure.native_samples + _integrate(first + second, dt)
    return _resample_for_pressure(samples, field.pressure, sample_rate_hz)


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


def _first_order_pair(
    pressure: NDArray[np.complex128],
    source_gradient: NDArray[np.complex128],
    receiver_gradient: NDArray[np.complex128],
    mixed_gradient: NDArray[np.complex128],
    frequencies_hz: NDArray[np.float64],
    source_axes: NDArray[np.float64],
    receiver_axes: NDArray[np.float64],
    source_alpha: float,
    receiver_alpha: float,
) -> NDArray[np.complex128]:
    """Apply the source operator to both pressure and its receiver gradient."""
    emitted = _first_order(
        pressure, source_gradient, frequencies_hz, source_axes, "source", source_alpha
    )
    ik = 2j * np.pi * frequencies_hz / C0
    mixed = np.einsum("smijf,si->smjf", mixed_gradient, source_axes)
    gradient = source_alpha * receiver_gradient + (1 - source_alpha) * mixed / ik
    return _first_order(
        emitted, gradient, frequencies_hz, receiver_axes, "receiver", receiver_alpha
    )


def _pattern(
    axes: ArrayLike, alpha: float, endpoint: Endpoint, count: int
) -> tuple[NDArray[np.float64], float]:
    weight = finite_numbers(alpha, f"{endpoint} alpha")
    if weight.ndim or not 0 <= weight <= 1:
        raise ValueError(f"{endpoint} alpha must be a scalar between zero and one")
    axis = finite_numbers(axes, f"{endpoint} axes")
    if axis.shape != (count, 3) or not np.allclose(
        np.linalg.norm(axis, axis=1), 1, rtol=0, atol=1e-8
    ):
        raise ValueError(f"expected one cabin-frame unit vector per {endpoint}")
    return axis, float(weight)


def _spectra(
    pressure: WaveBandResponse, sample_rate_hz: int, *derivatives: NDArray[np.float64]
) -> tuple[NDArray[np.float64], list[NDArray[np.complex128]]]:
    samples = pressure.at_rate(sample_rate_hz)
    frequencies = np.fft.rfftfreq(samples.shape[-1], 1 / sample_rate_hz)
    lo, hi = pressure.passband_hz
    band = (frequencies >= lo) & (frequencies <= hi)
    spectra = [np.fft.rfft(samples)[..., band]]
    for derivative in derivatives:
        output = wave.resample(derivative, pressure.native_time_step_s, sample_rate_hz)
        spectra.append(np.fft.rfft(output)[..., band])
    return frequencies[band], spectra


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
    15 ms delay and only the passband bins of the 80 ms record (default 400–1800 Hz).
    """
    if not isinstance(field, WaveGradientResponse) or field.endpoint not in ("source", "receiver"):
        raise ValueError("expected a wave gradient at the source or receiver")
    shape = field.pressure.native_samples.shape
    if len(shape) != 3 or field.native_gradient.shape != (*shape[:2], 3, shape[-1]):
        raise ValueError("expected matching pressure and XYZ gradient traces")
    count = shape[0] if field.endpoint == "source" else shape[1]
    axis, weight = _pattern(axes, alpha, field.endpoint, count)
    f, (p, g) = _spectra(field.pressure, sample_rate_hz, field.native_gradient)
    transfer = _first_order(p, g, f, axis, field.endpoint, weight)
    return WavePatternResponse(f, transfer, field.pressure.latency_s)


def first_order_wave_pair(
    field: WaveGradientPair,
    source_axes: ArrayLike,
    receiver_axes: ArrayLike,
    *,
    source_alpha: float = 0.5,
    receiver_alpha: float = 0.5,
    sample_rate_hz: int = 16000,
) -> WavePatternResponse:
    """Rotate ideal first-order sources and microphones at fixed physical points.

    Supply one cabin-frame unit axis per source and per receiver. Each side
    shares a pressure weight from 0 (dipole) to 1 (omni). The default is a
    cardioid on each side. The band and latency follow first_order_wave.
    """
    if not isinstance(field, WaveGradientPair):
        raise ValueError("expected a wave gradient pair including mixed derivatives")
    shape = field.pressure.native_samples.shape
    if (
        len(shape) != 3
        or field.native_source_gradient.shape != (*shape[:2], 3, shape[-1])
        or field.native_receiver_gradient.shape != (*shape[:2], 3, shape[-1])
        or field.native_mixed_gradient.shape != (*shape[:2], 3, 3, shape[-1])
    ):
        raise ValueError("expected matching pressure, XYZ gradients and mixed derivatives")
    s, a = _pattern(source_axes, source_alpha, "source", shape[0])
    r, b = _pattern(receiver_axes, receiver_alpha, "receiver", shape[1])
    f, (p, gs, gr, mixed) = _spectra(
        field.pressure,
        sample_rate_hz,
        field.native_source_gradient,
        field.native_receiver_gradient,
        field.native_mixed_gradient,
    )
    transfer = _first_order_pair(p, gs, gr, mixed, f, s, r, a, b)
    return WavePatternResponse(f, transfer, field.pressure.latency_s)
