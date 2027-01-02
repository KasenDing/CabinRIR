"""Evaluate microphone steering models on the same 10 Hz frequency grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from _arrivals.early import Experiment

FREQUENCIES = np.arange(500, 4001, 10)
Complex = NDArray[np.complex128]
Real = NDArray[np.float64]


def spectrum_10hz(samples: Real, rate: int) -> Complex:
    """Retain the full record at its native clock, sampled on the same 10 Hz grid."""
    nfft = rate // 10
    if rate not in (16_000, 24_000, 48_000) or not 0 < samples.shape[-1] <= nfft:
        raise ValueError("expected a record up to 100 ms at 16, 24 or 48 kHz")
    return np.fft.rfft(samples, nfft)


def spectrum(samples: Real, rate: int) -> Complex:
    """Select the fixed steering grid from 500 to 4000 Hz."""
    return spectrum_10hz(samples, rate)[..., FREQUENCIES // 10]


def improvements(delta_db: Real) -> int:
    """Do not count floating-point differences in otherwise identical gains."""
    return int(np.count_nonzero(delta_db > 1e-10))


def unit_weights(steering: Complex) -> Complex:
    norm = np.linalg.norm(steering, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("missing or nonfinite steering vector")
    return steering / norm


def gains_db(weights: Complex, measured: Complex) -> Real:
    """Score corresponding seats or broadcast target beams against all seats."""
    reference = np.sum(abs(measured) ** 2, axis=(-1, -2)) / measured.shape[-2]
    if not np.all(np.isfinite(reference) & (reference > 0)):
        raise ValueError("nonfinite or silent measured seat")
    output = np.einsum("...mf,...mf->...f", weights.conj(), measured)
    power = np.sum(abs(output) ** 2, axis=-1)
    if not np.all(np.isfinite(power) & (power > 0)):
        raise ValueError("nonfinite power or exact broadband null")
    return 10 * np.log10(power / reference)


def evaluate(steering: Complex, measured: Complex) -> tuple[Real, Real]:
    """Return target gains and off-diagonal SIR improvements by target and interferer."""
    if (
        steering.shape != measured.shape
        or measured.ndim != 3
        or measured.shape[0] < 2
        or not measured.size
        or not np.isfinite(steering).all()
        or not np.isfinite(measured).all()
    ):
        raise ValueError("expected matching finite [seat, microphone, frequency] arrays")
    weights = unit_weights(steering)
    gains = gains_db(weights[:, None], measured[None])
    target = np.diag(gains)
    change = target[:, None] - gains
    others = ~np.eye(len(target), dtype=bool)
    return target, change[others].reshape(len(target), -1)


def steering_models(data: Experiment, placement: int) -> dict[str, Complex]:
    """Construct all weights from geometry and models alone."""
    from _shoebox import steering

    shift, _, response = data.runs[placement]
    distance = np.linalg.norm(data.sources[:, None] - data.microphones, axis=-1)
    # An amplitude taper can favor nearby microphones even without phase alignment.
    nearest = np.eye(distance.shape[1])[distance.argmin(axis=1)]
    direct, box = steering(
        data.lengths, data.sources + shift, data.microphones + shift, FREQUENCIES, data.c0
    )
    return {
        "Nearest": np.broadcast_to(nearest[..., None], direct.shape),
        "Free": direct,
        "Box": box,
        "MPV direct": spectrum(response.by_order[:, :, 0], response.sample_rate_hz),
        "MPV through one": spectrum(
            response.by_order[:, :, :2].sum(axis=2), response.sample_rate_hz
        ),
        "MPV": spectrum(response.samples, response.sample_rate_hz),
    }
