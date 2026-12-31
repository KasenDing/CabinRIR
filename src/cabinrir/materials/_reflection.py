"""Local plane-wave pressure reflection errors before scattering."""

import numpy as np
from numpy.typing import NDArray

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def angular_peak(target: ComplexArray, actual: ComplexArray) -> tuple[RealArray, RealArray]:
    """Maximize the absolute reflection difference at each frequency over 0 < u <= 1."""
    a, b = np.abs(target), np.abs(actual)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and (a > 0).all() and (b > 0).all()):
        raise ValueError("expected finite nonzero admittances")
    # The error is proportional to u / (|u + target| |u + actual|). Its
    # logarithmic slope decreases through zero between the two magnitudes.
    # Bisect in log cosine to resolve peaks arbitrarily close to grazing.
    lo = np.log(np.minimum(1, np.minimum(a, b)))
    hi = np.log(np.minimum(1, np.maximum(a, b)))
    for _ in range(48):
        mid = (lo + hi) / 2
        u = np.exp(mid)
        rising = (u / (u + target) + u / (u + actual)).real < 1
        lo, hi = np.where(rising, mid, lo), np.where(rising, hi, mid)
    u = np.exp(hi)
    error = np.abs((u - actual) / (u + actual) - (u - target) / (u + target))
    return error, u


def reflection_errors(
    reference: ComplexArray, prediction: ComplexArray, z0: float, *, all_angles: bool
) -> tuple[RealArray, RealArray]:
    """Compare two SI impedance spectra. Return absolute errors and incidence cosines."""
    if all_angles:
        return angular_peak(z0 / reference, z0 / prediction)
    ref = (reference - z0) / (reference + z0)
    pred = (prediction - z0) / (prediction + z0)
    errors = np.abs(pred - ref)
    return errors, np.ones_like(errors)
