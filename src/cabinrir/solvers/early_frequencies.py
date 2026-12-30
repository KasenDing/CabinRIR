"""Frequency coverage shared by material sampling and early rendering."""

import numpy as np
from numpy.typing import NDArray

DESIGN_BAND_HZ = (200, 7000)


def passband_hz(design_band_hz: tuple[int, int]) -> tuple[int, int]:
    """Reserve both filter transitions and stay inside the original usable band."""
    if (
        not isinstance(design_band_hz, tuple)
        or len(design_band_hz) != 2
        or not all(type(hz) is int for hz in design_band_hz)
    ):
        raise ValueError("design_band_hz must be a pair of integer frequencies in Hz")
    low, high = design_band_hz
    if not DESIGN_BAND_HZ[0] <= low < high <= DESIGN_BAND_HZ[1]:
        raise ValueError("design_band_hz must increase within 200–7000 Hz")
    lo, hi = low + 200, min(high - 200, 6000)
    if lo >= hi:
        raise ValueError("design_band_hz leaves no passband after transitions below 6000 Hz")
    return lo, hi


def frequencies_hz(design_band_hz: tuple[int, int] = DESIGN_BAND_HZ) -> NDArray[np.float64]:
    """Evaluate materials only on the design interval, including the transition bands."""
    passband_hz(design_band_hz)
    low, high = design_band_hz
    return np.arange(low, high + 1, dtype=np.float64)
