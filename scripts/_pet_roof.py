"""Normal incidence on the 9 mm compressed PET roof board of Ishida & Shinohara (2002)."""

import numpy as np
from numpy.typing import NDArray

from cabinrir.materials import Air, MikiModel, PorousStack

# https://doi.org/10.1299/kikaic.68.774, §3.2.3, Eqs. (3)–(9) and Fig. 9.
AIR = Air(rho0=1.205, c0=340)
BOARD = MikiModel(flow_resistivity=50_000, thickness=0.009)
GAPS_M = (0.0, 0.040, 0.080, 0.120, 0.160, 0.200)
FREQUENCIES_HZ = np.arange(630, 4001, dtype=float)


def reference_impedance(gap_m: float) -> NDArray[np.complex128]:
    """Paper's equivalent fluid and a lossless cavity. Return surface Z in Pa·s/m."""
    f = FREQUENCIES_HZ
    k = 2 * np.pi * f / AIR.c0
    x = AIR.rho0 * f / BOARD.flow_resistivity
    z = AIR.z0 * (1 + 0.0571 * x**-0.754 - 0.0870j * x**-0.732)
    gamma = k * (0.189 * x**-0.595 + 1j * (1 + 0.0978 * x**-0.700))
    # Start at the rigid wall with unit pressure and zero velocity. Use the
    # pressure/velocity pair at the rear face so a flush mount needs no limit.
    p = np.cos(k * gap_m)
    u = 1j * np.sin(k * gap_m) / AIR.z0
    c = np.cosh(gamma * BOARD.thickness)
    s = np.sinh(gamma * BOARD.thickness)
    return (c * p + z * s * u) / (s * p / z + c * u)


def _trough(alpha: NDArray[np.float64], gap_m: float) -> str:
    """Locate the dip near one half-wave across the rear cavity."""
    if not gap_m:
        return "—"
    half_wave = AIR.c0 / (2 * gap_m)
    window = np.flatnonzero(
        (FREQUENCIES_HZ >= 0.75 * half_wave) & (FREQUENCIES_HZ <= 1.1 * half_wave)
    )
    i = np.argmin(alpha[window])
    if i == 0 or i == len(window) - 1:
        raise ValueError("cavity trough outside search interval")
    index = window[i]
    return f"{FREQUENCIES_HZ[index]:.0f} / {alpha[index]:.3f}"


def roof_comparison() -> str:
    """Compare two forward predictions with identical thickness, gap and air."""
    rows = [
        "| Gap (m) | Model | α at 630 Hz | α at 1 kHz | First cavity dip (Hz / α) |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    points = np.searchsorted(FREQUENCIES_HZ, [630, 1000])
    for gap in GAPS_M:
        z = reference_impedance(gap)
        reflection = (z - AIR.z0) / (z + AIR.z0)
        miki = PorousStack((BOARD,), air_gap=gap)
        for name, alpha in (
            ("Eqs. 3–9", 1 - abs(reflection) ** 2),
            ("Miki", miki.absorption(FREQUENCIES_HZ, air=AIR)),
        ):
            a, b = alpha[points]
            rows.append(f"| {gap:.3f} | {name} | {a:.3f} | {b:.3f} | {_trough(alpha, gap)} |")
    return "\n".join(rows)
