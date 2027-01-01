"""Complex measurement files and a free-field pressure/velocity reference."""

import csv
from collections.abc import Callable
from hashlib import sha256
from io import StringIO
from math import atan2, degrees, hypot, isfinite, log10, tau
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .library import _hz
from .models import Air, _positive

PROBE_COLUMNS = "Hz, Re p, Im p, Re u, Im u"


def pressure_velocity(row: list[str]) -> tuple[float, complex, complex]:
    """Read colocated channels. Only a material sweep requires positive active intensity."""
    hz, pr, pi, ur, ui = map(float, row)
    if not all(map(isfinite, (pr, pi, ur, ui))):
        raise ValueError("expected finite pressure and velocity")
    velocity = complex(ur, ui)
    if not velocity:
        raise ValueError("normal particle velocity must be nonzero")
    return hz, complex(pr, pi), velocity


def read_complex_csv(
    path: Path, columns: str, parse: Callable[[list[str]], tuple[float, complex]]
) -> tuple[list[float], NDArray[np.complex128], str]:
    """Check one ordered sweep and fingerprint the same bytes, including BOM and line endings."""
    raw = path.read_bytes()
    frequencies: list[float] = []
    values: list[complex] = []
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    try:
        for row in reader:
            hz, value = parse(row)
            if not isfinite(hz) or hz <= 0 or (frequencies and hz <= frequencies[-1]):
                raise ValueError("expected strictly increasing positive frequencies")
            frequencies.append(hz)
            values.append(value)
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{path} line {reader.line_num}: expected {columns} ({exc})") from exc
    if not frequencies:
        raise ValueError(f"{path}: empty impedance sweep")
    return frequencies, np.asarray(values), sha256(raw).hexdigest()


def probe_report(path: Path, air: Air, distance_m: float, limit: float | None) -> str:
    """Compare p/u with a free outgoing monopole. Keep reversed polarity visible."""
    distance_m = _positive("--distance-m", distance_m)
    z0 = _positive("air.z0", air.z0)
    if limit is not None:
        limit = _positive("--max-deviation", limit, allow_zero=True)

    def reference(row: list[str]) -> tuple[float, complex]:
        hz, pressure, velocity = pressure_velocity(row)
        # Euler's equation for exp(+jωt) and outward velocity gives
        # ρc u = p (1 + 1/(jkd)). Here d is source-to-probe spacing.
        kd = tau * (hz / air.c0) * distance_m
        if not 0 < kd < float("inf"):
            raise ValueError("cannot resolve a positive finite wavenumber times distance")
        ratio = (pressure / velocity) / z0 * complex(1, -1 / kd)
        if not ratio or not isfinite(hypot(ratio.real, ratio.imag)):
            raise ValueError("expected a finite nonzero reference ratio")
        return hz, ratio

    grid, ratios, digest = read_complex_csv(path, PROBE_COLUMNS, reference)
    rows = [
        "Free-field monopole | exp(+jωt) | velocity positive away from the source",
        f"Source to probe | {distance_m} m | Air | {air.rho0} kg/m³ | {air.c0} m/s",
        f"SHA-256 | {digest}",
        "Hz | Re C | Im C | Gain (dB) | Phase (deg) | Deviation",
    ]
    errors = abs(ratios - 1)
    for hz, c, error in zip(grid, ratios, errors, strict=True):
        db = 20 * log10(abs(c))
        phase = degrees(atan2(c.imag, c.real))
        rows.append(
            f"{_hz(hz)} | {c.real:.12g} | {c.imag:.12g} | {db:.9g} | {phase:.9g} | {error:.12g}"
        )
    index = int(errors.argmax())
    peak = float(errors[index])
    rows.append(f"Peak |C - 1| {peak} at {_hz(grid[index])} Hz")
    if limit is not None:
        if peak > limit:
            raise ValueError("\n".join([*rows, f"Peak exceeds the limit {limit}."]))
        rows.append(f"Peak within the limit {limit}.")
    return "\n".join(rows)
