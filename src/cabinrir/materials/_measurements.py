"""Complex measurement files and a free-field pressure/velocity reference."""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from math import atan2, degrees, hypot, isfinite, log10, tau
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .library import _hz
from .models import Air, _positive

PROBE_COLUMNS = "Hz, Re p, Im p, Re u, Im u"
# Rescaling both channels can perturb their ratio by a few rounding units.
RATIO_RTOL = 8 * np.finfo(float).eps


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


@dataclass(frozen=True, eq=False)
class ProbeReference:
    """Free-field p/u and its deviation from the predicted outgoing wave."""

    measured: dict[float, complex]
    ratios: NDArray[np.complex128]
    digest: str
    distance_m: float
    peak: float
    peak_hz: float

    @property
    def peak_report(self) -> str:
        return f"Peak |C - 1| {self.peak} at {_hz(self.peak_hz)} Hz"

    def fit_record(self, limit: float) -> str:
        """Require a passing reference and retain the evidence without a local path."""
        limit = _positive("probe deviation limit", limit, allow_zero=True)
        record = (
            f"Free-field probe CSV SHA-256 {self.digest}. "
            f"Source to probe {self.distance_m} m. {self.peak_report}."
        )
        if self.peak > limit:
            raise ValueError(f"{record} Peak exceeds the limit {limit}.")
        return f"{record} Peak within the limit {limit}."

    def check_sweep(self, grid: list[float], impedance: NDArray[np.complex128]) -> None:
        """Compare raw channel ratios before any reference-plane shift."""
        try:
            reference = [self.measured[hz] for hz in grid]
        except KeyError as exc:
            raise ValueError(f"probe reference missing {_hz(exc.args[0])} Hz") from exc
        if np.allclose(reference, impedance, rtol=RATIO_RTOL, atol=0):
            raise ValueError("material sweep repeats the free-field probe p/u")


def read_probe(path: Path, air: Air, distance_m: float) -> ProbeReference:
    """Compare p/u with a free outgoing monopole. Keep reversed polarity visible."""
    distance_m = _positive("--distance-m", distance_m)
    z0 = _positive("air.z0", air.z0)
    measured: dict[float, complex] = {}

    def reference(row: list[str]) -> tuple[float, complex]:
        hz, pressure, velocity = pressure_velocity(row)
        # Euler's equation for exp(+jωt) and outward velocity gives
        # ρc u = p (1 + 1/(jkd)). Here d is source-to-probe spacing.
        kd = tau * (hz / air.c0) * distance_m
        if not 0 < kd < float("inf"):
            raise ValueError("cannot resolve a positive finite wavenumber times distance")
        measured[hz] = pressure / velocity
        ratio = measured[hz] / z0 * complex(1, -1 / kd)
        if not ratio or not isfinite(hypot(ratio.real, ratio.imag)):
            raise ValueError("expected a finite nonzero reference ratio")
        return hz, ratio

    grid, ratios, digest = read_complex_csv(path, PROBE_COLUMNS, reference)
    errors = abs(ratios - 1)
    index = int(errors.argmax())
    return ProbeReference(measured, ratios, digest, distance_m, float(errors[index]), grid[index])


def probe_report(path: Path, air: Air, distance_m: float, limit: float | None) -> str:
    if limit is not None:
        limit = _positive("--max-deviation", limit, allow_zero=True)
    probe = read_probe(path, air, distance_m)
    rows = [
        "Free-field monopole | exp(+jωt) | velocity positive away from the source",
        f"Source to probe | {probe.distance_m} m | Air | {air.rho0} kg/m³ | {air.c0} m/s",
        f"SHA-256 | {probe.digest}",
        "Hz | Re C | Im C | Gain (dB) | Phase (deg) | Deviation",
    ]
    errors = abs(probe.ratios - 1)
    for hz, c, error in zip(probe.measured, probe.ratios, errors, strict=True):
        db = 20 * log10(abs(c))
        phase = degrees(atan2(c.imag, c.real))
        rows.append(
            f"{_hz(hz)} | {c.real:.12g} | {c.imag:.12g} | {db:.9g} | {phase:.9g} | {error:.12g}"
        )
    rows.append(probe.peak_report)
    if limit is not None:
        if probe.peak > limit:
            raise ValueError("\n".join([*rows, f"Peak exceeds the limit {limit}."]))
        rows.append(f"Peak within the limit {limit}.")
    return "\n".join(rows)
