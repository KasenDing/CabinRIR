"""Screen a saved boundary against pointwise normal-incidence absorption intervals."""

import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ._backing import ROUND_OFF, Layers, reflection_disk, shared_gap_report
from .library import MaterialProfile, _hz
from .models import Air


def _read(path: Path) -> tuple[list[float], NDArray[np.float64], str]:
    raw = path.read_bytes()
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    grid: list[float] = []
    intervals = []
    try:
        # A header keeps even a single interval out of the headerless impedance reader.
        if next(reader, None) != ["Hz", "alpha_min", "alpha_max"]:
            raise ValueError("expected header Hz,alpha_min,alpha_max")
        for row in reader:
            frequency, lower, upper = row
            hz = float(frequency)
            if not isfinite(hz) or hz <= 0 or (grid and hz <= grid[-1]):
                raise ValueError("expected strictly increasing finite positive frequencies")
            low, high = Decimal(lower), Decimal(upper)
            if not 0 <= low <= high <= 1:
                raise ValueError("expected 0 <= alpha_min <= alpha_max <= 1")
            grid.append(hz)
            # Subtract before rounding to float to resolve small reflected powers near α = 1.
            intervals.append((float(1 - high), float(1 - low)))
    except (ValueError, InvalidOperation, csv.Error) as exc:
        raise ValueError(
            f"{path} line {reader.line_num}: invalid absorption interval ({exc})"
        ) from exc
    if not grid:
        raise ValueError(f"{path}: no absorption intervals")
    return grid, np.sqrt(intervals), sha256(raw).hexdigest()


def absorption_bounds(
    profile: MaterialProfile,
    tag: str,
    path: Path,
    air: Air,
    layers: Layers | None,
    gap_range_m: tuple[float, float] | None,
) -> tuple[list[str], float]:
    """Report the distance to each allowed reflection magnitude interval, never a phase."""
    grid, intervals, digest = _read(path)
    profile.check_source_bands(tag, grid, include_scattering=False)
    model = profile.surfaces[tag].model
    # Use pressure and velocity directly, including a velocity node behind a textile.
    p, v = model._local_state(grid, air)
    magnitude = np.abs((p - air.z0 * v) / (p + air.z0 * v))
    low, high = intervals.T
    errors = np.maximum(0, np.maximum(low - magnitude, magnitude - high))
    if not np.isfinite(errors).all():
        raise ValueError(f"{tag}: nonfinite reflection bound")
    rows = [
        f"Normal absorption | {len(grid)} points | Phase unknown | No fit",
        f"SHA-256 | {digest}",
        "Hz | Allowed magnitude | Saved magnitude | Lower bound on |ΔR|",
    ]
    for hz, (lo, hi), mag, error in zip(grid, intervals, magnitude, errors, strict=True):
        rows.append(f"{_hz(hz)} | [{lo:.9g}, {hi:.9g}] | {mag:.9g} | {error:.9g}")
    i = int(np.argmax(errors))
    rows.append(f"Saved model | Peak |ΔR| lower bound {float(errors[i])} at {_hz(grid[i])} Hz")
    if layers is not None:
        center, radius = reflection_disk(layers, grid, air=air)
        # Distances between the observed annulus and each disk of passive reflections.
        gap = np.maximum(low - np.abs(center), np.abs(center) - high) - radius
        gap = np.where(gap > ROUND_OFF, gap, 0.0)
        j = int(np.argmax(gap))
        where = f" at {_hz(grid[j])} Hz" if gap[j] else ""
        rows.append(
            f"Passive load after layer {len(layers)} | Independent at each frequency | "
            f"Peak |ΔR| lower bound {float(gap[j])}{where}"
        )
        if gap_range_m is not None:
            rows.append(shared_gap_report(layers, grid, gap_range_m, air=air, magnitude=intervals))
    return rows, float(errors[i])
