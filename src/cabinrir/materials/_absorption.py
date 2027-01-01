"""Compare pointwise normal-incidence absorption intervals with a boundary or each other."""

import csv
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ._acquisitions import AcquisitionLog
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


def common_absorption_bound(
    paths: list[Path], log: AcquisitionLog | None = None
) -> tuple[list[str], float]:
    """Find the gap between the extreme reflection magnitude intervals on each row."""
    grid, first, digest = _read(paths[0])
    if log:
        log.check(1, digest)
    runs = [first]
    rows = [
        f"Normal absorption | {len(grid)} points | Phase unknown | No fit",
        f"Sweep 1 | {paths[0]} | SHA-256 {digest}",
    ]
    for i, path in enumerate(paths[1:], 2):
        frequencies, intervals, digest = _read(path)
        if log:
            log.check(i, digest)
        if frequencies != grid:
            raise ValueError(f"{path}: expected the same frequencies as the first sweep")
        if any(np.array_equal(run, intervals) for run in runs):
            raise ValueError(f"{path}: identical magnitude intervals cannot establish a repeat")
        runs.append(intervals)
        rows.append(f"Sweep {i} | {path} | SHA-256 {digest}")

    # A common magnitude within B of every interval requires max(lo) - min(hi) <= 2B.
    low, high = np.stack(runs).T  # each has shape (frequencies, sweeps)
    gaps = low.max(axis=1) - high.min(axis=1)
    k = int(np.argmax(gaps))
    if gaps[k] <= 0:
        rows.append("Magnitude intervals overlap at every frequency.")
        return rows, 0.0
    i, j = sorted((low[k].argmax() + 1, high[k].argmin() + 1))
    rows.append(f"Pair {i}-{j} | Peak magnitude gap {float(gaps[k])} at {_hz(grid[k])} Hz")
    return rows, float(gaps[k]) / 2


def absorption_bounds(
    profile: MaterialProfile,
    tag: str,
    path: Path,
    air: Air,
    layers: Layers | None,
    gap_range_m: tuple[float, float] | None,
    *,
    check_digest: Callable[[str], None] | None = None,
) -> tuple[list[str], float]:
    """Report the distance to each allowed reflection magnitude interval, never a phase."""
    grid, intervals, digest = _read(path)
    if check_digest:
        check_digest(digest)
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
