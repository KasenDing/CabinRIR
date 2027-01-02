"""Compare absorption intervals at individual frequencies or over sampled bands."""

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
from ._backing import ROUND_OFF, Layers, absorption_limits, reflection_disk, shared_gap_report
from .library import _hz, _MaterialRecords
from .models import Air


def _read_intervals(path: Path) -> tuple[list[float], list[tuple[Decimal, Decimal]], str]:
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
            intervals.append((low, high))
    except (ValueError, InvalidOperation, csv.Error) as exc:
        raise ValueError(
            f"{path} line {reader.line_num}: invalid absorption interval ({exc})"
        ) from exc
    if not grid:
        raise ValueError(f"{path}: no absorption intervals")
    return grid, intervals, sha256(raw).hexdigest()


def _read_magnitudes(path: Path) -> tuple[list[float], NDArray[np.float64], str]:
    grid, intervals, digest = _read_intervals(path)
    # Subtract before rounding to float to resolve small reflected powers near α = 1.
    power = [(float(1 - high), float(1 - low)) for low, high in intervals]
    return grid, np.sqrt(power), digest


def _separation(predicted: tuple[float, float], low: float, high: float) -> float:
    """Signed distance from a measured interval to a sampled absorption range."""
    lower, upper = predicted
    if lower > high:
        return lower - high
    if upper < low:
        return upper - low
    return 0.0


def _area_limit(predicted: tuple[float, float], observed: tuple[Decimal, Decimal]) -> float:
    """Largest patch share compatible with the band if the remainder can absorb 0 to 1."""
    lower, upper = predicted
    low, high = observed
    # For area fraction p the mixture spans [p * lower, 1 - p * (1 - upper)].
    if lower > float(high):
        return float(high) / lower
    if upper < float(low):
        return float(1 - low) / (1 - upper)
    return 1.0


def _area_summary(label: str, limits: list[tuple[float, float]]) -> str:
    fraction, center = min(limits)
    where = f"at {_hz(center)} Hz" if fraction < 1 else "(no restriction)"
    return f"{label} area fraction ≤ {fraction:.9g} {where}"


def _minimum_angle_limit(
    profile: _MaterialRecords,
    tag: str,
    grid: NDArray[np.float64],
    air: Air,
    low: float,
    high: float,
) -> str:
    """Smallest limit in hundredths of a degree for an attainable interval."""
    # The range over [0, limit] can only widen, even if absorption peaks
    # before grazing. Keep the upper end of the bracket feasible.
    steps_per_degree = 100
    left, right = -1, 90 * steps_per_degree
    while right - left > 1:
        mid = (left + right) // 2
        bounds = profile.absorption_range(tag, grid, air=air, max_angle_deg=mid / steps_per_degree)
        if bounds[:, 0].min() <= high and bounds[:, 1].max() >= low:
            right = mid
        else:
            left = mid
    return f"{right / steps_per_degree:.2f}"


def band_report(
    profile: _MaterialRecords,
    tag: str,
    air: Air,
    layers: Layers | None,
    band: tuple[str, str],
    frequencies: list[float] | None,
    path: Path | None,
    check_digest: Callable[[str], None] | None,
) -> list[str]:
    """Keep band measurements in absorption units even at normal incidence."""
    width, incidence = band
    rows = [f"Ideal {width} | {incidence} | Log-spaced samples, no band averaging"]
    local_range = incidence == "local-range"
    center_label = "Normal center α" if local_range else "Center α"
    header = f"Center Hz | Low Hz | High Hz | Samples | {center_label} | Sampled min | Sampled max"
    if local_range:
        if layers is not None:
            raise ValueError("local-range checks the saved surface only, omit --fixed-layers")
        rows.append(
            "Local reaction | All angles from normal to grazing | Nonnegative power weights"
        )
    if layers is not None:
        rows.append(
            f"Passive load after layer {len(layers)} | Independent at each frequency and angle"
        )
        header += " | Passive min | Passive max"
    observed = None
    if path is not None:
        frequencies, observed, digest = _read_intervals(path)
        if check_digest:
            check_digest(digest)
        rows.append(f"SHA-256 | {digest}")
        rows.append("Sampled α gap | Positive above measurement, negative below, zero overlaps")
        header += " | Measured α | Saved gap"
        if local_range:
            rows.append("Angle limit | First 0.01° step from normal allowing interval overlap")
            header += " | Minimum angle limit (deg)"
        if layers is not None:
            header += " | Passive gap"
    table = [header]
    saved_limits: list[tuple[float, float]] = []
    facing_limits: list[tuple[float, float]] = []
    for i, center in enumerate(frequencies or []):
        grid, alpha = profile.sample_absorption_band(
            tag, center, width=width, incidence="normal" if local_range else incidence, air=air
        )
        if local_range:
            bounds = profile.absorption_range(tag, grid, air=air)
            saved = (float(bounds[:, 0].min()), float(bounds[:, 1].max()))
        else:
            saved = (float(alpha.min()), float(alpha.max()))
        row = (
            f"{_hz(center)} | {_hz(grid[0])} | {_hz(grid[-1])} | {len(grid)} | "
            f"{alpha[len(grid) // 2]:.9g} | {saved[0]:.9g} | {saved[1]:.9g}"
        )
        passive = None
        if layers is not None:
            try:
                limits = absorption_limits(layers, grid, air=air, incidence=incidence)
            except (ArithmeticError, ValueError) as exc:
                raise ValueError(f"{tag} backing at {_hz(center)} Hz ({exc})") from exc
            passive = (float(limits[:, 0].min()), float(limits[:, 1].max()))
            row += f" | {passive[0]:.9g} | {passive[1]:.9g}"
        if observed is not None:
            low, high = map(float, observed[i])
            gap = _separation(saved, low, high)
            row += f" | [{low:.9g}, {high:.9g}] | {gap:.9g}"
            if local_range:
                limit = (
                    "unreachable"
                    if gap != 0
                    else _minimum_angle_limit(profile, tag, grid, air, low, high)
                )
                row += f" | {limit}"
            if passive is not None:
                row += f" | {_separation(passive, low, high):.9g}"
            if incidence in ("diffuse", "extended-diffuse"):
                saved_limits.append((_area_limit(saved, observed[i]), center))
                if passive is not None:
                    facing_limits.append((_area_limit(passive, observed[i]), center))
        table.append(row)
    if saved_limits:
        rows.append("Equal diffuse flux | Independent patches | Remainder α in [0, 1] per band")
        rows.append(_area_summary("Saved", saved_limits))
        if facing_limits:
            rows.append(_area_summary("Fixed-layer", facing_limits))
    return rows + table


def common_absorption_bound(
    paths: list[Path], log: AcquisitionLog | None = None
) -> tuple[list[str], float]:
    """Find the gap between the extreme reflection magnitude intervals on each row."""
    grid, first, digest = _read_magnitudes(paths[0])
    if log:
        log.check(1, digest)
    runs = [first]
    rows = [
        f"Normal absorption | {len(grid)} points | Phase unknown | No fit",
        f"Sweep 1 | {paths[0]} | SHA-256 {digest}",
    ]
    for i, path in enumerate(paths[1:], 2):
        frequencies, intervals, digest = _read_magnitudes(path)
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
    profile: _MaterialRecords,
    tag: str,
    path: Path,
    air: Air,
    layers: Layers | None,
    gap_range_m: tuple[float, float] | None,
    *,
    check_digest: Callable[[str], None] | None = None,
) -> tuple[list[str], float]:
    """Report the distance to each allowed reflection magnitude interval, never a phase."""
    grid, intervals, digest = _read_magnitudes(path)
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
