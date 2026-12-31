"""Compare a constant scattering fraction with paired random-incidence energy losses."""

import csv
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path

from .library import MaterialProfile, _hz


def _fraction(text: str) -> Fraction:
    # Keep decimal budget ties exact. Reject extreme exponents before expanding
    # a decimal into a potentially very large integer denominator.
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("expected a decimal fraction") from exc
    if not value.is_finite() or not 0 <= value <= 1 or (value and not float(value)):
        raise ValueError(f"expected a finite fraction in [0, 1], got {text!r}")
    return Fraction(value)


def _show(value: Fraction) -> str:
    return str(Decimal(value.numerator) / value.denominator)


def _measurements(path: Path, raw: bytes) -> Iterator[tuple[float, Fraction, Fraction]]:
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    previous = 0.0
    try:
        for row in reader:
            frequency, alpha, loss = row
            hz = float(frequency)
            total, specular = _fraction(alpha), _fraction(loss)
            if not isfinite(hz) or hz <= previous:
                raise ValueError("expected strictly increasing finite positive frequencies")
            if specular < total:
                raise ValueError(f"specular loss below total absorption at {_hz(hz)} Hz")
            previous = hz
            yield hz, total, specular
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{path} line {reader.line_num}: expected Hz, α, α_spec ({exc})") from exc
    if not previous:
        raise ValueError(f"{path}: empty scattering measurement")


def scattering_report(
    profile: MaterialProfile, tag: str, path: Path, max_specular_error: str
) -> str:
    """Test the selected fraction and intersect all feasible bands without fitting impedance."""
    try:
        budget = _fraction(max_specular_error)
    except ValueError as exc:
        raise ValueError(f"--max-specular-error: {exc}") from exc
    surface = profile.surfaces[tag]
    s = Fraction(str(surface.scattering))
    key = surface.scattering_source
    source = profile.sources[key]
    bounds = source.frequency_range_hz
    band = "unknown (unchecked)" if bounds is None else f"[{_hz(bounds[0])}, {_hz(bounds[1])}] Hz"
    raw = path.read_bytes()
    lines = [
        f"{tag} | s {surface.scattering} | Random incidence | Limit {_show(budget)}",
        f"Scattering source | {key} | {source.kind} | Declared band {band}",
        f"Reference | {source.reference}",
        f"Conditions | {source.conditions}",
        f"SHA-256 | {sha256(raw).hexdigest()}",
        "Hz | α | α_spec | Implied s | Specular energy error (profile − measured)",
    ]
    minimum = Fraction(1, 10)
    low, high = minimum, Fraction(1)
    lower_at, upper_at = "profile minimum", "profile maximum"
    peak, peak_at = Fraction(-1), ""
    for hz, total, specular in _measurements(path, raw):
        where = f"{_hz(hz)} Hz"
        if bounds is not None and not bounds[0] <= hz <= bounds[1]:
            raise ValueError(f"{tag} scattering source {key!r}: {where} outside {band}")
        prefix = f"{_hz(hz)} | {_show(total)} | {_show(specular)}"
        reflected = 1 - total
        if not reflected:
            lines.append(f"{prefix} | unidentifiable | 0")
            continue

        # Scattering diverts a fraction of the energy remaining after absorption.
        diffuse = specular - total
        implied = diffuse / reflected
        error = diffuse - reflected * s
        note = " | below profile minimum" if implied < minimum else ""
        lines.append(f"{prefix} | {_show(implied)} | {_show(error)}{note}")
        if abs(error) > peak:
            peak, peak_at = abs(error), where
        lower, upper = (diffuse - budget) / reflected, (diffuse + budget) / reflected
        if lower > low:
            low, lower_at = lower, where
        if upper < high:
            high, upper_at = upper, where

    if peak < 0:
        raise ValueError(f"{path}: no reflected energy to check scattering")
    if low > high:
        lines.append(
            f"No allowed constant s | lower {_show(low)} at {lower_at} "
            f"| upper {_show(high)} at {upper_at} | gap {_show(low - high)}"
        )
    else:
        lines.append(f"Allowed constant s | [{_show(low)}, {_show(high)}]")
    lines.append(f"Peak error {_show(peak)} at {peak_at}")
    report = "\n".join(lines)
    if peak > budget:
        raise ValueError(f"{report} exceeds {_show(budget)} by {_show(peak - budget)}")
    return report
