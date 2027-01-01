"""Compare a constant scattering fraction with paired random-incidence energy losses."""

import csv
from collections.abc import Iterator, Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path

from .library import _hz, _MaterialRecords

_MINIMUM = Fraction(1, 10)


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
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: expected a UTF-8 CSV") from exc
    reader = csv.reader(StringIO(text, newline=""), strict=True)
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


def _minimum_peak(energies: list[tuple[Fraction, Fraction]]) -> tuple[Fraction, Fraction]:
    """Minimize max |D - B s| over the profile range using the upper envelope."""
    # Each absolute error supplies two lines. Keep the higher parallel line.
    lines: dict[Fraction, Fraction] = {}
    for reflected, diffuse in energies:
        for slope, offset in ((-reflected, diffuse), (reflected, -diffuse)):
            lines[slope] = max(offset, lines.get(slope, offset))

    # In increasing slope order, a new line can replace only the end of
    # the envelope. Each entry starts where it first becomes the maximum.
    envelope: list[tuple[Fraction, Fraction, Fraction]] = []
    for slope, offset in sorted(lines.items()):
        start = _MINIMUM
        while envelope:
            left, old_slope, old_offset = envelope[-1]
            crossing = (old_offset - offset) / (slope - old_slope)
            if crossing > left:
                start = crossing
                break
            envelope.pop()
        envelope.append((start, slope, offset))

    # Every B is positive. The first increasing segment starts at the minimum.
    best = min(Fraction(1), next(start for start, slope, _ in envelope if slope > 0))
    return best, max(abs(d - b * best) for b, d in energies)


def scattering_report(
    profile: _MaterialRecords, tag: str, paths: Sequence[Path], max_specular_error: str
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
    lines = [
        f"{tag} | s {surface.scattering} | Random incidence | Limit {_show(budget)}",
        f"Scattering source | {key} | {source.kind} | Declared band {band}",
        f"Reference | {source.reference}",
        f"Conditions | {source.conditions}",
    ]
    low, high = _MINIMUM, Fraction(1)
    lower_at, upper_at = "profile minimum", "profile maximum"
    peak, peak_at = Fraction(-1), ""
    energies: list[tuple[Fraction, Fraction]] = []
    for index, path in enumerate(paths, 1):
        raw = path.read_bytes()
        if len(paths) > 1:
            lines.append(f"File {index} | {path}")
        lines.append(f"SHA-256 | {sha256(raw).hexdigest()}")
        lines.append("Hz | α | α_spec | Implied s | Specular energy error (profile − measured)")
        for hz, total, specular in _measurements(path, raw):
            where = f"{_hz(hz)} Hz"
            if bounds is not None and not bounds[0] <= hz <= bounds[1]:
                raise ValueError(f"{path}: {tag} scattering source {key!r}: {where} outside {band}")
            if len(paths) > 1:
                where += f" (file {index})"
            prefix = f"{_hz(hz)} | {_show(total)} | {_show(specular)}"
            reflected = 1 - total
            if not reflected:
                lines.append(f"{prefix} | unidentifiable | 0")
                continue

            # Scattering diverts a fraction of the energy remaining after absorption.
            diffuse = specular - total
            energies.append((reflected, diffuse))
            implied = diffuse / reflected
            error = diffuse - reflected * s
            note = " | below profile minimum" if implied < _MINIMUM else ""
            lines.append(f"{prefix} | {_show(implied)} | {_show(error)}{note}")
            if abs(error) > peak:
                peak, peak_at = abs(error), where
            lower, upper = (diffuse - budget) / reflected, (diffuse + budget) / reflected
            if lower > low:
                low, lower_at = lower, where
            if upper < high:
                high, upper_at = upper, where

    if not energies:
        source_paths = ", ".join(map(str, paths))
        raise ValueError(f"{source_paths}: no reflected energy to check scattering")
    best, minimum_peak = _minimum_peak(energies)
    lines.append(f"Best constant s {_show(best)} | Minimum peak error {_show(minimum_peak)}")
    if low > high:
        lines.append(
            f"No allowed constant s | lower {_show(low)} at {lower_at} "
            f"| upper {_show(high)} at {upper_at} | gap {_show(low - high)}"
        )
    else:
        limits = f" | lower at {lower_at} | upper at {upper_at}" if len(paths) > 1 else ""
        lines.append(f"Allowed constant s | [{_show(low)}, {_show(high)}]{limits}")
    lines.append(f"Peak error {_show(peak)} at {peak_at}")
    report = "\n".join(lines)
    if peak > budget:
        raise ValueError(f"{report} exceeds {_show(budget)} by {_show(peak - budget)}")
    return report
