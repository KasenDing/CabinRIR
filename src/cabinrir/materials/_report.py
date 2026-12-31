"""Normal-incidence CLI reports for a selected surface, before ray scattering."""

import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .library import MaterialProfile, _hz, _model_kind
from .models import Air, PassiveImpedance, _positive


def sweep_units(air: Air, normalized: bool) -> str:
    """Record the interpretation of all input columns, including any repeat."""
    if normalized:
        return f"CSV input Z/Z0, scaled by Z0 = {air.z0} Pa·s/m."
    return "CSV input Z in Pa·s/m."


def read_sweep(
    path: Path, *, normalized_by: Air | None = None
) -> tuple[list[float], NDArray[np.complex128], str]:
    """Fingerprint the original bytes and return dimensional complex impedance."""
    scale = 1.0 if normalized_by is None else _positive("air.z0", normalized_by.z0)
    raw = path.read_bytes()
    frequencies: list[float] = []
    values: list[complex] = []
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    try:
        for row in reader:
            hz, resistance, reactance = map(float, row)
            resistance *= scale
            reactance *= scale
            if not np.isfinite([hz, resistance, reactance]).all() or resistance <= 0:
                raise ValueError("expected finite values and positive resistance")
            if hz <= 0 or (frequencies and hz <= frequencies[-1]):
                raise ValueError("expected strictly increasing positive frequencies")
            frequencies.append(hz)
            values.append(complex(resistance, reactance))
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{path} line {reader.line_num}: expected Hz, Re Z, Im Z ({exc})") from exc
    if not frequencies:
        raise ValueError(f"{path}: empty impedance sweep")
    return frequencies, np.asarray(values), sha256(raw).hexdigest()


def repeat_report(
    path: Path,
    grid: list[float],
    first: NDArray[np.complex128],
    model: PassiveImpedance,
    air: Air,
    budget: float,
    *,
    normalized: bool = False,
) -> str:
    """Check the frozen fit against every row of a second run at the same mounting."""
    frequencies, repeat, digest = read_sweep(path, normalized_by=air if normalized else None)
    if frequencies != grid:
        raise ValueError(f"{path}: the repeat must use the same frequencies as the first sweep")
    if np.array_equal(first, repeat):
        raise ValueError(f"{path}: identical impedance values cannot establish a repeat")

    def reflection(z: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return (z - air.z0) / (z + air.z0)

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            reference = reflection(repeat)
            errors = np.abs(reflection(model.surface_impedance(grid)) - reference)
            spread = np.abs(reflection(first) - reference)
    except ArithmeticError as exc:
        raise ValueError(f"{path}: repeat comparison failed ({exc})") from exc
    if not np.isfinite(errors).all() or not np.isfinite(spread).all():
        raise ValueError(f"{path}: nonfinite repeat comparison")
    i, j = int(np.argmax(errors)), int(np.argmax(spread))
    peak = f"{float(errors[i])} at {_hz(grid[i])} Hz"
    between = f"Between sweeps peak |ΔR| {float(spread[j])} at {_hz(grid[j])} Hz."
    if errors[i] > budget:
        raise ValueError(f"{path}: repeat reflection error {peak} exceeds {budget:g}. {between}")
    return f"Repeat CSV SHA-256 {digest}. Repeat model peak |ΔR| {peak}. {between}"


def _errors(
    grid: list[float], z: NDArray[np.complex128], measured: NDArray[np.complex128], z0: float
) -> list[str]:
    """Equally weighted pointwise errors. A tie reports the first frequency."""
    rows = ["Metric | RMS | Peak | Peak Hz"]
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        r = (z - z0) / (z + z0)
        ref = (measured - z0) / (measured + z0)
        for label, errors in (
            ("abs(ΔZ) (Pa·s/m)", np.abs(z - measured)),
            ("abs(ΔR)", np.abs(r - ref)),
            ("abs(Δ(1-|R|²))", np.abs(np.abs(r) ** 2 - np.abs(ref) ** 2)),
        ):
            if not np.isfinite(errors).all():
                raise ValueError("nonfinite impedance comparison")
            i = int(np.argmax(errors))
            peak = errors[i]
            # Scale before squaring to avoid overflow for large dimensional values.
            rms = peak * np.sqrt(np.mean((errors / peak) ** 2)) if peak else 0.0
            rows.append(f"{label} | {rms:.9g} | {peak:.9g} | {_hz(grid[i])}")
    return rows


def response_report(
    profile: MaterialProfile,
    tag: str,
    air: Air,
    frequencies: list[float] | None,
    sweep: Path | None,
    *,
    normalized: bool = False,
) -> str:
    """Validate the full selected grid before returning any output."""
    z0 = _positive("air.z0", air.z0)
    surface = profile.surfaces[tag]
    rows = [
        f"{tag} | {_model_kind(surface.model)} | Normal incidence before scattering | exp(+jωt)",
        f"Air | {air.rho0:g} kg/m³ | {air.c0:g} m/s | Z0 = {z0:g} Pa·s/m",
    ]
    for role, key in (("Model", surface.model_source), ("Backing", surface.backing_source)):
        if key is None:
            continue
        source = profile.sources[key]
        band = "unknown (unchecked)"
        if source.frequency_range_hz is not None:
            low, high = source.frequency_range_hz
            band = f"[{_hz(low)}, {_hz(high)}] Hz"
        rows.extend(
            [
                f"{role} source | {key} | {source.kind} | Declared band {band}",
                f"Reference | {source.reference}",
                f"Conditions | {source.conditions}",
            ]
        )

    if sweep is not None:
        grid, measured, digest = read_sweep(sweep, normalized_by=air if normalized else None)
        rows.extend(
            [
                f"Sweep | {len(grid)} points | [{_hz(grid[0])}, {_hz(grid[-1])}] Hz | No fit",
                sweep_units(air, normalized),
                f"SHA-256 | {digest}",
            ]
        )
    else:
        grid = frequencies or []
        rows.append("Hz | Re Z (Pa·s/m) | Im Z (Pa·s/m) | Re R | Im R | α")
    profile.check_source_bands(tag, grid, include_scattering=False)
    predicted = np.empty(len(grid), dtype=np.complex128)
    for i, hz in enumerate(grid):
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                z = surface.model.surface_impedance([hz], air=air)[0]
                predicted[i] = z
                if sweep is None:
                    r = (z - z0) / (z + z0)
                    alpha = surface.model.absorption([hz], air=air)[0]
                    rows.append(
                        f"{_hz(hz)} | {z.real:.9g} | {z.imag:.9g} | {r.real:.9g} | {r.imag:.9g} | {alpha:.9g}"
                    )
        except (ArithmeticError, ValueError) as exc:
            raise ValueError(f"{tag} model at {_hz(hz)} Hz ({exc})") from exc
    if sweep is not None:
        try:
            rows.extend(_errors(grid, predicted, measured, z0))
        except ArithmeticError as exc:
            raise ValueError(f"{tag} impedance comparison failed ({exc})") from exc
    return "\n".join(rows)
