"""CLI reports for normal-incidence sweeps and local reflection before ray scattering."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from math import cos, hypot, isfinite, sin
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ._absorption import absorption_bounds, band_report, common_absorption_bound
from ._acquisitions import AcquisitionLog
from ._backing import ROUND_OFF, Layers, disk_errors, reflection_disk, shared_gap_report
from ._measurements import (
    PROBE_COLUMNS,
    RATIO_RTOL,
    ProbeReference,
    pressure_velocity,
    read_complex_csv,
)
from ._reflection import (
    covering_radius,
    oblique_radius,
    plane_errors,
    reflection_errors,
    shared_plane_bounds,
)
from .library import Boundary, Facing, MaterialProfile, _hz, _MaterialRecords, _model_kind
from .models import (
    Air,
    MikiModel,
    PassiveImpedance,
    PorousLayer,
    PorousStack,
    ResistiveFacing,
    ResistiveSheet,
    _positive,
)


@dataclass(frozen=True)
class _Band:
    low: float
    high: float
    closed: bool = True


def _model_bands(model: Boundary) -> list[_Band]:
    body = model.backing if isinstance(model, Facing) else model
    layers = body.layers if isinstance(body, PorousStack) else (body,)
    bands = [
        _Band(*layer.open_band_hz, closed=False) for layer in layers if isinstance(layer, MikiModel)
    ]
    load = body.termination if isinstance(body, PorousStack) else body
    if isinstance(load, PassiveImpedance):
        bands.append(_Band(*load.frequency_range_hz))
    return bands


def _overlap(bands: list[_Band]) -> str:
    """Intersect stated limits only. Any open constraint wins a tie."""
    if not bands:
        return "unspecified"
    low = max(b.low for b in bands)
    high = min(b.high for b in bands)
    left = all(b.closed for b in bands if b.low == low)
    right = all(b.closed for b in bands if b.high == high)
    if low > high or (low == high and not (left and right)):
        return "none"
    return f"{'[' if left else '('}{_hz(low)}, {_hz(high)}{']' if right else ')'}"


def frequency_limits_report(profile: MaterialProfile) -> str:
    """Show model and source restrictions without evaluating a frequency grid."""
    rows = ["Surface | Model limits (Hz) | With declared sources (Hz)"]
    models: list[_Band] = []
    sources: list[_Band] = []
    for tag, surface in sorted(profile.surfaces.items()):
        limits = _model_bands(surface.model)
        declared = [
            _Band(*band)
            for key in surface.source_ids()
            if (band := profile.sources[key].frequency_range_hz) is not None
        ]
        rows.append(f"{tag} | {_overlap(limits)} | {_overlap(limits + declared)}")
        models.extend(limits)
        sources.extend(declared)
    rows.append(f"All surfaces | {_overlap(models)} | {_overlap(models + sources)}")
    rows.append("Parentheses exclude endpoints. Brackets include them. 'none' means no overlap.")
    return "\n".join(rows)


def _tube_impedance(air: Air, hz: float, spacing: float, h: complex) -> complex:
    """Return near-plane p/u from calibrated p_near/p_far in a lossless tube."""
    fraction = hz * spacing / air.c0
    eps = np.finfo(float).eps
    # Allow for decimal inputs rounding into the open band at either end.
    if not 0.05 * (1 + 4 * eps) < fraction < 0.4 * (1 - 4 * eps):
        raise ValueError("tube spacing requires 0.05 < f*spacing/c0 < 0.4")
    if not isfinite(h.real) or not isfinite(h.imag):
        raise ValueError("expected a finite complex tube transfer")
    # p_far = p_near cos(ks) + j Z0 u_near sin(ks). In this band
    # sin(ks) > 0, so -Im H must resolve positive power into the load.
    # Reject roundoff at pressure nodes and purely reactive boundaries.
    if -h.imag <= 16 * eps * (1 + h.real * h.real + h.imag * h.imag):
        raise ValueError("tube transfer does not resolve positive resistance")
    ks = 2 * np.pi * fraction
    return air.z0 * (1j * sin(ks) * h / (1 - cos(ks) * h))


@dataclass(frozen=True, eq=False)
class _Sweep:
    grid: list[float]
    impedance: NDArray[np.complex128]
    digest: str
    ratio: NDArray[np.complex128] | None

    def duplicates(self, other: "_Sweep") -> bool:
        if self.ratio is None or other.ratio is None:
            return np.array_equal(self.impedance, other.impedance)
        # A common gain preserves p/u or p_near/p_far. Propagating to a
        # highly reflecting face can amplify roundoff in that ratio.
        return np.allclose(self.ratio, other.ratio, rtol=RATIO_RTOL, atol=0) or np.allclose(
            self.impedance, other.impedance, rtol=RATIO_RTOL, atol=0
        )


@dataclass(frozen=True)
class SweepReference:
    """One measurement convention shared by the primary sweep and any repeat."""

    air: Air
    sweep_format: Literal["normalized", "reflection", "pressure-velocity", "tube-transfer"] | None
    front_air_m: float = 0.0
    tube_spacing_m: float | None = None
    probe: ProbeReference | None = None

    def __post_init__(self) -> None:
        if self.sweep_format == "tube-transfer":
            if self.tube_spacing_m is None:
                raise ValueError("tube transfer requires microphone spacing")
            _positive("--tube-transfer-m spacing", self.tube_spacing_m)
            _positive("--tube-transfer-m near distance", self.front_air_m, allow_zero=True)
        else:
            if self.sweep_format not in (None, "normalized", "reflection", "pressure-velocity"):
                raise ValueError("unknown sweep format")
            if self.tube_spacing_m is not None:
                raise ValueError("microphone spacing requires a tube transfer")
            _positive("--front-air-m", self.front_air_m, allow_zero=True)
        _positive("air.z0", self.air.z0)

    def air_description(self) -> str:
        air = self.air
        text = f"{air.rho0} kg/m³ | {air.c0} m/s"
        if air != Air(rho0=air.rho0, c0=air.c0):
            text += f" | viscosity {air.viscosity} Pa·s | Prandtl {air.prandtl} | gamma {air.gamma}"
        return text

    def describe(self) -> str:
        units = "CSV input Z in Pa·s/m."
        if self.sweep_format == "normalized":
            units = f"CSV input Z/Z0, scaled by Z0 = {self.air.z0} Pa·s/m."
        elif self.sweep_format == "reflection":
            units = f"CSV input complex pressure reflection R, Z0 = {self.air.z0} Pa·s/m."
        elif self.sweep_format == "pressure-velocity":
            units = (
                "CSV input complex pressure p (Pa) and normal particle velocity u (m/s) "
                "into the material. Z = p/u in Pa·s/m."
            )
        elif self.sweep_format == "tube-transfer":
            units = (
                f"CSV input calibrated tube transfer H = p_near/p_far, "
                f"spacing {self.tube_spacing_m} m, near microphone {self.front_air_m} m "
                "from the specimen."
            )
        if self.front_air_m:
            units += f" Removed {self.front_air_m} m of lossless air in front of the specimen."
        return units

    def parse_row(self, row: list[str]) -> tuple[float, complex]:
        """Read the tube pressure ratio or specific impedance at the reported plane."""
        if self.sweep_format == "pressure-velocity":
            hz, pressure, velocity = pressure_velocity(row)
            pr, pi = pressure.real, pressure.imag
            ur, ui = velocity.real, velocity.imag
            # A purely reactive pair can round to a small positive resistance
            # in complex division. Check active power separately, scaling both
            # channels to avoid overflow or underflow in the products.
            p_scale, u_scale = max(abs(pr), abs(pi)), max(abs(ur), abs(ui))
            if (
                not p_scale
                or (pr / p_scale) * (ur / u_scale) + (pi / p_scale) * (ui / u_scale) <= 0
            ):
                raise ValueError("expected positive resistance from pressure and velocity")
            return hz, pressure / velocity

        hz, real, imag = map(float, row)
        value = complex(real, imag)
        if self.tube_spacing_m is not None:
            return hz, value
        if self.sweep_format == "reflection":
            if not hypot(real, imag) < 1:
                raise ValueError("expected finite pressure reflection with |R| < 1")
            value = (1 + value) / (1 - value)
        return hz, value * self.air.z0 if self.sweep_format else value

    def read(self, path: Path) -> tuple[list[float], NDArray[np.complex128], str]:
        """Return dimensional face impedance while fingerprinting the original bytes."""
        run = self.read_sweep(path)
        return run.grid, run.impedance, run.digest

    def read_sweep(self, path: Path) -> _Sweep:
        """Keep the observed channel ratios as well as the face impedance for repeat checks."""
        columns = {
            "reflection": "Hz, Re R, Im R",
            "pressure-velocity": PROBE_COLUMNS,
            "tube-transfer": "Hz, Re H, Im H",
        }.get(self.sweep_format, "Hz, Re Z, Im Z")
        transfers: list[complex] = []

        def impedance(row: list[str]) -> tuple[float, complex]:
            hz, z = self.parse_row(row)
            if self.tube_spacing_m is not None:
                transfers.append(z)
                z = _tube_impedance(self.air, hz, self.tube_spacing_m, z)
            if not isfinite(z.real) or not isfinite(z.imag) or z.real <= 0:
                raise ValueError("expected finite values and positive resistance")
            return hz, z

        frequencies, z, digest = read_complex_csv(path, columns, impedance)
        if self.probe is not None:
            self.probe.check_sweep(frequencies, z)
        ratio = z if self.sweep_format == "pressure-velocity" else None
        if transfers:
            ratio = np.asarray(transfers)
        face = self._face_impedance(path, frequencies, z)
        return _Sweep(frequencies, face, digest, ratio)

    def _face_impedance(
        self, path: Path, frequencies: list[float], z: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        z0 = self.air.z0
        if self.front_air_m:
            # Propagate pressure and axial velocity toward the sample, exp(+jωt).
            # Using sine and cosine keeps quarter wavelengths regular.
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    kd = 2 * np.pi * np.asarray(frequencies) * self.front_air_m / self.air.c0
                    c, js = np.cos(kd), 1j * np.sin(kd)
                    # R = 0 at every plane. Preserve the exact resistor so
                    # roundoff cannot create a spurious frequency dependence.
                    matched = z == z0
                    z = (z * c - z0 * js) / (c - z / z0 * js)
                    z[matched] = z0
            except ArithmeticError as exc:
                raise ValueError(f"{path}: front air correction failed ({exc})") from exc
            if not np.all(np.isfinite(z) & (z.real > 0)):
                raise ValueError(f"{path}: expected finite face impedance and positive resistance")
        return z


def _read_repeat(
    path: Path, seen: list[_Sweep], plane: SweepReference, log: AcquisitionLog | None, number: int
) -> _Sweep:
    repeat = plane.read_sweep(path)
    # An input in the wrong slot must not count against a later valid repeat.
    if log:
        log.check(number, repeat.digest)
    if repeat.grid != seen[0].grid:
        raise ValueError(f"{path}: the repeat must use the same frequencies as the first sweep")
    if any(previous.duplicates(repeat) for previous in seen):
        raise ValueError(f"{path}: identical impedance values cannot establish a repeat")
    seen.append(repeat)
    return repeat


def _peak(
    grid: list[float],
    reference: NDArray[np.complex128],
    candidate: NDArray[np.complex128],
    z0: float,
    all_angles: bool,
) -> tuple[float, str]:
    errors, cosines = reflection_errors(reference, candidate, z0, all_angles=all_angles)
    return _describe_peak(grid, errors, cosines if all_angles else None)


def _describe_peak(
    grid: list[float], errors: NDArray[np.float64], cosines: NDArray[np.float64] | None = None
) -> tuple[float, str]:
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite reflection comparison")
    i = int(np.argmax(errors))
    value = float(errors[i])
    text = f"{value} at {_hz(grid[i])} Hz"
    if cosines is not None:
        text += f", cos(theta)={cosines[i]:.9g}"
    return value, text


def sweep_report(
    paths: list[Path],
    plane: SweepReference | None,
    budget: float | None,
    *,
    all_angles: bool,
    log: AcquisitionLog | None = None,
    relative_plane_m: float | None = None,
) -> str:
    """Bound the common peak error. A missing complex reference selects absorption intervals."""
    if len(paths) < 2:
        raise ValueError("expected at least two sweeps")
    if budget is not None:
        budget = _positive("--max-reflection-error", budget)
    # Avoid ruling out equality due to roundoff in unit-scale pressure ratios.
    limit = float("inf") if budget is None else budget + 16 * np.finfo(float).eps
    if relative_plane_m is not None:
        if plane is None:
            raise ValueError("--absorption cannot be combined with --relative-plane-m")
        if all_angles:
            raise ValueError("--relative-plane-m cannot be used with --all-angles")
        relative_plane_m = _positive("--relative-plane-m", relative_plane_m, allow_zero=True)
    if plane is None:
        if all_angles:
            raise ValueError("--absorption cannot be combined with --all-angles")
        rows, bound = common_absorption_bound(paths, log)
    else:
        rows, bound = _complex_sweep_bound(paths, plane, limit, all_angles, log, relative_plane_m)
    if log:
        rows.insert(0, log.description)
    rows.append(f"Common peak |ΔR| lower bound {bound}.")
    if budget is not None:
        if bound > limit:
            scope = " at nominal planes" if relative_plane_m else ""
            message = f"No common response can meet the limit {budget}{scope}."
            raise ValueError("\n".join([*rows, message]))
        rows.append(f"Limit {budget} not ruled out. A common fit still needs verification.")
    return "\n".join(rows)


def _complex_sweep_bound(
    paths: list[Path],
    plane: SweepReference,
    limit: float,
    all_angles: bool,
    log: AcquisitionLog | None,
    relative_plane_m: float | None,
) -> tuple[list[str], float]:
    first = plane.read_sweep(paths[0])
    if log:
        log.check(1, first.digest)
    grid = first.grid
    runs = [first]
    scope = "All angles assuming local reaction" if all_angles else "Normal incidence"
    rows = [
        f"{scope} | {len(grid)} points | exp(+jωt) | Air {plane.air.rho0} kg/m³, {plane.air.c0} m/s",
        plane.describe(),
        f"Sweep 1 | {paths[0]} | SHA-256 {first.digest}",
    ]
    for i, path in enumerate(paths[1:], 2):
        repeat = _read_repeat(path, runs, plane, log, i)
        rows.append(f"Sweep {i} | {path} | SHA-256 {repeat.digest}")

    if relative_plane_m:
        rows.append(
            f"Relative plane ±{relative_plane_m} m | Shift the second sweep of each pair. "
            "The common bound and limit use nominal planes."
        )
    bound = 0.0
    for (i, a), (j, b) in combinations(enumerate(runs, 1), 2):
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                error, peak = _peak(grid, a.impedance, b.impedance, plane.air.z0, all_angles)
                conflict = " | incompatible" if error / 2 > limit else ""
                rows.append(f"Pair {i}-{j} | Peak |ΔR| {peak}{conflict}")
                if relative_plane_m:
                    # One displacement per pair. Independently chosen shifts need
                    # not describe consistent positions for three or more runs.
                    rows.append(_relative_plane_report(a, b, plane.air, relative_plane_m))
        except ArithmeticError as exc:
            raise ValueError(f"pair {i}-{j}: reflection comparison failed ({exc})") from exc
        # A common prediction within B of both readings implies |Ra - Rb| <= 2B.
        bound = max(bound, error / 2)

    # A minimum enclosing disk is supported by a diameter or three points.
    if len(runs) >= 3:
        z0 = plane.air.z0
        reflections = [(run.impedance - z0) / (run.impedance + z0) for run in runs]
        admittances = [z0 / run.impedance for run in runs] if all_angles else []
        triple = ""
        for i, j, k in combinations(range(len(runs)), 3):
            radii = covering_radius(reflections[i], reflections[j], reflections[k])
            index = int(np.argmax(radii))
            scope, angle = "Normal incidence", ""
            if all_angles:
                oblique, cosines = oblique_radius(admittances[i], admittances[j], admittances[k])
                peak = int(np.argmax(oblique))
                if oblique[peak] > radii[index]:
                    radii, index = oblique, peak
                    scope, angle = "Local reaction", f", cos(theta)={cosines[index]:.9g}"
            if radii[index] > bound:
                bound = float(radii[index])
                triple = (
                    f"{scope} | Sweeps {i + 1}-{j + 1}-{k + 1} | "
                    f"Covering radius {bound} at {_hz(grid[index])} Hz{angle}"
                )
        if triple:
            rows.append(triple)
    return rows, bound


def plane_tolerance(value: float | None, *, all_angles: bool) -> float:
    if value is None:
        return 0.0
    tolerance = _positive("--plane-tolerance-m", value, allow_zero=True)
    if all_angles:
        raise ValueError("--plane-tolerance-m cannot be used with --all-angles")
    return tolerance


def _plane_phase(grid: list[float], air: Air, tolerance: float) -> NDArray[np.float64]:
    return 4 * np.pi * np.asarray(grid) * tolerance / air.c0


def _plane_inputs(
    grid: list[float],
    moving: NDArray[np.complex128],
    fixed: NDArray[np.complex128],
    air: Air,
    tolerance: float,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.float64]]:
    """Return both face reflections and the maximum round-trip phase change."""
    phase = _plane_phase(grid, air, tolerance)
    a = (moving - air.z0) / (moving + air.z0)
    b = (fixed - air.z0) / (fixed + air.z0)
    return a, b, phase


def _relative_plane_report(first: _Sweep, second: _Sweep, air: Air, distance: float) -> str:
    """Shift only the second sweep. A common shift preserves the normal distance."""
    args = _plane_inputs(first.grid, second.impedance, first.impedance, air, distance)
    lower, tested, fraction = shared_plane_bounds(*args)
    _, worst = _describe_peak(first.grid, plane_errors(*args) / 2)
    return (
        f"  Best half-distance in [{lower / 2}, {tested / 2}] "
        f"| Tested shift {fraction * distance} m | Worst half-distance {worst}"
    )


def _plane_report(
    grid: list[float],
    measured: NDArray[np.complex128],
    predicted: NDArray[np.complex128],
    air: Air,
    tolerance: float,
    *,
    show_best: bool = False,
) -> tuple[float, str]:
    args = _plane_inputs(grid, measured, predicted, air, tolerance)
    error, peak = _describe_peak(grid, plane_errors(*args))
    text = f"Plane tolerance ±{tolerance} m | Worst peak |ΔR| {peak}"
    if show_best:
        lower, tested, fraction = shared_plane_bounds(*args)
        text += (
            f"\nOne shared shift | Peak |ΔR| lower bound {lower} "
            f"| At {fraction * tolerance} m | Peak |ΔR| {tested}"
        )
    return error, text


def fit_check_report(
    paths: list[Path],
    first: _Sweep,
    model: PassiveImpedance,
    plane: SweepReference,
    budget: float,
    *,
    all_angles: bool = False,
    tolerance: float = 0.0,
    log: AcquisitionLog | None = None,
) -> str:
    """Check the frozen fit against the primary plane uncertainty and every repeat."""
    seen = [first]
    grid = first.grid
    reports, diagnostics = [], []

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            predicted = model.surface_impedance(grid)
            if tolerance:
                error, text = _plane_report(grid, first.impedance, predicted, plane.air, tolerance)
                result = f"Primary | {text}"
                if error <= budget:
                    reports.append(result)
                    diagnostics.append(f"{result} passed.")
                else:
                    diagnostics.append(f"{result} exceeds {budget}.")
    except ArithmeticError as exc:
        raise ValueError(f"primary reflection calculation failed ({exc})") from exc

    def compare(number: int, path: Path) -> tuple[bool, str]:
        run = _read_repeat(path, seen, plane, log, number)
        repeat = run.impedance
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                error, model_peak = _peak(grid, repeat, predicted, plane.air.z0, all_angles)
                _, spread = _peak(grid, repeat, first.impedance, plane.air.z0, all_angles)
                if tolerance:
                    error, text = _plane_report(grid, repeat, predicted, plane.air, tolerance)
        except ArithmeticError as exc:
            raise ValueError(f"{path}: repeat comparison failed ({exc})") from exc
        between = f"Between sweeps peak |ΔR| {spread}."
        fingerprint = f"Repeat CSV SHA-256 {run.digest}."
        if not tolerance and error > budget:
            return (
                False,
                f"repeat reflection error {model_peak} exceeds {budget}. {between} {fingerprint}",
            )
        report = f"{fingerprint} Repeat model peak |ΔR| {model_peak}. {between}"
        if tolerance:
            report += f" {text}"
            if error > budget:
                return False, f"{report} exceeds {budget}."
        return True, report

    # Keep local file names in failure diagnostics only, never in the saved profile.
    for number, path in enumerate(paths, 2):
        try:
            passed, report = compare(number, path)
        except (OSError, ValueError) as exc:
            detail = str(exc)
            if not detail.startswith((f"{path}:", f"{path} line ")):
                detail = f"{path}: {detail}"
            diagnostics.append(f"Invalid repeat: {detail}")
            continue
        if passed:
            reports.append(report)
            report = f"passed. {report}"
        diagnostics.append(f"{path}: {report}")
    if len(reports) != len(diagnostics):
        raise ValueError("\n".join(diagnostics))
    return "\n".join(reports)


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


def _required_facing(
    model: Facing, grid: list[float], measured: NDArray[np.complex128], air: Air
) -> list[str]:
    """Subtract the fixed load at the contact plane, independently of the proposed sheet."""
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        required = measured - model.backing.surface_impedance(grid, air=air)
    if not np.isfinite(required).all():
        raise ValueError("nonfinite required facing impedance")
    rows = ["Required facing Z = measured Z − backing Z | Minimum (Pa·s/m) | Hz"]
    for part, values in (("Resistance", required.real), ("Reactance", required.imag)):
        i = int(np.argmin(values))
        rows.append(f"{part} | {values[i]:.9g} | {_hz(grid[i])}")
    return rows


def _fixed_layers(model: Boundary, count: int) -> Layers:
    """Keep the first count layers in incident order."""
    layers: Layers = ()
    if isinstance(model, ResistiveFacing):
        # The exposed screen has the same pressure jump as an internal one.
        layers = (ResistiveSheet(model.specific_resistance),)
        body = model.backing
    else:
        body = model
    if isinstance(body, PorousStack):
        layers += body.layers
    elif isinstance(body, PorousLayer):
        layers += (body,)
    elif not layers:
        raise ValueError("--fixed-layers requires a porous layer, porous stack or resistive facing")
    if not 1 <= count <= len(layers):
        raise ValueError(
            f"--fixed-layers must be positive and at most {len(layers)} for this model"
        )
    return layers[:count]


def _backing_report(
    layers: Layers,
    grid: list[float],
    measured: NDArray[np.complex128],
    air: Air,
    gap_range_m: tuple[float, float] | None,
    plane_tolerance_m: float,
) -> list[str]:
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        target = (measured - air.z0) / (measured + air.z0)
        center, radius = reflection_disk(layers, grid, air=air)
        magnitude, pressure, gap = disk_errors(center, radius, target)
    rows = [
        f"Passive load after layer {len(layers)} | Independent at each frequency | "
        f"Errors ≤ {ROUND_OFF:g} counted as zero",
        "Reflection error floor | Outside | RMS | Peak | Peak Hz",
    ]
    for name, errors in (
        ("Magnitude only", magnitude),
        ("Complex R", pressure),
        ("Complex R with rigid-backed air gap", gap),
    ):
        peak = int(np.argmax(errors))
        hz = _hz(grid[peak]) if errors[peak] else "—"
        rms = np.sqrt(np.mean(errors**2))
        rows.append(
            f"{name} | {np.count_nonzero(errors)}/{len(grid)} | {rms:.9g} | {errors[peak]:.9g} | {hz}"
        )
    if gap_range_m is not None:
        rows.append(shared_gap_report(layers, grid, gap_range_m, air=air, reflection=target))
    if plane_tolerance_m:
        phase = _plane_phase(grid, air, plane_tolerance_m)
        lower, tested, fraction = shared_plane_bounds(target, center, phase, disk_radius=radius)
        rows.append(
            f"Passive load | Shared shift within ±{plane_tolerance_m} m | "
            f"Peak |ΔR| lower bound {lower} "
            f"| At {fraction * plane_tolerance_m} m | Peak |ΔR| {tested}"
        )
    return rows


def response_report(
    profile: _MaterialRecords,
    tag: str,
    plane: SweepReference,
    frequencies: list[float] | None,
    sweep: Path | None,
    *,
    absorption: Path | None = None,
    absorption_band: tuple[str, str] | None = None,
    fixed_layers: int | None = None,
    gap_range_m: tuple[float, float] | None = None,
    all_angles: bool = False,
    plane_tolerance_m: float | None = None,
    budget: float | None = None,
    check_digest: Callable[[str], None] | None = None,
) -> str:
    """Validate the full selected grid before returning any output."""
    if budget is not None:
        budget = _positive("--max-reflection-error", budget)
    plane_tolerance_m = plane_tolerance(plane_tolerance_m, all_angles=all_angles)
    air = plane.air
    z0 = air.z0
    surface = profile.surfaces[tag]
    scope = "Normal incidence" if absorption_band is None else "Band absorption"
    rows = [
        f"{tag} | {_model_kind(surface.model)} | {scope} before scattering | exp(+jωt)",
        f"Air | {plane.air_description()} | Z0 = {str(z0).removesuffix('.0')} Pa·s/m",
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

    layers = None if fixed_layers is None else _fixed_layers(surface.model, fixed_layers)
    if absorption_band is not None:
        rows.extend(
            band_report(
                profile, tag, air, layers, absorption_band, frequencies, absorption, check_digest
            )
        )
        return "\n".join(rows)

    if absorption is not None:
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                report, bound = absorption_bounds(
                    profile, tag, absorption, air, layers, gap_range_m, check_digest=check_digest
                )
        except ArithmeticError as exc:
            raise ValueError(f"{tag} absorption comparison failed ({exc})") from exc
        rows.extend(report)
        if budget is not None:
            if bound > budget + 16 * np.finfo(float).eps:
                raise ValueError("\n".join([*rows, f"Saved model exceeds the limit {budget}."]))
            rows.append(f"Limit {budget} not ruled out. Check complex reflection separately.")
        return "\n".join(rows)

    if sweep is not None:
        grid, measured, digest = plane.read(sweep)
        if check_digest:
            check_digest(digest)
        rows.extend(
            [
                f"Sweep | {len(grid)} points | [{_hz(grid[0])}, {_hz(grid[-1])}] Hz | No fit",
                plane.describe(),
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
    if sweep is None:
        return "\n".join(rows)

    try:
        if layers is not None:
            rows.extend(
                _backing_report(layers, grid, measured, air, gap_range_m, plane_tolerance_m)
            )
        if isinstance(surface.model, Facing):
            rows.extend(_required_facing(surface.model, grid, measured, air))
        rows.extend(_errors(grid, predicted, measured, z0))
        if not all_angles and budget is None and not plane_tolerance_m:
            return "\n".join(rows)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            error, peak = _peak(grid, measured, predicted, z0, all_angles)
            scope = "All angles (local reaction)" if all_angles else "Normal incidence"
            rows.append(f"Saved model | {scope} | Peak |ΔR| {peak}")
            if plane_tolerance_m:
                error, text = _plane_report(
                    grid, measured, predicted, air, plane_tolerance_m, show_best=True
                )
                rows.append(text)
    except ArithmeticError as exc:
        raise ValueError(f"{tag} impedance comparison failed ({exc})") from exc

    if budget is not None:
        if error > budget:
            raise ValueError("\n".join([*rows, f"Peak exceeds the limit {budget}."]))
        rows.append(f"Peak meets the limit {budget}.")
    return "\n".join(rows)
