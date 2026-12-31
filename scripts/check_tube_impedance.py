"""Check local Prieto et al. tube sweeps against passive fits and two-load predictions."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from cabinrir.calibration import impedance
from cabinrir.materials import Air, MikiModel, PorousStack
from cabinrir.materials._backing import backing_errors
from cabinrir.solvers import _pffdtd_cpu as cpu
from cabinrir.solvers.pffdtd_boundary import fit_boundary

AIR = Air()
# SHA-256 of the four original CSV files in doi:10.6084/m9.figshare.7898003.v2.
SHA256 = {
    "1": "e9b9fa7f7f75ee1e2f233dce7b1472a771ed17ad5bcddfe68eb820effc272554",
    "4": "763c3347bf9fbae074f02f8bededb88fda7eb1669b531397fdf2353f8729c2a4",
    "14": "9cf40ddaafb9bccda7a16ae7a9e2634d4d7bcd5598c9244ed726ae02b4b27389",
    "41": "6c695f99d14ab073cec638a84c8733d8ee41bdc196c493eacae8d6bc16340cbb",
}


def read_sweeps(directory: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Verify bytes before interpreting frequency (Hz) and impedance (Pa·s/m)."""
    curves = {}
    frequencies = []
    for sample, expected in SHA256.items():
        prefix = "sample" if len(sample) == 1 else "samples"
        path = directory / f"surface_impedance_{prefix}_{sample}.csv"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{path.name} does not match the v2 SHA-256")
        rows = csv.reader(data.decode("ascii").splitlines())
        next(rows)  # Column names are covered by the file hash.
        hz, *columns = zip(*rows, strict=True)
        frequencies.append(np.array(hz, dtype=float))
        names = (sample, f"{sample} gap") if len(sample) == 1 else (sample,)
        for name, values in zip(names, columns, strict=True):
            curves[name] = np.array([complex(v.replace("i", "j")) for v in values])
    if not all(np.array_equal(f, frequencies[0]) for f in frequencies[1:]):
        raise ValueError("expected identical frequencies for all specimens")
    return frequencies[0], curves


def reflection(z: np.ndarray) -> np.ndarray:
    return (z - AIR.z0) / (z + AIR.z0)


def fit_layer(
    f: np.ndarray, z: np.ndarray, thickness_m: float, gap_m: float
) -> tuple[MikiModel, str]:
    """Select a layer using only even rows. Check Miki's open interval on the full grid."""
    # The two verified bands have odd lengths, with both endpoints in training.
    target = reflection(z[::2])
    candidates = np.arange(50, 100 * f.min(), 50)
    candidates = candidates[candidates > f.max()]
    if len(candidates) < 2:
        raise ValueError("insufficient candidates inside the Miki interval")

    def loss(sigma: float) -> float:
        layer = MikiModel(sigma, thickness_m)
        stack = PorousStack((layer,), air_gap=gap_m)
        fitted = reflection(stack.surface_impedance(f[::2], air=AIR))
        return float(np.mean(abs(fitted - target) ** 2))

    i = min(range(len(candidates)), key=lambda j: loss(float(candidates[j])))
    edge = "lower" if i == 0 else "upper" if i == len(candidates) - 1 else "interior"
    return MikiModel(float(candidates[i]), thickness_m), edge


def stack_row(
    f: np.ndarray, layers: tuple[MikiModel, MikiModel], fit_gap_m: float, target_41: np.ndarray
) -> str:
    """Score two frozen layers and their discrete realization on one rigid-backed target."""
    test = f[1::2]
    measured = reflection(target_41[1::2])
    # The training air gap belongs to the single-layer fixture, never to the stack.
    stack = PorousStack(layers)
    predicted = reflection(stack.surface_impedance(test, air=AIR))
    swapped = reflection(PorousStack(layers[::-1]).surface_impedance(test, air=AIR))
    fit = fit_boundary(
        stack,
        air=AIR,
        time_step_s=0.999 / (np.sqrt(3) * cpu.FMAX * 8),
        frequency_range_hz=(float(f[0]), float(f[-1])),
        max_reflection_error=cpu.ERROR_LIMIT,
    )
    discrete = fit.reflection(test)
    errors = predicted - measured, swapped - measured, discrete - measured, discrete - predicted
    scores = " | ".join(f"{np.sqrt(np.mean(abs(e) ** 2)):.6f}" for e in errors)
    return (
        f"| {f[-1]:.3f} | {len(test)} | {fit_gap_m * 1000:.0f} | {scores} | {fit.max_error:.6f} |"
    )


def backing_rows(f: np.ndarray, measured: dict[str, np.ndarray]) -> list[str]:
    """Evaluate a frozen layer at the other termination on odd rows only."""
    rows = [
        "Miki layer transfer. Odd-row RMS complex reflection errors.",
        "Same uses the fitting mount. Changed and Fixed share the opposite target.",
        "",
        "| Last Hz | Held out | Specimen | Fit gap (mm) | σ (Pa·s/m²) | Grid | Same | Changed | Fixed |",
        "| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    bounds = [
        "Odd rows of 41 outside the range of passive backings behind each frozen front.",
        "RMS and peak floors use complex reflection, with a separate load at each frequency.",
        "",
        "| Last Hz | Fit gap (mm) | Front | Magnitude outside | Complex outside | RMS floor | Peak floor | Peak Hz |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    stacks = [
        "Rigid stack 41. Odd-row RMS complex reflection errors and peak boundary fit error.",
        "",
        "| Last Hz | Held out | Fit gap (mm) | 41 | Reversed | Discrete | Discrete vs 41 model | Fit peak |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stop in (len(f), int(np.searchsorted(f, 1500, side="right"))):
        test = f[1:stop:2]
        layers = {}
        for specimen, thickness in (("1", 0.032), ("4", 0.045)):
            rigid, spaced = measured[specimen], measured[f"{specimen} gap"]
            for gap, source, other in ((0.0, rigid, spaced), (0.020, spaced, rigid)):
                layer, edge = fit_layer(f[:stop], source[:stop], thickness, gap)
                layers[specimen, gap] = layer
                same = PorousStack((layer,), air_gap=gap)
                changed = PorousStack((layer,), air_gap=0.020 - gap)
                original = reflection(same.surface_impedance(test, air=AIR))
                updated = reflection(changed.surface_impedance(test, air=AIR))
                target = reflection(other[1:stop:2])
                errors = (
                    original - reflection(source[1:stop:2]),
                    updated - target,
                    original - target,
                )
                scores = " | ".join(f"{np.sqrt(np.mean(abs(e) ** 2)):.6f}" for e in errors)
                rows.append(
                    f"| {f[stop - 1]:.3f} | {len(test)} | {specimen} | {gap * 1000:.0f} | "
                    f"{layer.flow_resistivity:.0f} | {edge} | {scores} |"
                )
        target_41 = reflection(measured["41"][1:stop:2])
        for gap in (0.0, 0.020):
            order = layers["4", gap], layers["1", gap]
            stacks.append(stack_row(f[:stop], order, gap, measured["41"][:stop]))
            for front in ("4", "1"):
                magnitude, error, _ = backing_errors(
                    (layers[front, gap],), test, target_41, air=AIR
                )
                i = np.argmax(error)
                peak_hz = f"{test[i]:.3f}" if error[i] else "—"
                bounds.append(
                    f"| {f[stop - 1]:.3f} | {gap * 1000:.0f} | {front} | "
                    f"{np.count_nonzero(magnitude)}/{len(test)} | {np.count_nonzero(error)}/{len(test)} | "
                    f"{np.sqrt(np.mean(error**2)):.6f} | {error[i]:.6f} | {peak_hz} |"
                )
    return [*rows, "", *bounds, "", *stacks]


def predict(
    f: np.ndarray, rigid: np.ndarray, gap: np.ndarray, rear: np.ndarray, gap_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Predict stack reflection and the front layer's largest scattering singular value."""
    # A symmetric reciprocal two-port loaded by reflection g returns r + t²g/(1-rg).
    # The rigid load has g=1. The air gap adds a round trip with exp(+jωt).
    a, b, load = map(reflection, (rigid, gap, rear))
    g = np.exp(-4j * np.pi * f * gap_m / AIR.c0)
    denominator = 1 - g + g * (b - a)
    if np.any(abs(1 - g) < 1e-12) or np.any(abs(denominator) < 1e-12):
        raise ValueError("indistinguishable loads or singular two-port inversion")
    r = (b - g * a) / denominator
    t2 = (a - r) * (1 - r)
    # Both transmission signs give the same singular values and loaded reflection.
    t = np.sqrt(t2)
    sigma = np.maximum(abs(r + t), abs(r - t))
    if not np.all(np.isfinite(sigma)) or np.any(abs(1 - r * load) < 1e-12):
        raise ValueError("invalid two-port or singular rear loading")
    return r + t2 * load / (1 - r * load), sigma


def implied_density(
    f: np.ndarray,
    rigid: np.ndarray,
    gap: np.ndarray,
    rear: np.ndarray,
    stack: np.ndarray,
    gap_m: float,
) -> np.ndarray | None:
    """Check for algebraic dependence using the stack target when loads are distinct."""
    # In SI units, stack = rigid + (gap-rigid) * (load+rigid) / (rear+rigid).
    # A rigid-backed air space has load = -j rho c cot(k d).
    if np.any(gap == rigid):
        return None
    load = (stack - rigid) * (rear + rigid) / (gap - rigid) - rigid
    return load * 1j * np.tan(2 * np.pi * f * gap_m / AIR.c0) / AIR.c0


def report(directory: Path) -> str:
    f, measured = read_sweeps(directory)
    rows = [
        "Prieto et al. (2019), https://doi.org/10.6084/m9.figshare.7898003.v2",
        f"{len(f)} samples per curve, {f[0]:.3f}–{f[-1]:.3f} Hz. "
        f"Air c = {AIR.c0:g} m/s, Z0 = {AIR.z0:g} Pa·s/m.",
        "",
        "Passive surface fits, maximum absolute complex reflection error (budget 0.15).",
        "",
        "| Curve | Branches | Fit | Validation |",
        "| --- | ---: | ---: | ---: |",
    ]
    fitted = {}
    for name, z in measured.items():
        fit = impedance.fit_impedance(f, z, air=AIR, max_branches=8, max_reflection_error=0.15)
        fitted[name] = fit.model.surface_impedance(f)
        rows.append(
            f"| {name} | {len(fit.model.branches)} | {fit.fit_error:.6f} | "
            f"{fit.validation_error:.6f} |"
        )

    rows.extend(["", *backing_rows(f, measured)])
    rows.extend(
        [
            "",
            "Two-load predictions assume the first digit faces the tube.",
            "20 mm is reported. 25 mm changes only the assumed gap. All rows enter the errors.",
            "",
            "| Inputs | Gap (mm) | Predicted | CSV target | RMS | Peak | Peak Hz | Max σ |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    violations = []
    for label, curves, mm in (("Raw", measured, 20), ("Raw", measured, 25), ("Fit", fitted, 20)):
        for order in ("14", "41"):
            front, back = order
            predicted, sigma = predict(
                f, curves[front], curves[f"{front} gap"], curves[back], mm / 1000
            )
            for i in np.flatnonzero(sigma > 1):
                violations.append(
                    f"- {label}, {mm} mm, front {front}, {f[i]:.3f} Hz, σ = {sigma[i]:.6f}"
                )
            # The swapped control tests the filename convention against the same prediction.
            targets = (order, order[::-1]) if label == "Raw" and mm == 20 else (order,)
            for target in targets:
                error = abs(predicted - reflection(measured[target]))
                rms = np.sqrt(np.mean(error**2))
                rows.append(
                    f"| {label} | {mm} | {order} | {target} | {rms:.6f} | {error.max():.6f} | "
                    f"{f[error.argmax()]:.3f} | {sigma.max():.6f} |"
                )
    rows.extend(["", "Inferred two-port singular values above one, retained in the comparison."])
    rows.extend(violations or ["None."])
    rows.extend(["", "Dependence check using each raw CSV target at 20 mm and 343 m/s."])
    for order in ("14", "41"):
        front, back = order
        rigid, gap = measured[front], measured[f"{front} gap"]
        rho = implied_density(f, rigid, gap, measured[back], measured[order], 0.020)
        if rho is None:
            rows.append(f"- {order} has indistinguishable front impedances.")
            continue
        center = rho.real.mean()
        deviation = abs(rho - center).max()
        rows.append(
            f"- {order} gives mean real density {center:.6f} kg/m³, "
            f"max complex deviation {deviation:.3e} kg/m³."
        )
        if center > 0 and deviation < 1e-12 * center:
            rows.append(
                "  Algebraically redundant to numerical precision. "
                "Do not count this as independent validation."
            )
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="local directory with the four original CSVs")
    args = parser.parse_args()
    try:
        print(report(args.directory))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
