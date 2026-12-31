"""Check fixed-mounting tube acquisitions from Chen and Ren (Zenodo v2, CC BY 4.0)."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from cabinrir.calibration.impedance import fit_impedance
from cabinrir.materials import Air
from cabinrir.materials._reflection import angular_peak

SHA256 = "9b93ad7d7dfe8b576c65836f4c884caa0b34b65c599778dac557abffdd950e59"
# Software defaults from acquisition_settings.csv. The air was not measured.
AIR = Air(rho0=1.202, c0=343.24)
F = np.arange(340, 1601, 2)
BUDGET = 0.15


def read_runs(archive: ZipFile, specimen: str) -> np.ndarray:
    """Read individual front-plane pressure ratios, never the mean curves."""
    runs = []
    for run in (1, 2, 3):
        name = f"data/replicates/{specimen}_r{run}.csv"
        with archive.open(name) as stream:
            f, re, im, resistance, reactance = np.loadtxt(
                stream, delimiter=",", skiprows=1, usecols=(0, 2, 3, 4, 5), unpack=True
            )
        if not np.array_equal(f, np.arange(50, 1601, 2)):
            raise ValueError(f"{name} has a different frequency grid")
        r = (re + 1j * im)[f >= F[0]]
        z = (resistance + 1j * reactance)[f >= F[0]]
        if not np.isfinite(r).all() or not np.allclose(r, (z - 1) / (z + 1), rtol=0, atol=1e-12):
            raise ValueError(f"{name} has inconsistent complex reflection and impedance")
        runs.append(r)
    if any(np.array_equal(a, b) for a, b in combinations(runs, 2)):
        raise ValueError(f"{specimen} has identical acquisitions")
    return np.asarray(runs)


def score(runs: np.ndarray, primary: int, budget: float) -> tuple[float, float, np.ndarray]:
    """Fit one acquisition, then score every frequency of all three runs."""
    r = runs[primary]
    z = AIR.z0 * (1 + r) / (1 - r)
    fit = fit_impedance(F, z, air=AIR, max_reflection_error=budget, max_branches=8)
    prediction = fit.model.surface_impedance(F)
    errors = abs(runs - (prediction - AIR.z0) / (prediction + AIR.z0))
    return fit.fit_error, fit.validation_error, errors


def angle_report(samples: dict[str, np.ndarray]) -> str:
    """Hold the normal r1 fit fixed, then allow a training-only angular retry."""
    rows = [
        "Local reaction from normal sweeps, absolute complex reflection error",
        "Specimen | Frozen ≤60° | Frozen all | Checked r1 | Checked r2 | Checked r3",
    ]
    frozen_60 = frozen_all = primary = complete = 0
    for name, runs in samples.items():
        z = AIR.z0 * (1 + runs) / (1 - runs)
        normal = fit_impedance(F, z[0], air=AIR, max_reflection_error=BUDGET)
        y = AIR.z0 / z
        prediction = AIR.z0 / normal.model.surface_impedance(F)
        errors, u = angular_peak(y, prediction)
        # The error is unimodal in the incidence cosine. Clip the maximizer
        # to [0.5, 1] to check the whole interval from normal through 60°.
        v = np.maximum(u, 0.5)
        capped = abs((v - y) / (v + y) - (v - prediction) / (v + prediction))
        frozen_60 += int(capped.max() <= BUDGET)
        frozen_all += int(errors.max() <= BUDGET)
        row = f"{name} | {capped.max():.6f} | {errors.max():.6f}"
        try:
            checked = fit_impedance(F, z[0], air=AIR, max_reflection_error=BUDGET, all_angles=True)
        except ValueError as exc:
            rows.append(f"{row} | r1 rejected, {exc}")
            continue
        primary += 1
        actual = AIR.z0 / checked.model.surface_impedance(F)
        peaks = angular_peak(y, actual)[0].max(axis=1)
        complete += int(peaks.max() <= BUDGET)
        rows.append(row + "".join(f" | {value:.6f}" for value in peaks))
    rows.append(f"Frozen ≤60° / all, three runs | {frozen_60} / {frozen_all} of {len(samples)}")
    rows.append(f"Checked r1 / three runs | {primary} / {complete} of {len(samples)}")
    return "\n".join(rows)


def report(path: Path, *, all_angles: bool = False) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("expected TPMS_PPSA_dataset_v2.0.zip matching the published release")
        with ZipFile(stream) as archive:
            # The empty cavities have separate resonance-order warnings.
            names = (f"A{i}-{core}" for i in range(1, 9) for core in "PGD")
            samples = {name: read_runs(archive, name) for name in names}

    rows = [] if all_angles else ["Specimen | r1 fit | r1 withheld | r2 peak @ Hz | r3 peak @ Hz"]
    budgets = (0.10, BUDGET, 0.20)
    counts = np.zeros((len(budgets), 4), dtype=int)
    eligible = {}
    for name, runs in samples.items():
        invalid = np.count_nonzero(abs(runs) >= 1)
        if invalid:
            rows.append(f"{name} excluded, {invalid} out of {runs.size} points have |R| >= 1")
            continue
        eligible[name] = runs
        if all_angles:
            continue
        for tally, budget in zip(counts, budgets, strict=True):
            # Rerun the fitter because the budget can affect branch selection.
            fits = [score(runs, i, budget) for i in range(3)]
            passed = [errors.max() <= budget for _, _, errors in fits]
            tally[:3] += passed
            tally[3] += all(passed)
            if budget == BUDGET:
                train, held, errors = fits[0]
                peaks = " | ".join(f"{e.max():.6f} @ {F[e.argmax()]}" for e in errors[1:])
                rows.append(f"{name} | {train:.6f} | {held:.6f} | {peaks}")

    if all_angles:
        return "\n".join([*rows, angle_report(eligible)])
    rows.append("Budget | both repeats pass with r1 / r2 / r3 as primary | all rotations")
    for budget, (r1, r2, r3, all_three) in zip(budgets, counts, strict=True):
        rows.append(f"{budget:.2f} | {r1} / {r2} / {r3} | {all_three} of {len(eligible)}")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local TPMS_PPSA_dataset_v2.0.zip")
    parser.add_argument(
        "--all-angles", action="store_true", help="Compare local reflection errors for r1 fits"
    )
    args = parser.parse_args()
    try:
        print(report(args.archive, all_angles=args.all_angles))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
