"""Check Gaborit et al.'s acoustic screens and backings (Zenodo 3967083, CC BY 4.0)."""

import argparse
import hashlib
from math import sqrt
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml

from cabinrir.calibration.impedance import fit_impedance
from cabinrir.materials import Air, PassiveImpedance, PermeableFacing, ResistiveFacing

SHA256 = "14cfd5ae8cba95aa1d23ba43ddb3d29292e3f03228e2b4d22dc65550d077fa3f"
F = np.arange(200, 4001, 4)


def check_digest(path: Path) -> None:
    """Pin the local dataset.zip before reading any sample."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("expected dataset.zip matching the SHA-256 of Zenodo 3967083")


def read_sweep(archive: ZipFile, name: str) -> tuple[Air, np.ndarray]:
    """Read the dry-air estimate and complex reflection for one acquisition."""
    stem = f"dataset/measurements/{name}"
    metadata = archive.read(f"{stem}.irk").decode("utf-8-sig").splitlines()
    temperature_c, pressure_pa = map(float, metadata[10:12])
    rt = 287.05 * (273.15 + temperature_c)
    if not rt > 0:
        raise ValueError(f"{name} requires a positive absolute temperature")
    air = Air(rho0=pressure_pa / rt, c0=sqrt(1.4 * rt))

    with archive.open(f"{stem}.rok") as stream:
        f, re, im, resistance, reactance = np.loadtxt(
            stream, skiprows=1, usecols=(0, 2, 3, 4, 5), unpack=True
        )
    if not np.array_equal(f, np.arange(4, 4521, 4)):
        raise ValueError(f"{name} has a different frequency grid")
    band = (f >= F[0]) & (f <= F[-1])
    r = (re + 1j * im)[band]
    z = (resistance + 1j * reactance)[band]
    if not np.all(abs(r) < 1):
        raise ValueError(f"{name} requires |R| < 1 throughout the comparison band")
    if not np.allclose(r, (z - 1) / (z + 1), rtol=0, atol=1e-12):
        raise ValueError(f"{name} has inconsistent complex reflection and impedance")
    return air, r


def read_sheet(archive: ZipFile, fabric: str, index: int) -> tuple[float, float]:
    """Return the individual film's surface mass (kg/m²) and resistance (Pa·s/m)."""
    with archive.open(f"dataset/characterisations/{fabric}/film_{index}.yaml") as stream:
        sheet = yaml.safe_load(stream)
    thickness = sheet["thickness"]
    return sheet["rho_1"] * thickness, sheet["sigma"] * thickness


def predictions(backing: PassiveImpedance, air: Air, mass: float, resistance: float) -> np.ndarray:
    """Keep one uncovered fit and the two screen parameters fixed across predictions."""
    bare = backing.surface_impedance(F)
    fixed = ResistiveFacing(resistance, backing).surface_impedance(F)
    moving = PermeableFacing(mass, resistance, backing).surface_impedance(F)
    z = np.stack((bare, fixed, moving))
    return (z - air.z0) / (z + air.z0)


def compare(
    backing: PassiveImpedance, cuts: list[tuple[Air, np.ndarray, float, float]]
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Compare matched predictions with all other cuts of the same fabric."""
    if len(cuts) < 2 or any(cut[0] != cuts[0][0] for cut in cuts):
        raise ValueError("need at least two cuts measured in the same air")
    air = cuts[0][0]
    predicted = np.stack([predictions(backing, air, m, r) for _, _, m, r in cuts])
    observed = np.stack([response for _, response, _, _ in cuts])[:, None, :]
    # Axes are cut, model, frequency. Every nonzero rotation assigns a different
    # measured mass/resistance pair to each cut, keeping the two inputs together.
    errors = abs(predicted - observed) ** 2
    rms = np.sqrt(errors.mean(axis=(0, 2)))
    mismatched = np.mean(
        [
            np.mean(abs(np.roll(predicted[:, 1:], n, axis=0) - observed) ** 2, axis=(0, 2))
            for n in range(1, len(cuts))
        ],
        axis=0,
    )
    # Sensitivity only. Never select a reference plane from the observations.
    wins = []
    for distance in (0.0, -0.0005, 0.0005):
        shifted = observed * np.exp(-4j * np.pi * F * distance / air.c0)
        per_cut = np.mean(abs(predicted - shifted) ** 2, axis=2)
        wins.append(int(np.count_nonzero(per_cut[:, 1] < per_cut[:, 2])))
    return rms, np.sqrt(mismatched), wins


def report(path: Path) -> str:
    check_digest(path)
    rows = [
        "Support | Fit | Held | Screen | Bare | Fixed | Moving | Other fixed | Other moving "
        "| Fixed wins at 0 / -0.5 / +0.5 mm"
    ]
    with ZipFile(path) as archive:
        for material, count in (("melamine", 3), ("glasswool", 2)):
            cuts = {
                fabric: [
                    (
                        *read_sweep(archive, f"{fabric}_on_{material}/{i}"),
                        *read_sheet(archive, fabric, i),
                    )
                    for i in range(1, 21)
                ]
                for fabric in ("woven", "nonwoven")
            }
            for index in range(1, count + 1):
                for suffix in ("", "_grid"):
                    name = f"{material}{index}{suffix}"
                    air, r = read_sweep(archive, f"backings/{material}/{name}")
                    fit = fit_impedance(
                        F,
                        air.z0 * (1 + r) / (1 - r),
                        air=air,
                        max_reflection_error=0.15,
                        max_branches=8,
                    )
                    for fabric, samples in cuts.items():
                        rms, other, wins = compare(fit.model, samples)
                        scores = " | ".join(f"{v:.5f}" for v in (*rms, *other))
                        rows.append(
                            f"{name} | {fit.fit_error:.5f} | {fit.validation_error:.5f} | "
                            f"{fabric} | {scores} | {wins[0]} / {wins[1]} / {wins[2]}"
                        )
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local dataset.zip from Zenodo 3967083")
    try:
        print(report(parser.parse_args().archive))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
