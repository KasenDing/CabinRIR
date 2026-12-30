"""Regenerate docs/context/MATERIAL_CHECKS.md using NumPy and an optional local S1 CSV."""

import argparse
from pathlib import Path

import numpy as np

from cabinrir.materials import JCALModel, JCAModel, LimpMembrane, load_material_profile

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"


def panel_comparison() -> str:
    """Yang et al., sample 12. Use Table 1 thickness and intact Table 2 fits."""
    headliner = load_material_profile(EXAMPLE).surfaces["headliner"].model
    direct = JCALModel(0.998, 14535, 1, 76e-6, 383e-6, 0.01427, 4.03e-9)
    reverse = JCALModel(0.998, 15004, 1, 87e-6, 159e-6, 0.01427, 3.58e-9)
    rows = [
        "| Rigid-backed prediction | 1 kHz | 2 kHz | 4 kHz |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, model in (
        ("Example", headliner),
        ("JCAL direct", direct),
        ("JCAL reverse", reverse),
    ):
        alpha = model.absorption([1000, 2000, 4000])
        rows.append(f"| {label} | " + " | ".join(f"{x:.4f}" for x in alpha) + " |")
    return "\n".join(rows)


def facing_comparison() -> str:
    """Compare Table 2 of Li et al. with the synthetic mass in the model checks."""
    seat = load_material_profile(EXAMPLE).surfaces["seat_leather"].model
    rows = [
        "| Facing | Mass (kg/m²) | 250 Hz | 500 Hz | 1 kHz |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, model in (
        ("Synthetic check", LimpMembrane(0.5, seat.backing)),
        ("PVC foam", seat),
        ("CF/PVC foam", LimpMembrane(773 / 1000, seat.backing)),
    ):
        alpha = model.absorption([250, 500, 1000])
        values = " | ".join(f"{x:.4f}" for x in alpha)
        rows.append(f"| {label} | {model.surface_mass:.3f} | {values} |")
    return "\n".join(rows)


def jute_comparison(path: Path) -> str:
    """Xu and Lin, S1 Data, Sheet1, numeric cells A3:D2878 in the original order."""
    data = np.loadtxt(path, delimiter=",", encoding="utf-8-sig", ndmin=2)
    if data.shape != (2876, 4) or not np.array_equal(data[:, 0], np.arange(250, 6001, 2)):
        raise ValueError("expected A3:D2878 with frequencies from 250 to 6000 Hz in 2 Hz steps")
    if not np.all((0 <= data[:, 1:]) & (data[:, 1:] <= 1)):
        raise ValueError("expected finite absorption coefficients in [0, 1]")
    # Mean thickness from Table 2 and the MPSO row of Table 3, with default Air().
    felt = JCAModel(0.96, 12742, 1, 267e-6, 267e-6, 0.01879)
    prediction = felt.absorption(data[:, 0])
    rows = [
        "| Reference | RMS difference | Largest absolute difference | Frequency (Hz) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, column in (("Experimental", 1), ("JCA-MPSO", 3)):
        diff = np.abs(prediction - data[:, column])
        peak = np.argmax(diff)
        rms = np.sqrt(np.mean(diff**2))
        rows.append(f"| {name} | {rms:.6f} | {diff[peak]:.6f} | {data[peak, 0]:g} |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jute-csv", type=Path, help="numeric S1 Data cells A3:D2878, no headers")
    args = parser.parse_args()
    print(panel_comparison())
    print("\n" + facing_comparison())
    if args.jute_csv:
        try:
            print("\n" + jute_comparison(args.jute_csv))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
