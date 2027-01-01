"""Absorber pads, commercial trim, layer order and optional jute measurements."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from cabinrir.materials import (
    Air,
    JCAModel,
    MaterialSpec,
    MikiModel,
    PorousStack,
)


def _diffuse_specimen(model: MikiModel | JCAModel, source: str) -> MaterialSpec:
    # Only the layer enters the angular integral. No scattering data are inferred.
    return MaterialSpec(
        model=model, model_source=source, scattering=1.0, scattering_source="unused"
    )


def pad_comparison() -> str:
    """Zent & Long (2007), doi:10.4271/2007-01-2186, Tables 2–4. No scrim or film."""
    centers = (
        400,
        500,
        630,
        800,
        1000,
        1250,
        1600,
        2000,
        2500,
        3150,
        4000,
        5000,
        6300,
        8000,
        10000,
    )
    rows = [
        "| Pad | σ (Pa·s/m²) | Depth (m) | Chamber mean | Local mean | Extended mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, sigma, depth, measured in (
        ("A3", 34_600, 0.008, 0.482),
        ("C17", 35_000, 0.027, 0.897),
    ):
        specimen = _diffuse_specimen(MikiModel(sigma, depth), "zent_long")
        local = specimen.diffuse_absorption(centers)
        extended = specimen.diffuse_absorption(centers, extended_reaction=True)
        rows.append(
            f"| {name} | {sigma} | {depth} | {measured} | {local.mean():.4f} | {extended.mean():.4f} |"
        )
    return "\n".join(rows)


def trim_comparison() -> str:
    """Liu, Fig. 3.8. Keep the single-layer fit fixed across incidence and thickness."""
    air = Air(rho0=1.20, c0=343.9)
    frequencies = [500, 1000, 2000, 3150, 4000, 5000]
    # B1 includes its double scrim in the fitted equivalent layer.
    a1 = JCAModel(0.97, 120207, 2.54, 147.5e-6, 147.5e-6, 0.01150)
    b1 = JCAModel(0.98, 65795, 1.00, 15.7e-6, 146.2e-6, 0.01187)
    rows = [
        "| Predicted absorption | 500 Hz | 1 kHz | 2 kHz | 3150 Hz | 4 kHz | 5 kHz |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    diffuse = a1.diffuse_absorption(frequencies, air=air)
    extended = _diffuse_specimen(a1, "liu").diffuse_absorption(
        frequencies, air=air, extended_reaction=True
    )
    for label, values in (
        ("A1 normal", a1.absorption(frequencies, air=air)),
        ("B1 normal", b1.absorption(frequencies, air=air)),
        ("A1 diffuse", diffuse),
        ("A1 diffuse, extended", extended),
    ):
        rows.append(f"| {label} | " + " | ".join(f"{x:.4f}" for x in values) + " |")
    # Fig. 3.8b combines two A1 specimens. Assume perfect contact and a rigid back.
    pair = PorousStack((a1, a1))
    rows += [
        "",
        "| Center (Hz) | Double A1 α | Δα at center | Sampled min Δα | Sampled max Δα |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    ratios = np.exp2(np.linspace(-1 / 6, 1 / 6, 129))
    mid = len(ratios) // 2
    for center in frequencies:
        f = center * ratios
        double = pair.absorption(f, air=air)
        delta = double - a1.absorption(f, air=air)
        rows.append(
            f"| {center} | {double[mid]:.4f} | {delta[mid]:+.4f} | "
            f"{delta.min():+.4f} | {delta.max():+.4f} |"
        )
    return "\n".join(rows)


def stack_comparison() -> str:
    """Liang et al. Tables 1–3. Preserve incident-to-wall order and each complete JCA fit."""
    air = Air(c0=343.9, rho0=1.197)
    # The tube specimen has its own thickness. The design study uses 10 mm per layer.
    pu18 = JCAModel(0.96, 9582, 1.20, 159e-6, 297e-6, 0.01014)
    a = JCAModel(0.99, 45752.28, 1.20, 192e-6, 384e-6, 0.010)
    y = JCAModel(0.95, 143000, 5.21, 200e-6, 400e-6, 0.010)
    p = replace(pu18, thickness=0.010)
    # Separate 70 mm numerical case from Yu et al., in the order in Liang Fig. 3b.
    s1 = JCAModel(0.97, 4971, 1.31, 123.19e-6, 289.54e-6, 0.020)
    s2 = JCAModel(0.95, 8197, 1.42, 133.1e-6, 212.65e-6, 0.020)
    s3 = JCAModel(0.94, 21235, 1, 48.62e-6, 114.39e-6, 0.030)
    rows = [
        "| CabinRIR prediction | 500 Hz | 1 kHz | 2 kHz | 3150 Hz | 4 kHz |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, model in (
        ("PU18 (10.14 mm)", pu18),
        ("2 / 3 / 1 (70 mm)", PorousStack((s2, s3, s1))),
        ("C1 A/Y/P", PorousStack((a, y, p))),
        ("C2 A/P/Y", PorousStack((a, p, y))),
        ("C3 Y/A/P", PorousStack((y, a, p))),
        ("C4 Y/P/A", PorousStack((y, p, a))),
        ("C5 P/A/Y", PorousStack((p, a, y))),
        ("C6 P/Y/A", PorousStack((p, y, a))),
    ):
        alpha = model.absorption([500, 1000, 2000, 3150, 4000], air=air)
        rows.append(f"| {label} | " + " | ".join(f"{x:.4f}" for x in alpha) + " |")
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


def tables() -> tuple[str, ...]:
    return (
        pad_comparison(),
        trim_comparison(),
        stack_comparison(),
    )
