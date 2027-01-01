"""Seat facings, clothing, and moving sheets over air."""

from itertools import product

import numpy as np

from cabinrir.materials import (
    Air,
    JCAModel,
    LimpMembrane,
    PermeableFacing,
    ResistiveFacing,
    RigidAirGap,
    load_material_profile,
)

from . import EXAMPLE
from .apparel import knit_comparison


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


def textile_comparison() -> str:
    """Atiénzar-Navarro et al., Tables 2 and 3. Use the unperforated backing throughout."""
    air = Air(rho0=1.213, viscosity=1.84e-5, prandtl=0.708)
    rows = [
        "| Predicted assembly | 500 Hz | 1 kHz | 2 kHz | 3150 Hz | 1 kHz endpoint sweep |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def assembly(
        mass: float | None, depth: float, foam_sigma: float, resistance: float
    ) -> JCAModel | PermeableFacing:
        backing = JCAModel(0.88, foam_sigma, 1.07, 52.1e-6, 104.2e-6, depth)
        return backing if mass is None else PermeableFacing(mass, resistance, backing)

    # Areal mass (kg/m²) and specific resistance (thickness × resistivity in SI).
    for label, mass, limits in (
        ("Bare foam", None, (0,)),
        ("T1 on foam", 0.398, (0.0018 * 204000, 0.0018 * 250000)),
        ("T2 on foam", 0.478, (0.0014 * 270000, 0.0014 * 274000)),
    ):
        model = assembly(mass, 0.020, 20450, sum(limits) / len(limits))
        values = model.absorption([500, 1000, 2000, 3150], air=air)
        endpoints = [
            assembly(mass, *params).absorption([1000], air=air)[0]
            for params in product((0.0185, 0.0215), (20400, 20500), limits)
        ]
        cells = " | ".join(f"{x:.4f}" for x in values)
        rows.append(f"| {label} | {cells} | {min(endpoints):.4f}–{max(endpoints):.4f} |")
    return "\n".join(rows)


# Sakamoto et al. (2022), Table 1. Converted g/m² and kPa·s/m to SI units.
# https://doi.org/10.3390/ma15113840 (CC BY 4.0)
SHEETS = (("3501BD", 0.050, 202.1), ("RW2250", 0.250, 1350.0))


def sheet_comparison() -> str:
    """Normal incidence on two nonwovens over a rigidly terminated 100 mm air space."""
    gap = RigidAirGap(depth=0.100)
    rows = [
        "| Sheet | Motion | Predicted at 500 Hz | Predicted at 800 Hz |",
        "| --- | --- | ---: | ---: |",
    ]
    for name, mass, resistance in SHEETS:
        fixed = ResistiveFacing(resistance, gap)
        moving = PermeableFacing(mass, resistance, gap)
        for label, sheet in (("Fixed", fixed), ("Free", moving)):
            alpha = sheet.absorption([500, 800])
            rows.append(f"| {name} | {label} | {alpha[0]:.4f} | {alpha[1]:.4f} |")
    return "\n".join(rows)


def scarf_comparison() -> str:
    """Compare Guha et al.'s single-velocity scarf test with the synthetic occupant layer."""
    occupant = load_material_profile(EXAMPLE).surfaces["occupant"].model
    # S1 Data, Table 1 sheets: Material Measurements D20:F20 (mm), Pressure Drop C17:C19
    # (mmH₂O). Average separately since these are different tests on the same fabric.
    depth = np.mean([5.206, 5.100, 5.115]) * 1e-3
    pressure = np.mean([0.47804765, 0.60987943, 0.47893895]) * 9.80665
    resistance = pressure / 0.09  # nominal face velocity in m/s
    apparent = resistance / depth
    h, sigma = occupant.thickness, occupant.flow_resistivity
    rows = [
        "| Layer | Thickness (m) | Specific resistance (Pa·s/m) | Resistivity (Pa·s/m²) |",
        "| --- | ---: | ---: | ---: |",
        f"| Scarf at 0.09 m/s | {depth:.5f} | {resistance:.1f} | {apparent:,.0f} (apparent) |",
        f"| Synthetic occupant | {h:g} | {sigma * h:g} | {sigma:,.0f} (input) |",
    ]
    return "\n".join(rows)


def tables() -> tuple[str, ...]:
    example = load_material_profile(EXAMPLE)
    return (
        facing_comparison(),
        textile_comparison(),
        scarf_comparison(),
        knit_comparison(example),
        sheet_comparison(),
    )
