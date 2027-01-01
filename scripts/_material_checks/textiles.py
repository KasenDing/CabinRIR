"""Seat facings, clothing, and moving sheets over air."""

from collections.abc import Sequence
from dataclasses import replace
from itertools import product

import numpy as np

from cabinrir.materials import (
    Air,
    JCAModel,
    LimpMembrane,
    MaterialBounds,
    MaterialProfile,
    MaterialSource,
    PermeableFacing,
    ResistiveFacing,
    RigidAirGap,
    load_material_profile,
)

from . import EXAMPLE, _unused_source_id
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


# Tang et al., doi:10.1177/1528083717725912, Tables 1, 2 and 4.
# kg/m², Pa·s/m, mean normal absorption in gap order, peak Hz at 20 mm.
_GAPS_M = (0.010, 0.020, 0.030)
_CORDUROY = {
    "C-1": (0.2787, 1986, (0.519, 0.454, 0.468), 1636),
    "C-2": (0.2703, 2038, (0.464, 0.465, 0.433), 1066),
    "C-3": (0.2856, 1681, (0.607, 0.636, 0.562), 1108),
    "C-4": (0.2663, 625, (0.717, 0.767, 0.665), 2566),
    "C-5": (0.2797, 472, (0.718, 0.773, 0.639), 2626),
}


def corduroy_bounds(
    base: MaterialProfile,
    gap_m: float,
    *,
    frequencies_hz: Sequence[float] = (250, 500, 1000, 2000, 4000),
) -> MaterialBounds:
    """Try the five tube specimens on the occupant tag at one fixed mounting."""
    if type(gap_m) not in (int, float) or gap_m not in _GAPS_M:
        raise ValueError("gap_m must be 0.010, 0.020 or 0.030 m")
    source_id = _unused_source_id(base, "corduroy")
    profiles = []
    for label, (mass, resistance, _, _) in _CORDUROY.items():
        source = MaterialSource(
            kind="literature",
            reference=(
                "X. Tang et al. (2018). Acoustical analysis of corduroy fabric for sound "
                f"absorption: Experiments and simulations. Tables 1–2, specimen {label}. "
                "https://doi.org/10.1177/1528083717725912"
            ),
            conditions=(
                f"Cotton corduroy over a {gap_m:.3f} m rigid-backed air gap. Measured mass "
                "and indirectly estimated airflow resistance. Moving sheet model for a "
                "normal-incidence tube comparison. No worn clothing or phase validation."
            ),
            frequency_range_hz=(100, 6300),
        )
        occupant = replace(
            base.surfaces["occupant"],
            model=PermeableFacing(mass, resistance, RigidAirGap(gap_m)),
            model_source=source_id,
            backing_source=None,
        )
        profiles.append(
            replace(
                base,
                surfaces={**base.surfaces, "occupant": occupant},
                sources={**base.sources, source_id: source},
            )
        )
    return MaterialBounds(
        profiles=profiles,
        frequencies_hz=frequencies_hz,
        limits={"occupant.model.backing.depth": (gap_m, gap_m)},
        allowed_combinations={
            ("occupant.model.surface_mass", "occupant.model.specific_resistance"): [
                (mass, resistance) for mass, resistance, _, _ in _CORDUROY.values()
            ]
        },
    )


def corduroy_comparison(base: MaterialProfile) -> str:
    """Compare the linear-frequency mean (Eq. 10) and the peak location separately."""
    rows = [
        "| Cotton | kg/m² | Pa·s/m | Δ mean 10 mm | Δ mean 20 mm | Δ mean 30 mm "
        "| 20 mm peak, model / tube (Hz) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    hz = np.arange(100, 6301)
    mountings = [corduroy_bounds(base, gap).profiles for gap in _GAPS_M]
    for i, (label, (mass, resistance, means, peak)) in enumerate(_CORDUROY.items()):
        alpha = np.stack(
            [profiles[i].surfaces["occupant"].model.absorption(hz) for profiles in mountings]
        )
        errors = (0.5 * (alpha[:, :-1] + alpha[:, 1:])).mean(axis=1) - means
        predicted = hz[alpha[_GAPS_M.index(0.020)].argmax()]
        cells = " | ".join(f"{error:+.3f}" for error in errors)
        rows.append(f"| {label} | {mass:.4f} | {resistance} | {cells} | {predicted} / {peak} |")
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
        corduroy_comparison(example),
    )
