"""Floor barriers and carpet prototypes on two mountings."""

import json
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from cabinrir.materials import (
    Air,
    JCAModel,
    LimpMembrane,
    LimpSheet,
    MaterialBounds,
    MaterialProfile,
    MaterialSource,
    MikiModel,
    PorousStack,
    load_material_profile,
)

from . import EXAMPLE, _unused_source_id
from .seats import seat_cutouts

# Lupescu, Robert & Elkoun (2025), doi:10.3390/fib13010004, CC BY 4.0.
# Fig. 9a resistivity (Pa·s/m²), Table 1 thickness SD (m), approximate Fig. 7d–f
# absorption readings (direct, cavity). See docs/context/MATERIAL_CHECKS.md.
CARPETS = (("C3", 75_000), ("C4", 99_000), ("C5", 121_000))
CARPET_THICKNESS_M = 0.00865  # Table 1 mean for all three compressed carpets.
CARPET_GRID = (1500, 2000, 3000, 4000)
CARPET_TUBE = {
    "C3": (0.00046, (0.25, 0.37, 0.60, 0.79), (0.93, 0.97, 0.90, 0.80)),
    "C4": (0.00042, (0.28, 0.48, 0.71, 0.86), (0.92, 0.92, 0.87, 0.81)),
    "C5": (0.00051, (0.36, 0.54, 0.78, 0.91), (0.89, 0.89, 0.85, 0.82)),
}


def _carpet(sigma: float, gap_m: float, thickness_shift_m: float = 0.0) -> PorousStack:
    layer = MikiModel(sigma, CARPET_THICKNESS_M + thickness_shift_m)
    return PorousStack((layer,), air_gap=gap_m)


def carpet_bounds(base: MaterialProfile, gap_m: float) -> MaterialBounds:
    """Vary the compressed carpet at one fixed mounting. Keep the base scattering."""
    if type(gap_m) not in (int, float) or gap_m not in (0, 0.030):
        raise ValueError("gap_m must be 0 or 0.030 m")
    source_id = _unused_source_id(base, "lupescu")
    profiles = []
    for label, sigma in CARPETS:
        source = MaterialSource(
            kind="literature",
            reference=(
                "D. Lupescu, M. Robert and S. Elkoun (2025). Development of Acoustic "
                "Insulating Carpets from Milkweed Fibers Using Air-Laid Spike Process. "
                "Table 1 and Fig. 9a, "
                f"carpet {label}. https://doi.org/10.3390/fib13010004"
            ),
            conditions=(
                f"Compressed milkweed/PLA carpet {label} with a {gap_m:.3f} m rear gap. "
                "Resistivity read from the plot. One equivalent Miki layer and rigid wall "
                "assumed for comparison with the normal-incidence tube data in Fig. 7."
            ),
            frequency_range_hz=(1500, 4000),
        )
        carpet = replace(
            base.surfaces["carpet"],
            model=_carpet(sigma, gap_m),
            model_source=source_id,
            backing_source=None,
        )
        profiles.append(
            replace(
                base,
                surfaces={**base.surfaces, "carpet": carpet},
                sources={**base.sources, source_id: source},
            )
        )
    return MaterialBounds(
        profiles=profiles,
        frequencies_hz=CARPET_GRID,
        limits={
            "carpet.model.air_gap": (gap_m, gap_m),
            "carpet.model.layers.0.thickness": (CARPET_THICKNESS_M, CARPET_THICKNESS_M),
            "carpet.model.layers.0.flow_resistivity": (75_000, 121_000),
        },
    )


def export_carpets(output: Path) -> None:
    """Write each mounting separately for check-materials and sample-materials."""
    base = seat_cutouts(load_material_profile(EXAMPLE))
    output.mkdir()
    for name, gap_m in (("flush", 0.0), ("gap-30mm", 0.030)):
        folder = output / name
        folder.mkdir()
        bounds = carpet_bounds(base, gap_m)
        pairs = ["tag,profile_sha256,sweep_sha256"]
        rows = [
            "carpet.model.air_gap,carpet.model.layers.0.thickness,"
            "carpet.model.layers.0.flow_resistivity"
        ]
        for (label, sigma), profile in zip(CARPETS, bounds.profiles, strict=True):
            rows.append(f"{gap_m:.3f},{CARPET_THICKNESS_M},{sigma}")
            payload = json.dumps(profile.to_dict(), allow_nan=False, sort_keys=True, indent=2)
            profile_bytes = (payload + "\n").encode("utf-8")
            (folder / f"{label}.json").write_bytes(profile_bytes)
            _, direct, cavity = CARPET_TUBE[label]
            points = zip(CARPET_GRID, cavity if gap_m else direct, strict=True)
            intervals = ["Hz,alpha_min,alpha_max"]
            intervals.extend(f"{hz},{a - 0.02:.2f},{a + 0.02:.2f}" for hz, a in points)
            sweep_bytes = ("\n".join(intervals) + "\n").encode("utf-8")
            (folder / f"{label}.csv").write_bytes(sweep_bytes)
            pairs.append(
                f"carpet,{sha256(profile_bytes).hexdigest()},{sha256(sweep_bytes).hexdigest()}"
            )
        (folder / "pairs.csv").write_bytes(("\n".join(pairs) + "\n").encode("utf-8"))
        (folder / "allowed.csv").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    (output / "README.txt").write_text(
        """CabinRIR carpet comparisons

Pair each C3, C4 or C5 JSON with its CSV in the same directory. Use allowed.csv
for draws at that mounting only (gap and thickness in m, resistivity in Pa·s/m²).
The table checks combinations. It gives no population weights. For measurement
comparisons, add --candidate-pairs pointing to that directory's pairs.csv to
verify the exact JSON and CSV files in C3, C4, C5 order before sampling.

Deborah Lupescu, Mathieu Robert and Said Elkoun (2025), Development of Acoustic
Insulating Carpets from Milkweed Fibers Using Air-Laid Spike Process.
https://doi.org/10.3390/fib13010004
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/

We used Table 1 mean thickness and rounded the resistivity bars in Fig. 9a.
We read normal absorption from Fig. 7d–f (red flush, green gap-30mm) and
allowed ±0.02 for reading the plots. Measurement uncertainty is unknown.
The profiles assume one effective Miki layer against a rigid backing with
the indicated rear gap. Use 1500–4000 Hz for comparison. Other surfaces
stay fixed, including the seat cutouts. Scattering remains illustrative.
These controls cannot establish reflection phase or installed vehicle defaults.
""",
        encoding="utf-8",
        newline="\n",
    )


def floor_barrier_comparison() -> str:
    """Use John's Ch. 3 dimensions and barrier mass, with illustrative fluid properties."""
    front = MikiModel(16000, 0.0065)
    pad = JCAModel(0.98, 15000, 1.2, 150e-6, 300e-6, 0.034)
    bare = PorousStack((front, pad))
    air = Air()
    rows = [
        "| Barrier | Frequency (Hz) | Normal α | Reflection phase (deg) |",
        "| --- | ---: | ---: | ---: |",
    ]
    hz = [250, 500, 1000, 2000, 4000]
    for label, model in (
        ("None", bare),
        ("Exposed", LimpMembrane(1.7, bare)),
        ("Internal", PorousStack((front, LimpSheet(1.7), pad))),
    ):
        z = model.surface_impedance(hz, air=air)
        reflection = (z - air.z0) / (z + air.z0)
        for f, r in zip(hz, reflection, strict=True):
            rows.append(f"| {label} | {f} | {1 - abs(r) ** 2:.5f} | {np.angle(r, deg=True):+.2f} |")
    return "\n".join(rows)


def carpet_comparison() -> str:
    """Compare normal absorption and the effect of shifting each resistivity by ±1000 Pa·s/m²."""
    base = load_material_profile(EXAMPLE)
    rows = [
        "| Carpet | Gap (m) | 1500 Hz | 2 kHz | 3 kHz | 4 kHz | Max change (σ ± 1000 Pa·s/m²) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gap_m in (0.0, 0.030):
        bounds = carpet_bounds(base, gap_m)
        grid = bounds.frequencies_hz
        for (label, sigma), profile in zip(CARPETS, bounds.profiles, strict=True):
            alpha = profile.surfaces["carpet"].model.absorption(grid)
            change = max(
                np.max(np.abs(_carpet(sigma + delta, gap_m).absorption(grid) - alpha))
                for delta in (-1000, 1000)
            )
            values = " | ".join(f"{x:.4f}" for x in alpha)
            rows.append(f"| {label} | {gap_m:.3f} | {values} | {change:.5f} |")
    return "\n".join(rows)


def carpet_gap_comparison() -> str:
    """Check the signed change for matched inputs at both mountings."""
    rows = [
        "| Carpet | Change in α | 1500 Hz | 2 kHz | 3 kHz | 4 kHz |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for label, sigma in CARPETS:
        sd, direct, cavity = CARPET_TUBE[label]
        observed = np.subtract(cavity, direct)
        changes = []
        for ds, dh in product((0, -1000, 1000), (0, -sd, sd)):
            flush = _carpet(sigma + ds, 0.0, dh)
            backed = replace(flush, air_gap=0.030)
            changes.append(backed.absorption(CARPET_GRID) - flush.absorption(CARPET_GRID))
        tube = " | ".join(f"{v:+.2f}" for v in observed)
        nominal = " | ".join(f"{v:+.4f}" for v in changes[0])
        span = " | ".join(f"[{min(v):+.4f}, {max(v):+.4f}]" for v in zip(*changes, strict=True))
        rows.extend(
            (
                f"| {label} | Tube | {tube} |",
                f"| {label} | Model | {nominal} |",
                f"| {label} | Nine inputs | {span} |",
            )
        )
    return "\n".join(rows)


def carpet_angle_comparison() -> str:
    """Compare two propagation assumptions on identical stacks before scattering."""
    f = np.arange(1500, 4001, 25)
    air = Air()
    rows = [
        "| Carpet | Gap (mm) | Angle (deg) | Max ΔR | Hz | Max Δα | Hz |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (label, sigma), gap in product(CARPETS, (0, 30)):
        stack = _carpet(sigma, gap / 1000)
        surface = stack.surface_impedance(f, air=air)
        for angle in (0, 30, 60, 75):
            mu = np.cos(np.deg2rad(angle))
            z = surface * mu
            local = (z - air.z0) / (z + air.z0)
            layer = stack.plane_wave_reflection(f, incidence_cosine=mu, air=air)
            pressure = abs(layer - local)
            energy = abs(abs(layer) ** 2 - abs(local) ** 2)
            i, j = pressure.argmax(), energy.argmax()
            rows.append(
                f"| {label} | {gap} | {angle} | {pressure[i]:.6f} | {f[i]} | "
                f"{energy[j]:.6f} | {f[j]} |"
            )
    return "\n".join(rows)


def tables() -> tuple[str, ...]:
    return (
        floor_barrier_comparison(),
        carpet_comparison(),
        carpet_gap_comparison(),
        carpet_angle_comparison(),
    )
