"""Seat cutouts, installed seats and optional whole-cabin comparisons."""

from dataclasses import replace
from itertools import combinations, product

import numpy as np

from cabinrir.materials import (
    Air,
    JCAModel,
    LimpMembrane,
    MaterialProfile,
    MaterialSource,
    PermeableFacing,
    PorousStack,
    load_material_profile,
)

from . import EXAMPLE, _unused_source_id


def seat_cutouts(base: MaterialProfile) -> MaterialProfile:
    """Replace only the seat models. The scattering remains an illustrative assumption."""
    source_id = _unused_source_id(base, "cutouts")
    source = MaterialSource(
        kind="literature",
        reference=(
            "S. K. Jain et al. (2013). Evaluation of Acoustic Performance of Automotive "
            "Seats by Experimental and Simulation Techniques. Fig. 7 and Tables 2–3. "
            "https://doi.org/10.4271/2013-26-0105"
        ),
        conditions=(
            "Cutouts in cabin-to-wall order. Rigid backing, moving scrim and impervious "
            "leather assumed. Restricted to our comparison within Figs. 8–9. "
            "No installed-seat or phase validation."
        ),
        frequency_range_hz=(500, 4000),
    )
    cushion = JCAModel(0.95, 8510, 1.54, 105e-6, 105e-6, 0.040)
    foam = JCAModel(0.99, 17280, 2.79, 186e-6, 187e-6, 0.006)
    # Multiply the 0.6 mm scrim depth by 10 kg/m³ and 50,000 Pa·s/m².
    fabric = PermeableFacing(0.006, 30, PorousStack((foam, cushion)))
    leather = LimpMembrane(0.0015 * 50, cushion)
    surfaces = dict(base.surfaces)
    for tag, model in (("seat_fabric", fabric), ("seat_leather", leather)):
        surfaces[tag] = replace(
            surfaces[tag], model=model, model_source=source_id, backing_source=None
        )
    return replace(base, surfaces=surfaces, sources={**base.sources, source_id: source})


def seat_comparison() -> str:
    """Evaluate the two cutouts at the same frequencies as the tube plot readings."""
    profile = seat_cutouts(load_material_profile(EXAMPLE))
    grid = [500, 1000, 1500, 2000, 3000, 4000]
    rows = [
        "| Predicted cutout | 500 Hz | 1 kHz | 1500 Hz | 2 kHz | 3 kHz | 4 kHz |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag in ("seat_fabric", "seat_leather"):
        profile.check_source_bands(tag, grid, include_scattering=False)
        alpha = profile.surfaces[tag].model.absorption(grid)
        rows.append(f"| {tag} | " + " | ".join(f"{x:.4f}" for x in alpha) + " |")
    return "\n".join(rows)


def installed_seat_comparison() -> str:
    """Test a uniform reflection against Aretz (2012), Fig. 9.6, without fitting."""
    # Approximate Z/Z0 at grid lines. Front and rear cushions, then front and rear backs.
    points = {
        500: (1.80 - 1.35j, 1.78 - 1.77j, 1.87 - 2.82j, 1.75 - 2.36j),
        1000: (1.49 - 0.46j, 1.20 - 0.31j, 1.14 - 0.69j, 1.28 - 0.87j),
        2000: (1.40 + 1.03j, 1.37 + 1.04j, 0.83 + 0.54j, 1.60 + 0.89j),
        4000: (2.42 + 1.61j, 1.75 + 0.79j, 2.04 + 1.21j, 1.29 + 0.61j),
    }
    example = load_material_profile(EXAMPLE)
    backings = []
    for profile in (example, seat_cutouts(example)):
        profile.check_source_bands("seat_leather", list(points), include_scattering=False)
        model = profile.surfaces["seat_leather"].model
        backings.append(model.backing.surface_impedance(list(points)) / Air().z0)

    rows = [
        "| Hz | Uniform lower bound | With reading allowance | Example Δz | Cutout Δz |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, (hz, values) in enumerate(points.items()):
        z = np.asarray(values)
        r = (z - 1) / (z + 1)
        # Bound the change of R over a disk around each reading.
        error = np.full(4, np.hypot(0.05, 0.10))
        if hz == 4000:
            error[:2] *= 2
        distance = abs(1 + z)
        radius = 2 * error / (distance * (distance - error))
        pairs = list(combinations(range(4), 2))
        spread = max(abs(r[i] - r[j]) for i, j in pairs)
        robust = max(abs(r[i] - r[j]) - radius[i] - radius[j] for i, j in pairs)
        required = " | ".join(f"{z[2] - bare[k]:.2f}" for bare in backings)
        rows.append(f"| {hz} | {spread / 2:.3f} | {max(0, robust) / 2:.3f} | {required} |")
    return "\n".join(rows)


def cabin_comparison() -> str:
    """Compare the exposed seat surfaces before and after adding the hatchback driver."""
    from cabinrir.geometry import load_cabin_spec
    from cabinrir.geometry.interior import build_cabin

    profile = load_material_profile(EXAMPLE)
    base = load_cabin_spec(EXAMPLE.parents[1] / "vehicles/hatchback.json")
    profiles = (("Example", profile), ("Cutouts", seat_cutouts(profile)))
    rows = [
        "| Models | Trim | Seated | Surface (m²) | Seat A (m²) | Driver A (m²) | Total A (m²) | Mean α |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for trim, seated in product(("fabric", "leather"), (False, True)):
        spec = replace(base, interior=replace(base.interior, seat_trim_type=trim))
        cabin = build_cabin(spec, seats=True, occupants=seated, seed=37)
        areas = cabin.report.area_by_tag_m2
        surface = sum(areas.values())
        for name, candidate in profiles:
            contributions = candidate.absorption_areas(areas, [1000])
            total = sum(contributions.values())[0]
            seat = contributions[f"seat_{trim}"][0]
            driver = contributions["occupant"][0] if seated else 0.0
            rows.append(
                f"| {name} | {trim} | {'yes' if seated else 'no'} | {surface:.3f} | "
                f"{seat:.3f} | {driver:.3f} | {total:.3f} | {total / surface:.4f} |"
            )
    return "\n".join(rows)


def sedan_trim_comparison() -> str:
    """Hold the sedan geometry fixed for the whole-cabin comparison with Worreschk et al."""
    from cabinrir.geometry import load_cabin_spec
    from cabinrir.geometry.interior import build_cabin

    base = load_cabin_spec(EXAMPLE.parents[1] / "vehicles/sedan.json")
    spec = replace(base, interior=replace(base.interior, seat_trim_type="fabric"))
    cabin = build_cabin(spec, seats=True, occupants=False, seed=37)
    fabric_areas = cabin.report.area_by_tag_m2
    leather_areas = dict(fabric_areas)
    leather_areas["seat_leather"] = leather_areas.pop("seat_fabric")
    surface = sum(fabric_areas.values())
    # Nominal centers only. A full third octave around 4 kHz exceeds the cutout band.
    frequencies = (1000, 1250, 1600, 2000, 2500, 3150, 4000)
    example = load_material_profile(EXAMPLE)
    rows = [
        "| Seats | Hz | Fabric mean | Leather mean | Fabric − leather |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, profile in (("Example", example), ("Cutouts", seat_cutouts(example))):
        fabric = sum(profile.absorption_areas(fabric_areas, frequencies).values()) / surface
        leather = sum(profile.absorption_areas(leather_areas, frequencies).values()) / surface
        for hz, a, b in zip(frequencies, fabric, leather, strict=True):
            rows.append(f"| {name} | {hz} | {a:.4f} | {b:.4f} | {a - b:.4f} |")
    return "\n".join(rows)


def tables() -> tuple[str, ...]:
    return (
        seat_comparison(),
        installed_seat_comparison(),
    )
