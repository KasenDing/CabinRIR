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
    MikiModel,
    PermeableFacing,
    PorousStack,
    ResistiveFacing,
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


def cover_airflow_comparison() -> str:
    """Test two hypothetical uses of steady airflow through complete seat covers."""
    # Havelka et al. (2026), doi:10.3390/coatings16020267, Tables 1, 2 and 7 (CC BY 4.0).
    # Thickness (m), mean velocity and standard deviation at 100 Pa (m/s).
    covers = {
        "M1": (0.00537, 0.011, 0.0013),
        "M2": (0.00485, 0.007, 0.0015),
        "M3": (0.00380, 0.014, 0.0015),
        "M4": (0.00483, 0.018, 0.0013),
        "M5": (0.00545, 0.007, 0.0008),
        "M6": (0.00606, 0.010, 0.0012),
    }
    profile = load_material_profile(EXAMPLE)
    profile.check_source_bands("seat_fabric", [1000], include_scattering=False)
    foam = profile.surfaces["seat_fabric"].model
    z0 = Air().z0
    rows = [
        "| Cover | Depth (m) | Speed ± SD at 100 Pa (m/s) | Apparent R (Pa·s/m) | "
        "Miki lower edge (Hz) | Fixed α at 1 kHz | Fixed α ceiling at +1 SD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, (depth, speed, sd) in covers.items():
        resistance = 100 / speed
        low, _ = MikiModel(resistance / depth, depth).open_band_hz
        fixed = ResistiveFacing(resistance, foam).absorption([1000])[0]
        # At normal incidence a passive backing can only add resistance.
        # The best match has zero reactance and total resistance closest to z0.
        best = max(z0, 100 / (speed + sd))
        ceiling = 4 * z0 * best / (z0 + best) ** 2
        rows.append(
            f"| {label} | {depth:.5f} | {speed:.3f} ± {sd:.4f} | {resistance:.1f} | "
            f"{low:.1f} | {fixed:.4f} | {ceiling:.4f} |"
        )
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


def _decay_limits(profile: MaterialProfile, areas: dict[str, float]) -> str:
    """Tightest V/S limits from Zhang et al. (2014), Eq. 1 and Fig. 7."""
    surface = sum(areas.values())
    lower, upper = [], []
    for hz in (1250, 1600, 2000, 2500, 3150):
        _, total = profile.sample_absorption_area_band(areas, hz, width="third-octave")
        # Allow 0.110–0.120 s in each band. V/S = T * mean absorption / 0.163.
        lower.append((0.110 * total.min() / surface / 0.163, hz))
        upper.append((0.120 * total.max() / surface / 0.163, hz))
    low, low_hz = max(lower)
    high, high_hz = min(upper)
    return f"{low:.5f} | {low_hz} | {high:.5f} | {high_hz}"


def sedan_trim_comparison() -> str:
    """Hold the sedan area shares fixed for two independent whole-cabin comparisons."""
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
    decay = [
        f"The preset has V/S = {cabin.report.volume_m3 / surface:.5f} m. "
        "Compare the bounds for 0.110–0.120 s across five bands.",
        "",
        "| Seats | Trim | Lower bound (m) | Set by (Hz) | Upper bound (m) | Set by (Hz) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, profile in (("Example", example), ("Cutouts", seat_cutouts(example))):
        fabric = sum(profile.absorption_areas(fabric_areas, frequencies).values()) / surface
        leather = sum(profile.absorption_areas(leather_areas, frequencies).values()) / surface
        for hz, a, b in zip(frequencies, fabric, leather, strict=True):
            rows.append(f"| {name} | {hz} | {a:.4f} | {b:.4f} | {a - b:.4f} |")
        for trim, areas in (("Fabric", fabric_areas), ("Leather", leather_areas)):
            decay.append(f"| {name} | {trim} | {_decay_limits(profile, areas)} |")
    return "\n".join(rows) + "\n\n" + "\n".join(decay)


def tables() -> tuple[str, ...]:
    return (
        seat_comparison(),
        cover_airflow_comparison(),
        installed_seat_comparison(),
    )
