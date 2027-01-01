"""Reproduce material checks or export carpet profiles and tube readings with NumPy."""

import argparse
import json
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cabinrir.materials import (
    Air,
    JCALModel,
    JCAModel,
    LimpMembrane,
    LimpSheet,
    MaterialBounds,
    MaterialProfile,
    MaterialSource,
    MaterialSpec,
    MikiModel,
    PermeableFacing,
    PorousStack,
    ResistiveFacing,
    RigidAirGap,
    load_material_profile,
)
from cabinrir.materials._backing import _transfer, backing_errors

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
# Aretz (2012), Fig. 9.11, red dashed in-car Z/Z0 at 1 and 2 kHz.
ROOF_Z = np.array([3.4 - 4.4j, 0.6 - 2.4j])
# Schulz & Andrä, CFA/DAGA 2004, Table 1. Assume the decoration faces the cabin.
PET_HEADLINER = (
    MikiModel(flow_resistivity=48_000, thickness=0.003),
    MikiModel(flow_resistivity=132_000, thickness=0.0035),
)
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


def _trim_bands(
    profile: MaterialProfile, tags: tuple[str, ...], centers: tuple[int, ...], *, diffuse: bool
) -> str:
    """Check complete ideal bands, keeping center values distinct from band averages."""
    column = "Diffuse α" if diffuse else "α"
    offsets = np.linspace(-1 / 6, 1 / 6, 129) if diffuse else np.linspace(-0.5, 0.5, 257)
    rows = [
        f"| Example | Center (Hz) | {column} at center | Sampled minimum | Sampled maximum |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for tag in tags:
        model = profile.surfaces[tag].model
        for center in centers:
            f = center * np.exp2(offsets)
            profile.check_source_bands(tag, f, include_scattering=False)
            alpha = model.diffuse_absorption(f) if diffuse else model.absorption(f)
            rows.append(
                f"| {tag} | {center} | {alpha[len(f) // 2]:.3f} | "
                f"{alpha.min():.3f} | {alpha.max():.3f} |"
            )
    return "\n".join(rows)


def cabin_trim_bands(profile: MaterialProfile) -> str:
    """Compare octave bands at normal incidence with the in-car measurements."""
    return _trim_bands(profile, ("carpet", "headliner"), (500, 1000, 2000, 4000), diffuse=False)


def _reading_disk(
    z: NDArray[np.complex128] | complex, radius: NDArray[np.float64] | float
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Map a normalized impedance disk through R = 1 - 2/(1 + z)."""
    den = abs(z + 1) ** 2 - radius**2
    if not np.all(den > 0):
        raise ValueError("impedance disk includes the reflection pole")
    return 1 - 2 * (z + 1).conjugate() / den, 2 * radius / den


def installed_gap_comparison(profile: MaterialProfile) -> str:
    """Aretz (2012), Figs. 9.8 and 9.11, approximate normalized impedances at 1 kHz."""
    # Keep the in-car readings and tube results separate. The nominal roof
    # spacings test the same ideal rigid termination with the illustrative layer.
    cases = (
        ("headliner", "Car", ROOF_Z[0], 0.050),
        ("headliner", "Tube", 3.0 + 3.8j, 0.048),
        ("carpet", "Car", 1.7 - 3.3j, None),
        ("carpet", "Tube", 3.8 - 2.2j, None),
    )
    rows = [
        "| Layer | Reading | Flush | Nominal gap | Any passive load | Any gap | ±0.3 | ±0.5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    air = Air()
    for tag, source, z, gap in cases:
        layer = profile.surfaces[tag].model
        profile.check_source_bands(tag, [1000], include_scattering=False)
        target = (z - 1) / (z + 1)
        errors = []
        for depth in (0.0, gap):
            if depth is None:
                errors.append("—")
                continue
            stack = PorousStack((layer,), air_gap=depth)
            value = stack.surface_impedance([1000], air=air)[0] / air.z0
            errors.append(f"{abs((value - 1) / (value + 1) - target):.4f}")

        # Enclose each component-wise reading box in a disk, then map it through
        # R = 1 - 2 / (1 + z). Distance to the gap circle can drop by at most r.
        q = np.sqrt(2) * np.array([0.0, 0.3, 0.5])
        center, radius = _reading_disk(z, q)
        _, passive, rigid = backing_errors((layer,), [1000] * len(q), center, air=air)
        bounds = np.maximum(0, rigid - radius)
        errors.extend(f"{v:.4f}" for v in (passive[0], *bounds))
        rows.append(f"| {tag} | {source} | " + " | ".join(errors) + " |")
    return "\n".join(rows)


def _carpet_level_change(off: tuple[float, ...], on: tuple[float, ...]) -> NDArray[np.float64]:
    """Return the three band changes, reported total change and recombined change in dB."""
    levels = np.array([off, on], dtype=float)
    if levels.shape != (2, 4) or not np.isfinite(levels).all():
        raise ValueError("expected three finite band levels and a total per configuration")
    # Sum in the log domain so an arbitrary common dB reference cancels.
    per_db = np.log(10.0) / 10
    combined = np.logaddexp.reduce(levels[:, :3] * per_db, axis=1) / per_db
    # Rounding to tenths allows 0.05 dB on the band sum and 0.05 on the printed total.
    if np.any(abs(combined - levels[:, 3]) > 0.1 + 1e-12):
        raise ValueError("band powers disagree with the printed total")
    return np.r_[levels[1] - levels[0], combined[1] - combined[0]]


def installed_carpet_comparison() -> str:
    """Ivanov & Ong (2007), Chalmers 2007:149, Table 3.5. Acoustic excitation only."""
    # Subtract the carpet-off total from both sets of Actual levels in each pair.
    # Keep 25–50, 50–250 and 250–1250 Hz followed by the total. See hdl:20.500.12380/72498.
    pairs = (
        ("Empty", (-37.7, -7.8, -0.8, 0.0), (-38.1, -7.7, -3.5, -2.1)),
        ("IP", (-32.4, -4.3, -2.0, 0.0), (-33.1, -7.6, -6.7, -4.1)),
        ("Seats + shelf", (-34.6, -5.7, -1.3, 0.0), (-34.8, -6.7, -7.7, -4.1)),
        ("IP + seats + shelf", (-28.8, -4.7, -1.9, 0.0), (-28.7, -6.4, -5.7, -3.0)),
    )
    rows = [
        "| Other trim | 25–50 Hz | 50–250 Hz | 250–1250 Hz | Total | Recombined |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    changes = []
    for label, off, on in pairs:
        delta = _carpet_level_change(off, on)
        changes.append(delta[2])
        cells = " | ".join(f"{x:+.1f}" for x in delta[:4])
        rows.append(f"| {label} | {cells} | {delta[4]:+.3f} |")
    # Difference between the two IP effects on the high-band carpet change.
    empty, ip, seats, both = changes
    contrast = (both - seats) - (ip - empty)
    margin = 8 * 0.05
    rows += [
        "",
        f"250–1250 Hz interaction {contrast:+.1f} dB, "
        f"rounding interval [{contrast - margin:+.1f}, {contrast + margin:+.1f}] dB.",
    ]
    return "\n".join(rows)


def assembly_comparison(profile: MaterialProfile) -> str:
    """Compare diffuse third octaves with assemblies in the reverberation chamber."""
    return _trim_bands(
        profile, ("headliner", "door_panel", "dashboard_trim"), (500, 1000, 2000), diffuse=True
    )


def _panel_models(profile: MaterialProfile) -> dict[str, MikiModel | JCALModel]:
    """Yang et al., sample 12. Use Table 1 thickness and intact Table 2 fits."""
    headliner = profile.surfaces["headliner"].model
    if not isinstance(headliner, MikiModel):
        raise ValueError("expected the illustrative Miki headliner")
    return {
        "Example": headliner,
        "JCAL direct": JCALModel(0.998, 14535, 1, 76e-6, 383e-6, 0.01427, 4.03e-9),
        "JCAL reverse": JCALModel(0.998, 15004, 1, 87e-6, 159e-6, 0.01427, 3.58e-9),
    }


def panel_comparison() -> str:
    rows = [
        "| Rigid-backed prediction | 1 kHz | 2 kHz | 4 kHz |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, model in _panel_models(load_material_profile(EXAMPLE)).items():
        alpha = model.absorption([1000, 2000, 4000])
        rows.append(f"| {label} | " + " | ".join(f"{x:.4f}" for x in alpha) + " |")
    return "\n".join(rows)


def _roof_reactance_bound(
    layer: MikiModel | JCALModel, z: NDArray[np.complex128], error: float, plane_m: float
) -> float:
    """Upper bound on Im(L₂ − 2L₁) for normalized loads behind the exposed layer."""
    air = Air()
    f = np.array([1000.0, 2000.0])
    k = 2 * np.pi * f / air.c0
    # Cover each reading square with disks. Keep both bands in the same
    # plane interval and cover its whole two-way phase arc by a chord bound.
    n = 32
    mid = np.arange(1 - n, n, 2) / n
    offsets = error * (mid[:, None] + 1j * mid).reshape(-1, 1)
    center, radius = _reading_disk(z + offsets, np.sqrt(2) * error / n)
    plane = plane_m * mid[:, None, None] if plane_m else 0.0
    radius = radius + 2 * abs(center) * np.sin(k * plane_m / n)
    center = center * np.exp(2j * k * plane)

    # Invert R = (aL + b)/(cL + d) on each disk, retaining its full radius.
    a, b, c, d = _transfer((layer,), f, air).reshape(2, 4).T
    u, v = b - d * center, c * center - a
    den = abs(v) ** 2 - abs(c * radius) ** 2
    if not np.all(den > 0):
        raise ValueError("reflection disk includes the rigid-load pole")
    x = (u * v.conj() + d * c.conj() * radius**2).imag / den
    spread = abs(a * d - b * c) * radius / den
    low = (x - spread)[..., 0].min(axis=-1)
    high = (x + spread)[..., 1].max(axis=-1)
    return float(np.max(high - 2 * low))


def roof_support_comparison(profile: MaterialProfile) -> str:
    """A single mass over a short rigid-backed gap requires X₂ − 2X₁ ≥ √3."""
    profile.check_source_bands("headliner", [1000, 2000], include_scattering=False)
    rows = [
        "| Facing | Nominal | ±0.3 | ±0.5 | ±0.3 and ±1 mm | ±0.5 and ±1 mm |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    cases = ((0, 0), (0.3, 0), (0.5, 0), (0.3, 0.001), (0.5, 0.001))
    for label, model in _panel_models(profile).items():
        bounds = [_roof_reactance_bound(model, ROOF_Z, e, plane) for e, plane in cases]
        rows.append(
            f"| {label} | " + " | ".join(f"{np.ceil(100 * x) / 100:.2f}" for x in bounds) + " |"
        )
    return "\n".join(rows)


def pet_headliner_comparison(profile: MaterialProfile) -> str:
    """Schulz & Andrä (2004), Table 1. Compare rigid-backed normal reflections."""
    layers = PET_HEADLINER
    depth = sum(layer.thickness for layer in layers)
    resistance = sum(layer.flow_resistivity * layer.thickness for layer in layers)
    air = Air()
    hz = [2000, 4000, 6000]
    reflections = {}
    for label, model in (
        ("Decoration first", PorousStack(layers)),
        ("Base first", PorousStack(layers[::-1])),
        ("Single layer", MikiModel(resistance / depth, depth)),
        ("Example", profile.surfaces["headliner"].model),
    ):
        z = model.surface_impedance(hz, air=air)
        reflections[label] = (z - air.z0) / (z + air.z0)

    rows = [
        "| Rigid backing | Hz | Normal α | Pressure reflection R | Distance from decoration first |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, reflection in reflections.items():
        difference = np.abs(reflection - reflections["Decoration first"])
        for f, r, delta in zip(hz, reflection, difference, strict=True):
            rows.append(f"| {label} | {f} | {1 - abs(r) ** 2:.4f} | {r:.4f} | {delta:.4f} |")
    return "\n".join(rows)


def _polyester_reflections(gap_m: float) -> tuple[complex, NDArray[np.complex128]]:
    """Zhao (doi:10.25439/rmt.30383722), sample H at 1 kHz. Both reflections are predictions."""
    air = Air()
    k0 = 2 * np.pi * 1000 / air.c0
    panel = JCAModel(0.999, 45065, 1.182, 58e-6, 169e-6, 0.015)  # Table 4.2
    z = PorousStack((panel,), air_gap=gap_m).surface_impedance([1000], air=air)[0]
    jca = (z - air.z0) / (z + air.z0)

    # Fig. 4.5(h), Song_L. Nominal plot reading followed by 16 sensitivity cases.
    x, y, a, b = np.array([(0,) * 4, *product((-0.1, 0.1), repeat=4)]).T
    zc = 2.8 - 1.55j + x + 1j * y  # Zc / Z0
    phase = k0 * panel.thickness * (2.1 - 1.35j + a + 1j * b)
    c, s = np.cos(phase), 1j * np.sin(phase)
    # Propagate (pressure, Z0 × velocity) from the rigid wall, including zero gap.
    p, u = np.cos(k0 * gap_m), 1j * np.sin(k0 * gap_m)
    p, u = c * p + s * zc * u, s * p / zc + c * u
    return jca, (p - u) / (p + u)


def polyester_comparison() -> str:
    """Compare the four rigidly terminated cavities in §4.5.2 at normal incidence."""
    rows = [
        "| Gap (mm) | JCA α | Song_L α | ‖ΔR‖ | Δφ (°) | ‖ΔR‖ at corners | Δφ at corners (°) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mm in (0, 15, 30, 45):
        jca, song = _polyester_reflections(mm / 1000)
        delta = abs(song - jca)
        angle = np.angle(song / jca, deg=True)
        rows.append(
            f"| {mm} | {1 - abs(jca) ** 2:.3f} | {1 - abs(song[0]) ** 2:.3f} | "
            f"{delta[0]:.3f} | {angle[0]:+.1f} | [{delta[1:].min():.3f}, {delta[1:].max():.3f}] | "
            f"[{angle[1:].min():+.1f}, {angle[1:].max():+.1f}] |"
        )
    return "\n".join(rows)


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


def _unused_source_id(base: MaterialProfile, preferred: str) -> str:
    """Keep existing citations intact when adding an experimental construction."""
    while preferred in base.sources:
        preferred += "_"
    return preferred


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


def cabin_angle_comparison(profile: MaterialProfile) -> str:
    """Check whether varying incidence could reach the in-car estimates in SAE 2009-01-2170."""
    centers = (500, 630, 1000, 2000)
    offsets = np.exp2(np.linspace(-1 / 6, 1 / 6, 129))
    rows = [
        "| Surface | Center (Hz) | Normal α | Diffuse α | Largest sampled α over angles |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, tag, candidate, bands in (
        ("Headliner", "headliner", profile, centers),
        ("Leather seat", "seat_leather", profile, centers),
        ("Side glass", "glass_side_rear", profile, centers),
        # The 500 Hz third octave extends below the cutout source band.
        ("Leather cutout", "seat_leather", seat_cutouts(profile), centers[1:]),
    ):
        model = candidate.surfaces[tag].model
        for center in bands:
            f = center * offsets
            candidate.check_source_bands(tag, f, include_scattering=False)
            z = model.surface_impedance(f) / Air().z0
            # The sign of dα/du is the sign of 1 - u²|z|² for u = cos(theta).
            u = np.minimum(1, 1 / np.abs(z))
            peak = np.max(4 * u * z.real / np.abs(1 + u * z) ** 2)
            normal = model.absorption([center])[0]
            diffuse = model.diffuse_absorption([center])[0]
            rows.append(f"| {label} | {center} | {normal:.3f} | {diffuse:.3f} | {peak:.3f} |")
    return "\n".join(rows)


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
        rows = [
            "carpet.model.air_gap,carpet.model.layers.0.thickness,"
            "carpet.model.layers.0.flow_resistivity"
        ]
        for (label, sigma), profile in zip(CARPETS, bounds.profiles, strict=True):
            rows.append(f"{gap_m:.3f},{CARPET_THICKNESS_M},{sigma}")
            payload = json.dumps(profile.to_dict(), allow_nan=False, sort_keys=True, indent=2)
            (folder / f"{label}.json").write_text(payload + "\n", encoding="utf-8", newline="\n")
            _, direct, cavity = CARPET_TUBE[label]
            points = zip(CARPET_GRID, cavity if gap_m else direct, strict=True)
            intervals = ["Hz,alpha_min,alpha_max"]
            intervals.extend(f"{hz},{a - 0.02:.2f},{a + 0.02:.2f}" for hz, a in points)
            (folder / f"{label}.csv").write_text(
                "\n".join(intervals) + "\n", encoding="utf-8", newline="\n"
            )
        (folder / "allowed.csv").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    (output / "README.txt").write_text(
        """CabinRIR carpet comparisons

Pair each C3, C4 or C5 JSON with its CSV in the same directory. Use allowed.csv
for draws at that mounting only (gap and thickness in m, resistivity in Pa·s/m²).
The table checks combinations. It gives no population weights.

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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-carpets",
        type=Path,
        action="append",
        metavar="DIR",
        help="write C3–C5 profiles and comparison CSVs to a new directory instead of the report",
    )
    parser.add_argument("--jute-csv", type=Path, help="numeric S1 Data cells A3:D2878, no headers")
    parser.add_argument(
        "--cabin",
        action="store_true",
        help="include hatchback and sedan comparisons (geometry extra)",
    )
    args = parser.parse_args(argv)
    if args.export_carpets:
        if len(args.export_carpets) != 1 or args.cabin or args.jute_csv:
            parser.error("use --export-carpets once, without --cabin or --jute-csv")
        try:
            export_carpets(args.export_carpets[0])
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return

    from _apparel import knit_comparison
    from _headliner import headliner_comparison
    from _pet_roof import roof_comparison

    example = load_material_profile(EXAMPLE)
    print(cabin_trim_bands(example))
    print("\n" + installed_gap_comparison(example))
    print("\n" + roof_support_comparison(example))
    print("\n" + installed_carpet_comparison())
    print("\n" + assembly_comparison(example))
    print("\n" + cabin_angle_comparison(example))
    print("\n" + panel_comparison())
    print("\n" + polyester_comparison())
    print("\n" + pet_headliner_comparison(example))
    print("\n" + headliner_comparison())
    print("\n" + roof_comparison())
    print("\n" + seat_comparison())
    print("\n" + installed_seat_comparison())
    print("\n" + pad_comparison())
    print("\n" + trim_comparison())
    print("\n" + stack_comparison())
    print("\n" + floor_barrier_comparison())
    print("\n" + carpet_comparison())
    print("\n" + carpet_gap_comparison())
    print("\n" + carpet_angle_comparison())
    print("\n" + facing_comparison())
    print("\n" + textile_comparison())
    print("\n" + scarf_comparison())
    print("\n" + knit_comparison(example))
    print("\n" + sheet_comparison())
    if args.cabin:
        try:
            print("\n" + cabin_comparison())
            print("\n" + sedan_trim_comparison())
        except ImportError as exc:
            parser.error(f'{exc}. Install with python -m pip install -e ".[geometry]"')
    if args.jute_csv:
        try:
            print("\n" + jute_comparison(args.jute_csv))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
