"""In-car observations, mounting sensitivity and assembled panels."""

import numpy as np
from numpy.typing import NDArray

from cabinrir.materials import (
    Air,
    JCALModel,
    MaterialProfile,
    MikiModel,
    PorousStack,
    load_material_profile,
)
from cabinrir.materials._backing import _transfer, backing_errors

from . import DEFAULT_PROFILE, EXAMPLE
from .roof import _panel_models
from .seats import seat_cutouts

# Aretz (2012), Fig. 9.11, red dashed in-car Z/Z0 at 1 and 2 kHz.
ROOF_Z = np.array([3.4 - 4.4j, 0.6 - 2.4j])


def _trim_bands(
    profile: MaterialProfile,
    tags: tuple[str, ...],
    centers: tuple[int, ...],
    *,
    width: str,
    incidence: str,
) -> str:
    """Check complete ideal bands, keeping center values distinct from band averages."""
    column = "Diffuse α" if incidence == "diffuse" else "α"
    rows = [
        f"| Example | Center (Hz) | {column} at center | Sampled minimum | Sampled maximum |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for tag in tags:
        for center in centers:
            f, alpha = profile.sample_absorption_band(tag, center, width=width, incidence=incidence)
            rows.append(
                f"| {tag} | {center} | {alpha[len(f) // 2]:.3f} | "
                f"{alpha.min():.3f} | {alpha.max():.3f} |"
            )
    return "\n".join(rows)


def cabin_trim_bands(profile: MaterialProfile) -> str:
    """Compare octave bands at normal incidence with the in-car measurements."""
    return _trim_bands(
        profile,
        ("carpet", "headliner"),
        (500, 1000, 2000, 4000),
        width="octave",
        incidence="normal",
    )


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
        profile,
        ("headliner", "door_panel", "dashboard_trim"),
        (500, 1000, 2000),
        width="third-octave",
        incidence="diffuse",
    )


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


def cabin_angle_comparison(profile: MaterialProfile) -> str:
    """Check whether varying incidence could reach the in-car estimates in SAE 2009-01-2170."""
    centers = (500, 630, 1000, 2000)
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
            f, alpha = candidate.sample_absorption_band(
                tag, center, width="third-octave", incidence="normal"
            )
            peak = candidate.absorption_range(tag, f)[:, 1].max()
            normal = alpha[len(f) // 2]
            diffuse = model.diffuse_absorption([center])[0]
            rows.append(f"| {label} | {center} | {normal:.3f} | {diffuse:.3f} | {peak:.3f} |")
    return "\n".join(rows)


def front_trim_comparison(profile: MaterialProfile) -> str:
    """Test an assumed 75° limit for the Passat dashboard and seat comparisons."""
    rows = ["| Example, 0–75° | 500 Hz | 1000 Hz | 2000 Hz |", "| --- | ---: | ---: | ---: |"]
    for tag in ("dashboard_trim", "seat_fabric", "seat_leather"):
        cells = []
        for center in (500, 1000, 2000):
            f, _ = profile.sample_absorption_band(
                tag, center, width="third-octave", incidence="normal"
            )
            low, high = profile.absorption_range(tag, f, max_angle_deg=75).T
            cells.append(f"{low.min():.3f}–{high.max():.3f}")
        rows.append(f"| {tag} | " + " | ".join(cells) + " |")
    # Treble, Passat study, Fig. 6. Use the closest dashboard readings,
    # widening both toward each other by 0.03 for graph reading.
    alpha = np.array([0.15 + 0.03, 0.63 - 0.03])
    q = alpha / (1 + np.sqrt(1 - alpha)) ** 2
    angle = np.degrees(np.arccos(q[0] / q[1]))
    rows += ["", f"To span α ≤ 0.18 and α ≥ 0.60, a fixed resistance needs angles ≥ {angle:.2f}°."]
    return "\n".join(rows)


def default_profile_comparison() -> str:
    """Compare default_automotive_materials.json against illustrative_cabin.json and in-car data."""
    air = Air()
    example = load_material_profile(EXAMPLE)
    default = load_material_profile(DEFAULT_PROFILE)
    hz = [500, 1000, 2000]
    # Aretz (2012) Figs. 9.8 and 9.11, approximate in-car normalized Z/Z0 at 1 kHz.
    targets = {
        "carpet": (1.7 - 3.3j, (0.17, 0.27, 0.44)),
        "headliner": (ROOF_Z[0], (0.28, 0.38, 0.58)),
    }
    rows = [
        "| Surface | Profile | 500 Hz α | 1 kHz α | 2 kHz α | 1 kHz Z/Z₀ | 1 kHz |ΔR| vs car |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, (z_car, pyzik) in targets.items():
        r_car = (z_car - 1) / (z_car + 1)
        for label, profile in (("Illustrative", example), ("Default", default)):
            profile.check_source_bands(tag, hz, include_scattering=False)
            model = profile.surfaces[tag].model
            alpha = model.absorption(hz, air=air)
            z_norm = model.surface_impedance([1000], air=air)[0] / air.z0
            r_pred = (z_norm - 1) / (z_norm + 1)
            rows.append(
                f"| {tag} | {label} | {alpha[0]:.3f} | {alpha[1]:.3f} | {alpha[2]:.3f} | "
                f"{z_norm.real:.2f}{z_norm.imag:+.2f}j | {abs(r_pred - r_car):.4f} |"
            )
        rows.append(
            f"| {tag} | Pyzik / Aretz ref | {pyzik[0]:.2f} | {pyzik[1]:.2f} | {pyzik[2]:.2f} | "
            f"{z_car.real:.1f}{z_car.imag:+.1f}j | — |"
        )
    return "\n".join(rows)


def tables() -> tuple[str, ...]:
    example = load_material_profile(EXAMPLE)
    return (
        cabin_trim_bands(example),
        installed_gap_comparison(example),
        roof_support_comparison(example),
        installed_carpet_comparison(),
        assembly_comparison(example),
        cabin_angle_comparison(example),
        front_trim_comparison(example),
        default_profile_comparison(),
    )
