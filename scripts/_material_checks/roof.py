"""Headliner layers, orientation, backing and air spaces."""

from itertools import product

import numpy as np
from numpy.typing import NDArray

from cabinrir.materials import (
    Air,
    JCALModel,
    JCAModel,
    MaterialProfile,
    MikiModel,
    PorousStack,
    load_material_profile,
)
from cabinrir.materials._backing import absorption_limits
from cabinrir.materials.randomizer import _load_for_surface

from . import EXAMPLE
from .pet_roof import roof_comparison

# Schulz & Andrä, CFA/DAGA 2004, Table 1. Assume the decoration faces the cabin.
PET_HEADLINER = (
    MikiModel(flow_resistivity=48_000, thickness=0.003),
    MikiModel(flow_resistivity=132_000, thickness=0.0035),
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


def headliner_comparison() -> str:
    """Andrä et al. (2009), Table 2. Vary the load after the screen or after both foams."""
    grid = [500, 700, 800, 1000, 2000]
    donor = EXAMPLE.parents[1] / "examples/layered_headliner.json"
    checked = _load_for_surface(donor, "headliner")
    checked.check_source_bands("headliner", grid, include_scattering=False)
    stack = checked.surfaces["headliner"].model
    assert isinstance(stack, PorousStack)
    front = absorption_limits(stack.layers[:2], grid, air=Air(), incidence="normal")
    full = absorption_limits(stack.layers, grid, air=Air(), incidence="normal")
    rows = [
        "| Hz | α, rigid wall | α range, load after screen | α range, load after both foams |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for hz, rigid, (a, b), (c, d) in zip(grid, stack.absorption(grid), front, full, strict=True):
        rows.append(f"| {hz} | {rigid:.4f} | {a:.4f}–{b:.4f} | {c:.4f}–{d:.4f} |")
    return "\n".join(rows)


def tables() -> tuple[str, ...]:
    example = load_material_profile(EXAMPLE)
    return (
        panel_comparison(),
        polyester_comparison(),
        pet_headliner_comparison(example),
        headliner_comparison(),
        roof_comparison(),
    )
