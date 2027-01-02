"""Simulate an axial pressure/velocity probe above one locally reacting infinite plane."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cabinrir.materials import Air, MaterialProfile, load_material_profile
from cabinrir.materials.library import _frequency_grid, _hz
from cabinrir.materials.models import _positive


@cache
def _rule(order: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return np.polynomial.legendre.leggauss(order)


def _reflected(kl: float, y: complex, order: int) -> tuple[complex, complex]:
    """Pressure and inward Z0 u, both relative to the rigid image pressure."""
    # On the deformed angular spectrum w = 1 - jt/(kL), the only pole in t
    # is below the integration path. Resolve its closest approach, then
    # double panel widths away from it. The remaining weight is exp(-t).
    pole = -1j * kl * (1 + y)
    center = min(64.0, max(0.0, pole.real))
    width = abs(center - pole)
    if not 0 < width < float("inf"):
        raise ValueError("cannot resolve angular spectrum")
    # Resolve the exponential even when the pole is far from the path.
    edges = [0.0, 8.0, 24.0, center, 64.0]
    while width < 64:
        if center > width:
            edges.append(center - width)
        if center + width < 64:
            edges.append(center + width)
        width *= 2
    bounds = np.unique(edges)
    nodes, weights = _rule(order)
    half = np.diff(bounds)[:, None] / 2
    t = bounds[:-1, None] + half * (1 + nodes)
    w = 1 - 1j * t / kl
    p = half * weights * np.exp(-t) * ((w - y) / (w + y))
    return complex(p.sum()), complex((-w * p).sum())


def apparent(k: float, y: complex, source_m: float, probe_m: float) -> tuple[complex, complex]:
    """Plane and single-image estimates from the same simulated p and inward Z0 u."""
    k = _positive("wavenumber", k)
    source_m = _positive("source height", source_m)
    probe_m = _positive("probe height", probe_m, allow_zero=True)
    if probe_m >= source_m:
        raise ValueError("probe height must be less than source height")
    if not np.isfinite(y) or (y != 0 and y.real <= 0):
        raise ValueError("expected positive conductance or the rigid limit")
    direct, image = source_m - probe_m, source_m + probe_m
    ks, kl = k * direct, k * image
    if not 0 < ks <= kl < float("inf"):
        raise ValueError("cannot resolve source or image distance")
    phase = np.exp(2j * k * probe_m)
    relative = (direct / image) / phase
    a, b = 1 + 1 / (1j * ks), 1 + 1 / (1j * kl)

    def estimates(order: int) -> tuple[complex, complex]:
        reflected_p, reflected_q = _reflected(kl, y, order)
        # Normalize both channels by the direct pressure. For the image
        # estimate cancel the direct field algebraically before division.
        p = 1 + relative * reflected_p
        q = a + relative * reflected_q
        plane = phase * (p - q) / (p + q)
        mirror = (a * reflected_p - reflected_q) / (b * p + q)
        return complex(plane), complex(mirror)

    coarse = estimates(16)
    fine = estimates(32)
    if not np.isfinite(fine).all() or not np.allclose(coarse, fine, rtol=0, atol=1e-10):
        raise ValueError("unresolved probe reflection")
    return fine


def report(
    profile: MaterialProfile,
    tag: str,
    frequencies: list[float],
    source_m: float,
    probe_m: float,
    air: Air,
) -> str:
    """Compare apparent reflections with the boundary's normal plane-wave reflection."""
    grid = _frequency_grid(frequencies)
    profile.check_source_bands(tag, grid, include_scattering=False)
    z0 = _positive("air.z0", air.z0)
    rows = [
        f"{tag} | Simulation only | Infinite local plane | exp(+jωt)",
        f"Source {source_m} m | Probe {probe_m} m | Air {air.rho0} kg/m³, {air.c0} m/s",
        "Hz | Re R | Im R | Re plane | Im plane | Plane error | Re image | Im image | Image error",
    ]
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        z = profile.surfaces[tag].model.surface_impedance(grid, air=air)
        for hz, impedance in zip(grid, z, strict=True):
            try:
                y = z0 / impedance
                target = (1 - y) / (1 + y)
                plane, image = apparent(2 * np.pi * hz / air.c0, y, source_m, probe_m)
            except (ArithmeticError, ValueError) as exc:
                raise ValueError(f"{tag} at {_hz(hz)} Hz ({exc})") from exc
            values = (
                target.real,
                target.imag,
                plane.real,
                plane.imag,
                abs(plane - target),
                image.real,
                image.imag,
                abs(image - target),
            )
            rows.append(" | ".join([_hz(hz), *(f"{x:.9g}" for x in values)]))
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("tag", help="Surface tag, e.g. headliner or carpet")
    parser.add_argument(
        "--heights-m",
        nargs=2,
        metavar=("SOURCE", "PROBE"),
        type=float,
        required=True,
        action="append",
        help="Both heights above the surface in metres",
    )
    parser.add_argument(
        "--frequencies", type=float, nargs="+", required=True, action="extend", metavar="HZ"
    )
    parser.add_argument("--air", type=float, nargs=2, metavar=("RHO0", "C0"), action="append")
    args = parser.parse_args()
    if len(args.heights_m) != 1 or (args.air and len(args.air) != 1):
        parser.error("specify --heights-m and --air at most once each")
    try:
        air = Air() if not args.air else Air(rho0=args.air[0][0], c0=args.air[0][1])
        profile = load_material_profile(args.profile)
        print(report(profile, args.tag, args.frequencies, *args.heights_m[0], air))
    except (ArithmeticError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
