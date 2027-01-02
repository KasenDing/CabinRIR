"""Compare isolated rigid planes at the occupied hatchback glass and seat."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _rigid_plane import COURANT, free_record, records

from archive.check_free_field import pulse
from archive.check_reflection_links import OVERLAP_HZ, endpoint_ratio, hit_radius, read_export
from cabinrir.solvers._pffdtd_cpu import C0, FMAX

DIP = np.flatnonzero(OVERLAP_HZ == 1524).item()


def stencil(x: np.ndarray, origin: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    grid = (x - origin) / h
    corners = np.floor(grid) + np.indices((2, 2, 2)).reshape(3, -1).T
    return origin + h * corners, np.prod(1 - abs(grid - corners), axis=1)


def spectrum_ratio(
    t: np.ndarray, drive: np.ndarray, pressure: np.ndarray, distance: float, coupling: np.ndarray
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Relative to the driven corner sum. Check every cut from 14 to 18 ms."""
    kernel = np.exp(-2j * np.pi * np.outer(t, OVERLAP_HZ))
    reference = (
        (drive @ kernel)
        * coupling
        * np.exp(-2j * np.pi * OVERLAP_HZ * distance / C0)
        / (4 * np.pi * distance)
    )
    if not np.all(abs(reference) > 1e-6) or not np.isfinite(pressure).all():
        raise ValueError("weak reference or invalid pressure")
    ratio = pressure @ kernel / reference
    tail = t >= 0.014
    if not tail.any() or drive[tail].any():
        raise ValueError("cannot check capture length")
    # Removing one more sample at a time tests every earlier rectangular window.
    removed = np.cumsum((pressure[tail, None] * kernel[tail])[::-1], axis=0) / reference
    dip = np.r_[ratio[DIP], ratio[DIP] - removed[:, DIP]]
    if not np.all(abs(dip) > 1e-6):
        raise ValueError("weak pressure at the dip frequency")
    phase = np.angle(dip)
    return ratio, np.max(abs(removed)), (phase.min(), phase.max())


def ray_step(direction: np.ndarray, kh: np.ndarray) -> np.ndarray:
    """Cartesian phase per step for group velocity along the unit ray."""
    if (
        direction.shape != (3,)
        or not np.isclose(direction @ direction, 1, rtol=0, atol=1e-12)
        or kh.ndim != 1
        or not kh.size
        or not np.all((kh > 0) & (COURANT * kh < np.pi))
    ):
        raise ValueError("expected a unit ray and a temporal frequency below Nyquist")

    # On the low branch, sin(q) is parallel to group velocity. Increase the
    # common scale until the spatial symbol matches the native clock.
    target = (2 * np.sin(COURANT * kh / 2) / COURANT) ** 2
    scaled = direction / np.max(abs(direction))
    if np.any(target >= 2 * np.sum(1 - np.sqrt(1 - scaled**2))):
        raise ValueError("outside the low Cartesian branch")
    lo = np.zeros_like(target)
    hi = np.ones_like(target)
    for _ in range(55):
        mid = (lo + hi) / 2
        q = np.arcsin(mid[:, None] * scaled)
        below = 4 * np.sum(np.sin(q / 2) ** 2, axis=1) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.arcsin(lo[:, None] * scaled)


def propagation_phase(offset: np.ndarray, h: float) -> np.ndarray:
    """Signed pressure phase relative to continuum propagation on the same leg."""
    distance = np.linalg.norm(offset)
    if not np.isfinite(distance) or distance <= 0 or not np.isfinite(h) or h <= 0:
        raise ValueError("expected positive finite distance and grid step")
    kh = (2 * np.pi * h / C0) * OVERLAP_HZ
    q = ray_step(offset / distance, kh)
    return (kh * distance - q @ offset) / h


def phase_row(
    ppw: int,
    tag: str,
    path: str,
    predicted: np.ndarray,
    ratio: np.ndarray,
    limits: tuple[float, float],
) -> str:
    """Subtract the phase estimate on the same branch for all capture lengths."""
    if not np.all(np.isfinite(ratio) & (abs(ratio) > 1e-6)):
        raise ValueError("weak or invalid pressure in the overlap band")
    residual = np.angle(ratio * np.exp(-1j * predicted))
    low, high = np.asarray(limits) - predicted[DIP]
    if not -np.pi < low <= high < np.pi:
        raise ValueError("phase range crosses the branch cut")
    return (
        f"| {ppw} | {tag} | {path} | {predicted[DIP]:+.4f} | {np.angle(ratio[DIP]):+.4f} "
        f"| {residual[DIP]:+.4f} | {low:+.4f} to {high:+.4f} | {abs(residual).max():.4f} |"
    )


def probe(
    s: np.ndarray,
    r: np.ndarray,
    lower: np.ndarray,
    p: np.ndarray,
    n: np.ndarray,
    ppw: int,
    tag: str,
    *,
    legs: bool,
) -> tuple[str, list[str]]:
    h = C0 / (FMAX * ppw)
    dt = COURANT * h / C0
    t = np.arange(int(np.ceil(0.018 / dt))) * dt
    drive = pulse(t)
    origin = lower - 3.5 * h
    a, w = stencil(s, origin, h)
    b, v = stencil(r, origin, h)
    direct = endpoint_ratio(s, r, a, b, w, v)
    image = endpoint_ratio(s, r, a, b, w, v, (p, n))
    hit_radius(a, b, p, n)

    length = np.linalg.norm(s - p) + np.linalg.norm(r - p)
    mirror = r - 2 * ((r - p) @ n) * n
    if not np.isclose(length, np.linalg.norm(s - mirror), atol=1e-10, rtol=0):
        raise ValueError("traced point does not match the specular path")

    dry, wall = records(s, r, origin, h, p, n, drive)
    back, reflected = records(r, s, origin, h, p, n, drive)
    isolated = wall - dry
    residuals = []
    for x, y in [(dry, back), (wall, reflected), (isolated, reflected - back)]:
        if not np.linalg.norm(x) > 0:
            raise ValueError("missing pressure record")
        residuals.append(np.linalg.norm(x - y) / np.linalg.norm(x))
    if not np.all(np.array(residuals) < 1e-9):
        raise ValueError("nonreciprocal plane check")

    free, free_cut, _ = spectrum_ratio(t, drive, dry, np.linalg.norm(r - s), direct)
    ratio, cut, phase_cut = spectrum_ratio(t, drive, isolated, length, image)
    row = (
        f"| {ppw} | {tag} | {np.angle(free[DIP]):+.4f} | {20 * np.log10(abs(ratio[DIP])):+.3f} "
        f"| {np.angle(ratio[DIP]):+.4f} | {abs(np.angle(ratio)).max():.4f} "
        f"| {abs(ratio - 1).max():.4f} | {max(cut, free_cut):.4f} "
        f"| {phase_cut[0]:+.4f} to {phase_cut[1]:+.4f} | {max(residuals):.2e} |"
    )

    controls = []
    if legs:
        predicted = np.zeros_like(OVERLAP_HZ, dtype=float)
        for path, start, end in (("M1 to hit", s, p), ("hit to S4", p, r)):
            estimate = propagation_phase(end - start, h)
            predicted += estimate
            c, u = stencil(start, origin, h)
            d, z = stencil(end, origin, h)
            coupling = endpoint_ratio(start, end, c, d, u, z)
            air = free_record(start, end, origin, h, drive)
            actual, _, limits = spectrum_ratio(t, drive, air, np.linalg.norm(end - start), coupling)
            controls.append(phase_row(ppw, tag, path, estimate, actual, limits))
        controls.append(phase_row(ppw, tag, "return", predicted, ratio, phase_cut))
    return row, controls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="output of check_reflection_links.py --export")
    parser.add_argument(
        "--legs", action="store_true", help="check propagation along each leg in free air"
    )
    args = parser.parse_args()
    path, patches = read_export(args.folder)
    room = json.loads(path.read_text(encoding="utf-8"))
    s, r = (np.array(room[k][0]["xyz"]) for k in ("sources", "receivers"))
    lower = np.vstack([m["pts"] for m in room["mats_hash"].values()]).min(axis=0)
    print(
        "| PPW | Plane | Air (rad) | Image (dB) | Image (rad) |"
        " Max phase | Max error | Cut | Phase range | Reverse |"
    )
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    controls = []
    for ppw in (10, 12):
        for patch in patches:
            point, normal = np.array(patch["point"]), np.array(patch["normal"])
            row, extra = probe(s, r, lower, point, normal, ppw, patch["tag"], legs=args.legs)
            print(row, flush=True)
            controls.extend(extra)
    if controls:
        print(
            "\n| PPW | Plane | Path | Predicted | Observed | Residual | Cut range | Max residual |"
        )
        print("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |")
        print("\n".join(controls))


if __name__ == "__main__":
    main()
