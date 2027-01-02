"""Direct and rigid-image checks for one or two directional endpoints."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from _rigid_box import check_floor
from archive import check_free_field as free

from cabinrir.solvers import _pffdtd_cpu as cpu
from cabinrir.solvers.wave_gradient import Endpoint, _centered_gradient, _probes


def _spectra(
    t: np.ndarray, drive: np.ndarray, records: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize all probes by the same center monopole, preserving spatial differences."""
    f = free.FREQUENCIES
    kernel = np.exp(-2j * np.pi * np.outer(t, f))
    k = 2 * np.pi * f / cpu.C0
    spectrum = drive @ kernel
    reference = spectrum * np.exp(-1j * np.outer(r, k)) / (4 * np.pi * r[:, None])
    tail = t > free.DURATION - 0.00035
    if not tail.any() or np.any(drive[tail]) or not np.all(abs(spectrum) > 0.19):
        raise ValueError("invalid support or weak drive")
    reference = reference.reshape(len(r), *([1] * (records.ndim - 2)), -1)
    return records @ kernel / reference, records[..., tail] @ kernel[tail] / reference


def compare(
    t: np.ndarray,
    drive: np.ndarray,
    records: np.ndarray,
    vectors: np.ndarray,
    h: float,
    endpoint: Endpoint,
) -> tuple[np.ndarray, float, float]:
    """Vectors point from the differentiated endpoint toward its opposite point or image."""
    from cabinrir.rendering.wave_patterns import _first_order

    f = free.FREQUENCIES
    k = 2 * np.pi * f / cpu.C0
    r = np.linalg.norm(vectors, axis=1)
    if records.shape != (len(r), 7, len(t)) or not (h > 0 and np.all(r > h)):
        raise ValueError("expected seven probes per path beyond one grid step")
    if not len(r) or abs(vectors[0, 2]) != r[0]:
        raise ValueError("expected an axial first path for the rear cardioid")
    values, change = _spectra(t, drive, records, r)
    # The cardioid change is bounded by the larger change of its two components.
    sensitivity = max(abs(change[:, 0]).max(), abs(_centered_gradient(change, h)[:, 2] / k).max())

    p = values[None, :, 0]
    g = _centered_gradient(values, h)[None]
    z = vectors[:, 2] / r
    dipole = z[:, None] * (1 + 1 / (1j * np.outer(r, k)))
    errors = []
    rear = np.nan
    for alpha in (0.0, 0.5, 1.0):
        for sign in (-1, 1):
            axes = np.tile([0.0, 0.0, sign], (1 if endpoint == "source" else len(r), 1))
            actual = _first_order(p, g, f, axes, endpoint, alpha)[0]
            expected = alpha + (1 - alpha) * sign * dipole
            errors.append(abs(actual - expected).max())
            if alpha == 0.5 and sign * z[0] < 0:
                rear = abs(actual[0, 0])  # The axial R1 pair, 400 Hz, rear facing.
    maxima = np.max(np.reshape(errors, (3, 2)), axis=1)
    if not (np.all(maxima < 0.30) and sensitivity < 0.005 and np.isfinite(rear)):
        raise ValueError(f"pattern outside reference envelope {maxima=} {sensitivity=}")
    return maxima, float(rear), float(sensitivity)


def compare_pair(
    t: np.ndarray,
    drive: np.ndarray,
    records: np.ndarray,
    source: np.ndarray,
    receivers: np.ndarray,
    h: float,
    *,
    floor: bool,
) -> tuple[float, float, float]:
    """Peak paired dipole and cardioid errors, then the largest tail contribution."""
    from cabinrir.rendering.wave_patterns import _first_order_pair
    from cabinrir.solvers.wave_gradient import _paired_gradients

    mirror = np.array([1, 1, -1 if floor else 1])
    vectors = receivers - source * mirror
    r = np.linalg.norm(vectors, axis=1)
    if records.shape != (len(r), 7, 7, len(t)) or not (h > 0 and np.all(r > 2 * h)):
        raise ValueError("expected two seven-point stencils per path beyond two grid steps")
    # Stack the full record and the removed tail along the source axis.
    values = np.stack(_spectra(t, drive, records, r))
    gradients = _paired_gradients(values, h)
    f = free.FREQUENCIES
    n = vectors / r[:, None]
    x = cpu.C0 / (2j * np.pi * np.outer(r, f))
    axes = np.vstack((np.eye(3), -np.eye(3)))
    maxima = np.zeros(3)
    for qs, qr in product(axes, repeat=2):
        # Differentiate the image Green function. Reflect the source axis as well
        # as its position. The transverse term survives even if a and b vanish.
        a = (n @ (qs * mirror))[:, None]
        b = (n @ qr)[:, None]
        mixed = ((qs * mirror) @ qr) * x * (1 + x) - a * b * (1 + 3 * x + 3 * x**2)
        for i, alpha in enumerate((0.0, 0.5)):
            actual, tail = _first_order_pair(
                values[:, :, 0, 0],
                *gradients,
                f,
                np.tile(qs, (2, 1)),
                np.tile(qr, (len(r), 1)),
                alpha,
                alpha,
            )
            expected = mixed if alpha == 0 else (1 + (a - b) * (1 + x) + mixed) / 4
            maxima[i] = np.maximum(maxima[i], abs(actual - expected).max())
            maxima[2] = np.maximum(maxima[2], abs(tail).max())
    # On the 90 mm path, differencing exact pressures at 8 PPW already
    # gives a 1.35 dipole error in units of the omnidirectional pressure.
    if not (maxima[0] < 1.5 and maxima[1] < 0.4 and maxima[2] < 0.005):
        raise ValueError(f"paired pattern outside reference envelope {maxima=}")
    return tuple(maxima)


def pattern_report(
    room: Any,
    grid: Any,
    scene: Any,
    ppw: int,
    t: np.ndarray,
    drive: np.ndarray,
    *,
    paired: bool = False,
) -> str:
    """Repeat the same physical drives with and without the floor."""
    from fdtd.sim_mats import SimMats

    s, r = room.Sxyz, room.Rxyz
    batches = []
    drives = [(p, r) for p in _probes(s, grid.h)] if paired else [(s[0], r), (r[0], s), (r[1], s)]
    for source, targets in drives:
        points = _probes(targets, grid.h)
        n = len(points)
        monitors = np.vstack([points, points * [1, 1, -1]])
        com = cpu.prepare_points(grid, scene, source, monitors, fcc=False)
        # Reuse the two-receiver floor and shadow checks for every offset.
        for i in range(0, n, 2):
            pair = np.array([i, (i + 1) % n])
            ids = com.out_ixyz[np.r_[pair, pair + n]]
            check_floor(
                grid, scene, SimpleNamespace(in_ixyz=com.in_ixyz, out_ixyz=ids), len(t), False
            )
        batches.append(com)

    def capture() -> tuple[np.ndarray, np.ndarray]:
        data = [free.record(grid, com, drive, ppw, False) for com in batches]
        direct, shadow = np.concatenate([x.reshape(2, -1, 7, len(t)) for x in data], axis=1)
        return direct, shadow

    free.write_air(grid, False)
    air, image = capture()
    scene.save(Path.cwd())
    SimMats(Path.cwd()).package({}, room.mat_str, Path.cwd())
    box, shadow = capture()
    reflected = box - air
    if shadow.any() or not np.allclose(reflected, image, atol=1e-12, rtol=0):
        raise ValueError("invalid rigid image or shadow response")

    rows = []
    if paired:
        for name, traces in (("Direct", air), ("Floor", reflected)):
            records = traces.reshape(7, len(r), 7, len(t)).swapaxes(0, 1)
            d, c, tail = compare_pair(t, drive, records, s[0], r, grid.h, floor=name == "Floor")
            rows.append(f"| {ppw} | {name} | {d:.6f} | {c:.6f} | {tail:.2e} |")
        return "\n".join(rows)

    for endpoint, pair in (("receiver", slice(2)), ("source", slice(2, 4))):
        direct = r - s if endpoint == "source" else s - r
        # Direct bearings reverse. Both endpoints see their opposite image below the floor.
        mirror = direct.copy()
        mirror[:, 2] = -r[:, 2] - s[0, 2]
        for name, traces, vectors in (("Direct", air, direct), ("Floor", reflected, mirror)):
            (d, c, o), rear, tail = compare(t, drive, traces[pair], vectors, grid.h, endpoint)
            rows.append(
                f"| {ppw} | {endpoint} | {name} | {d:.6f} | {c:.6f} | {o:.6f} | {rear:.6f} | {tail:.2e} |"
            )
    return "\n".join(rows)
