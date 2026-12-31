"""Direct and rigid-image checks for one directional endpoint at a time."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import check_free_field as free
import numpy as np
from _rigid_box import check_floor

from cabinrir.solvers import _pffdtd_cpu as cpu
from cabinrir.solvers.wave_gradient import Endpoint, _centered_gradient, _probes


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
    r = np.linalg.norm(vectors, axis=1)
    if records.shape != (len(r), 7, len(t)) or not (h > 0 and np.all(r > h)):
        raise ValueError("expected seven probes per path beyond one grid step")
    if not len(r) or abs(vectors[0, 2]) != r[0]:
        raise ValueError("expected an axial first path for the rear cardioid")
    # Normalize all seven spectra by the SAME center monopole, preserving spatial differences.
    kernel = np.exp(-2j * np.pi * np.outer(t, f))
    k = 2 * np.pi * f / cpu.C0
    spectrum = drive @ kernel
    reference = spectrum * np.exp(-1j * np.outer(r, k)) / (4 * np.pi * r[:, None])
    tail = t > free.DURATION - 0.00035
    if not tail.any() or np.any(drive[tail]) or not np.all(abs(spectrum) > 0.19):
        raise ValueError("invalid support or weak drive")
    values = records @ kernel / reference[:, None, :]
    change = records[..., tail] @ kernel[tail] / reference[:, None, :]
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


def pattern_report(
    room: Any, grid: Any, scene: Any, ppw: int, t: np.ndarray, drive: np.ndarray
) -> str:
    """One forward and two reciprocal drives, each repeated with and without the floor."""
    from fdtd.sim_mats import SimMats

    s, r = room.Sxyz, room.Rxyz
    batches = []
    for source, targets in [(s[0], r), (r[0], s), (r[1], s)]:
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
