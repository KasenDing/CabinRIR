"""Check a pinned PFFDTD CPU engine against the plane-wave diagnostic in an empty sedan."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from check_wave_grid import DIRECTIONS, FREQUENCIES_HZ, RESOLUTIONS, coupling, wave_vectors

from cabinrir.solvers import _pffdtd_cpu as cpu


def sample_corners(eng: Any, ids: np.ndarray) -> np.ndarray:
    """Recover the receiver map through actual samples of individual corner impulses."""
    if ids.ndim != 2 or ids.shape[1] != 8 or np.unique(ids).size != ids.size:
        raise ValueError("the receiver probe requires disjoint eight-corner stencils")
    # The engine records u1 before each update. Overwrite every monitor
    # corner each time so the propagated field cannot contaminate the probe.
    for step, basis in enumerate(np.eye(ids.size), start=2):
        eng.u1.flat[ids.ravel()] = basis
        eng.run_steps(step, 1)
    measured = cpu.receiver_signals(eng)[:, 2 : 2 + ids.size].reshape(len(ids), len(ids), 8)
    expected = np.eye(len(ids))[:, :, None] * eng.out_alpha[:, None, :]
    if not np.array_equal(measured, expected):
        raise ValueError("receiver corner weights or channel order changed")
    rows = np.arange(len(ids))
    return measured[rows, rows]


def verify_update(
    first: np.ndarray, second: np.ndarray, source_gain: np.ndarray, scale: float, dt: float
) -> float:
    """Check both absolute injection and the interior recurrence at every frequency."""
    if (
        not np.isfinite(scale)
        or scale <= 0
        or not np.isfinite(first).all()
        or not np.all(np.abs(first) > 0)
        or not np.allclose(first / scale, source_gain, atol=1e-12, rtol=0)
    ):
        raise ValueError("incorrect source scaling or interpolation")
    error = np.max(np.abs(second / first - 2 * np.cos(2 * np.pi * FREQUENCIES_HZ * dt)))
    if not np.isfinite(error) or error > 1e-12:
        raise ValueError("second interior update disagrees with the stencil")
    return float(error)


def coordinates(grid: Any, ids: np.ndarray) -> np.ndarray:
    ijk = np.unravel_index(ids, grid.Nxyz)
    return np.column_stack([v[i] for v, i in zip((grid.xv, grid.yv, grid.zv), ijk, strict=True)])


def probe(room: Any, ppw: int, fcc: bool) -> str:
    """Compare a unit impulse and the receiver readout, keeping physical points fixed."""
    k = wave_vectors(ppw, fcc=fcc)
    grid, scene, materials, dt = cpu.voxelize(room, ppw, fcc, None)
    source = room.Sxyz[0]
    com = cpu.prepare_points(grid, scene, source, room.Rxyz, fcc=fcc)
    out_ids = com.out_ixyz.copy()  # The upstream writer flattens these rows.
    com.prepare_source_signals((2 + out_ids.size) * dt, sig_type="impulse")
    eng = cpu.load_engine(com, ppw, fcc, room.mat_str, materials, energy_on=False)
    edge = grid.h * (2 if fcc else 1)

    def reference(point: np.ndarray, ids: np.ndarray) -> np.ndarray:
        low = coordinates(grid, ids).min(axis=0)
        return coupling(k, np.clip((point - low) / edge, 0, 1), edge)

    def project(step: int) -> np.ndarray:
        eng.run_steps(step, 1)
        ids = np.flatnonzero(eng.u1)
        if np.intersect1d(ids, scene.bn_ixyz).size:
            raise ValueError("impulse reached a boundary before the interior check")
        offsets = coordinates(grid, ids) - source
        return np.exp(1j * (k @ offsets.T)) @ eng.u1.flat[ids]

    first, second = project(0), project(1)
    scale = (cpu.C0 * dt) ** 2 / (grid.h**3 * (2 if fcc else 1))
    error = verify_update(first, second, reference(source, com.in_ixyz), scale, dt)
    gains = [first / scale]
    weights = sample_corners(eng, out_ids)
    for point, ids, w in zip(room.Rxyz, out_ids, weights, strict=True):
        offsets = coordinates(grid, ids) - point
        gain = np.exp(-1j * (k @ offsets.T)) @ w
        if not np.allclose(gain, reference(point, ids).conj(), atol=1e-12, rtol=0):
            raise ValueError("receiver gain or phase mismatch")
        gains.append(gain)

    label = "FCC" if fcc else "Cartesian"
    excess = np.linalg.norm(k[:, -1], axis=-1) - 2 * np.pi * FREQUENCIES_HZ[-1] / cpu.C0
    rows = [f"Verified {label} {ppw} PPW, maximum update error {error:.3g}"]
    for i, name in enumerate(DIRECTIONS):
        levels = " | ".join(f"{20 * np.log10(abs(g[i, -1])):.3f}" for g in gains)
        rows.append(f"| {label} | {ppw} | {name} | {excess[i]:.6f} | {levels} |")
    return "\n".join(rows)


def run(path: Path, ppw: int, fcc: bool) -> str:
    """Run only the empty sedan example, in a fresh voxelizer workspace."""
    path = path.resolve(strict=True)
    with cpu.scratch_directory():
        room = cpu.read_scene(path)
        if (
            room.tris.shape != (52, 3)
            or not np.isclose(-room.vol, 3.5382714101470545, rtol=1e-10, atol=0)
            or not np.array_equal(room.Sxyz, [[1.20, -0.01, 0.61]])
            or not np.array_equal(room.Rxyz, [[1.32, 0.04, 0.60], [1.00, -0.07, 0.60]])
        ):
            raise ValueError("expected the empty sedan from docs/specs/wave_grid.md")
        return probe(room, ppw, fcc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="freshly exported empty sedan JSON")
    parser.add_argument("--ppw", type=int, nargs="+", choices=RESOLUTIONS, default=[8])
    args = parser.parse_args()
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    for resolution in sorted(set(args.ppw)):
        for use_fcc in (False, True):
            print(run(args.scene, resolution, use_fcc), flush=True)
