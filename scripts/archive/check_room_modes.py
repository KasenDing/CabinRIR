"""Measure three axial and three tangential modes in a rigid Cartesian PFFDTD cavity."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _box_response import bipolar_response, check_trace, window_error
from _rigid_box import room_data
from check_pffdtd import reciprocity_db

from cabinrir.solvers import _pffdtd_cpu as cpu

FMAX_HZ = 500
LENGTHS_M = np.array([2.145, 1.4586, 1.1154])
LOWER_M = np.array([0, -LENGTHS_M[1] / 2, 0])
POINTS_M = LOWER_M + LENGTHS_M * np.array([[0.213, 0.253, 0.277], [0.691, 0.717, 0.722]])
MODES = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
CONTINUUM_HZ = cpu.C0 / 2 * np.linalg.norm(MODES / LENGTHS_M, axis=1)
FIRST = 4  # Grid index zero is 3.5 cells outside each lower wall.


def check_walls(grid: Any, scene: Any) -> np.ndarray:
    """Require six half-cell walls and exactly the links crossing them blocked."""
    cells = np.rint(LENGTHS_M / grid.h).astype(int)
    if not np.allclose(cells * grid.h, LENGTHS_M, rtol=0, atol=1e-12):
        raise ValueError("room lengths must be whole cell counts")
    for axis, start, n in zip((grid.xv, grid.yv, grid.zv), LOWER_M, cells, strict=True):
        expected = start + (np.arange(-1, n + 1) + 0.5) * grid.h
        actual = axis[FIRST - 1 : FIRST + n + 1]
        if not np.allclose(actual, expected, atol=1e-12, rtol=0):
            raise ValueError("expected half-cell walls")

    directions = np.repeat(np.eye(3, dtype=int), 2, axis=0)
    directions[1::2] *= -1
    if (
        not np.array_equal(scene.VV, directions)
        or scene.mat_bn.shape != scene.bn_ixyz.shape
        or not np.all(scene.mat_bn == -1)
    ):
        raise ValueError("expected rigid Cartesian boundary nodes")
    cpu.check_links(grid.Nxyz, scene.bn_ixyz, scene.adj_bn, directions)
    xyz = np.column_stack(np.unravel_index(scene.bn_ixyz, grid.Nxyz)) - FIRST

    def inside(points: np.ndarray) -> np.ndarray:
        return np.all((points >= 0) & (points < cells), axis=-1)

    open_links = inside(xyz)[:, None] == inside(xyz[:, None] + directions)
    # Opposite faces, with a blocked link in each direction across each face.
    nx, ny, nz = cells
    count = 4 * (nx * ny + nx * nz + ny * nz)
    if not np.array_equal(scene.adj_bn, open_links) or np.count_nonzero(~open_links) != count:
        raise ValueError("missing or unexpected wall links")
    return cells


def basis(cells: np.ndarray) -> np.ndarray:
    """Unit-norm cosine products over cell centers in C order."""
    cosines = np.cos(np.pi * (np.indices(cells) + 0.5) / cells[:, None, None, None])
    rows = np.stack([np.prod(cosines[m == 1], axis=0).ravel() for m in MODES])
    return rows * np.sqrt(2 ** MODES.sum(axis=1) / cells.prod())[:, None]


def measure(traces: np.ndarray, dt: float) -> tuple[np.ndarray, float]:
    """Infer the unforced recurrence coefficient without using predicted frequencies."""
    if (
        traces.ndim != 2
        or not traces.shape[0]
        or traces.dtype.kind not in "fiu"
        or traces.shape[1] < 5
        or not np.isfinite(traces).all()
        or not 0 < dt < np.inf
    ):
        raise ValueError("expected finite modal records and a positive clock")
    # Forcing occurs in updates 0 and 1. Fit a[n+1]+a[n-1] = b a[n] for n >= 2.
    center = traces[:, 2:-1]
    neighbors = traces[:, 1:-2] + traces[:, 3:]
    power = np.sum(center**2, axis=1)
    if not np.all(power > 0):
        raise ValueError("unexcited mode")
    b = np.sum(neighbors * center, axis=1) / power
    residual = np.linalg.norm(neighbors - b[:, None] * center, axis=1) / np.sqrt(power)
    if not np.all((abs(b) < 2) & (residual < 1e-10)):
        raise ValueError("modal recurrence failed")
    return np.arccos(b / 2) / (2 * np.pi * dt), float(residual.max())


def check_lossless(engine: Any) -> float:
    """Check work during excitation and conservation from the first undriven step."""
    cpu.check_balance(engine.H_tot, engine.E_lost, engine.E_in, 2)
    drift = np.max(abs(engine.H_tot[2:] / engine.H_tot[2] - 1))
    if engine.E_lost.any() or not drift < 1e-10:
        raise ValueError("expected lossless rigid cavity")
    return float(drift)


def check_frequencies(
    frequency: np.ndarray, cells: np.ndarray, courant: float, dt: float
) -> tuple[np.ndarray, float]:
    """Compare both directions to the cell-centered Neumann difference operator."""
    symbol = np.linalg.norm(np.sin(np.pi * MODES / (2 * cells)), axis=1)
    discrete = np.arcsin(courant * symbol) / (np.pi * dt)
    mismatch = np.max(abs(frequency - discrete))
    if frequency.shape != (2, len(MODES)) or not mismatch < 1e-8:
        raise ValueError("frequency disagrees with the rigid Cartesian stencil")
    return discrete, float(mismatch)


def voxelize(ppw: int) -> tuple[Any, Any, Any, np.ndarray]:
    """Build the same physical cavity with a different integer cell count."""
    from common.room_geo import RoomGeo
    from fdtd.sim_consts import SimConsts
    from fdtd.sim_mats import SimMats
    from voxelizer.cart_grid import CartGrid
    from voxelizer.vox_grid import VoxGrid
    from voxelizer.vox_scene import VoxScene

    root = Path.cwd()
    data = room_data()
    data["mats_hash"]["_RIGID"]["pts"] = list(product(*zip(LOWER_M, LOWER_M + LENGTHS_M)))
    data["sources"] = [{"xyz": POINTS_M[0].tolist()}]
    data["receivers"] = [{"xyz": POINTS_M[1].tolist()}]
    path = root / "room.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    room = RoomGeo(str(path))
    if room.Nmat or not np.isclose(-room.vol, LENGTHS_M.prod(), rtol=1e-12, atol=0):
        raise ValueError("expected an inward rigid box")

    sim = SimConsts(Tc=20, rh=50, fmax=FMAX_HZ, PPW=ppw, fcc=False)
    sim.save(root)
    grid = CartGrid(h=sim.h, offset=FIRST - 0.5, bmin=room.bmin, bmax=room.bmax, fcc=False)
    grid.save(root)
    voxels = VoxGrid(room, grid, Nh=10)
    voxels.fill(Nprocs=1)
    scene = VoxScene(room, grid, voxels, fcc=False)
    scene.calc_adj(Nprocs=1)
    cells = check_walls(grid, scene)
    scene.save(root)
    SimMats(root).package({}, room.mat_str, root)
    return sim, grid, scene, cells


def probe(ppw: int) -> np.ndarray:
    """Voxelize once, then swap the two physical points on the same grid."""
    sim, grid, scene, cells = voxelize(ppw)
    # Only fmax * PPW enters the clock. Express the same spacing for the 2 kHz helper.
    multiplier, remainder = divmod(FMAX_HZ * ppw, cpu.FMAX)
    if remainder:
        raise ValueError("grid spacing incompatible with the reference clock")
    interior = tuple(slice(FIRST, FIRST + n) for n in cells)
    projection = basis(cells)
    frequency = np.empty((2, len(MODES)))
    signals = []
    drift = residual = 0.0
    for i, (src, mic) in enumerate((POINTS_M, POINTS_M[::-1])):
        com = cpu.prepare_points(grid, scene, src, mic[None], fcc=False)
        com.prepare_source_signals(0.030, sig_type="impulse")
        # A bipolar pulse prevents the uniform mode from growing linearly.
        com.in_sigs[:, 1] = -com.in_sigs[:, 0]
        eng = cpu.load_engine(com, multiplier, False, [], {}, energy_on=True)
        traces = np.empty((len(MODES), eng.Nt))
        for n in range(eng.Nt):
            traces[:, n] = projection @ eng.u1[interior].ravel()
            eng.run_steps(n, 1)
        drift = max(drift, check_lossless(eng))
        signals.append(cpu.receiver_signals(eng))
        frequency[i], error = measure(traces, eng.Ts)
        residual = max(residual, error)

    expected, low, kept = bipolar_response(
        cells,
        (POINTS_M - LOWER_M) / grid.h,
        grid.h,
        sim.l,
        signals[0].shape[-1],
        2 * np.pi * FMAX_HZ * sim.Ts,
    )
    worst = max(check_trace(expected, signal[0]) for signal in signals)
    short = window_error(expected, low, sim.Ts, 0.015)
    long = window_error(expected, low, sim.Ts, 0.030)
    print(
        f"Full trace error {worst:.3e} | retaining {kept}/{cells.prod()} modes through "
        f"{FMAX_HZ} Hz | 40–400 Hz relative errors at 15 / 30 ms {short:.5f} / {long:.5f}"
    )
    reciprocal = reciprocity_db(signals[0][None], signals[1][None])
    discrete, mismatch = check_frequencies(frequency, cells, sim.l, sim.Ts)
    print(
        f"Cartesian {ppw} PPW at {FMAX_HZ} Hz | cells {cells.tolist()} | "
        f"reciprocity {reciprocal:.2f} dB | drift {drift:.3e} | "
        f"recurrence {residual:.3e} | discrete error {mismatch:.3e} Hz"
    )
    print("| Mode | Continuum Hz | Discrete Hz | Forward Hz | Reverse Hz |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for i, mode in enumerate(MODES):
        print(
            f"| {''.join(map(str, mode))} | {CONTINUUM_HZ[i]:.6f} | {discrete[i]:.6f} | "
            f"{frequency[0, i]:.6f} | {frequency[1, i]:.6f} |"
        )
    return abs(frequency / CONTINUUM_HZ - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    with cpu.scratch_directory():
        coarse = probe(8)
    with cpu.scratch_directory():
        fine = probe(16)
    if not np.all(fine < coarse):
        raise ValueError("refinement failed to improve every mode in both directions")
    print(f"Worst relative continuum error {coarse.max():.6%} to {fine.max():.6%}")
