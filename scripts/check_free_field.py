"""Measure native point transfer in the pinned CPU engine before any grid-face return."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu

DURATION = 0.0035
FREQUENCIES = np.arange(400, 1801, 12.5)


def pulse(t: np.ndarray) -> np.ndarray:
    """A unit-sum Gaussian of finite support on the native clock."""
    sigma = 0.00016
    x = np.exp(-0.5 * (t / sigma - 6) ** 2)
    x[t > 12 * sigma] = 0
    return x / x.sum()


def check_support(
    shape: np.ndarray, sources: np.ndarray, receivers: np.ndarray, steps: int
) -> None:
    """Both stencils move at most one index per coordinate in a time step."""

    def distances(ids: np.ndarray) -> np.ndarray:
        indices = np.array(np.unravel_index(ids.ravel(), shape))
        return np.r_[indices.min(axis=1) - 1, shape - 2 - indices.max(axis=1)]

    a, b = distances(sources), distances(receivers)
    if min(a.min(), b.min()) <= 0 or (a + b).min() < steps:
        raise ValueError("a grid face could affect the measured response")


def compare(
    t: np.ndarray, drive: np.ndarray, pressure: np.ndarray, distances_m: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return Y/X relative to the outgoing Green function and sensitivity to truncation."""
    if not np.all(np.isfinite(distances_m) & (distances_m > 0)):
        raise ValueError("expected positive, finite distances")
    kernel = np.exp(-2j * np.pi * t[:, None] * FREQUENCIES)
    spectrum = drive @ kernel
    tail = t > DURATION - 0.00035
    if np.any(drive[tail]) or not np.all(np.abs(spectrum) > 0.19):
        raise ValueError("invalid support or weak drive")
    r = distances_m[:, None]
    expected = spectrum * np.exp(-2j * np.pi * r * FREQUENCIES / cpu.C0) / (4 * np.pi * r)
    ratio = (pressure @ kernel) / expected
    change = np.max(np.abs((pressure[:, tail] @ kernel[tail]) / expected))
    if not np.isfinite(ratio).all() or not change < 1e-5:
        raise ValueError("nonfinite or window-sensitive transfer")
    # Regression limits for these synthetic paths on the coarsest grids.
    if np.max(np.abs(ratio - 1)) > 0.30 or np.max(np.abs(np.angle(ratio))) > 0.16:
        raise ValueError("free-field level or phase outside the reference envelope")
    return ratio, float(change)


def write_air(grid: Any, fcc: bool) -> SimpleNamespace:
    """Use the upstream exterior faces with zero interior boundary nodes and materials."""
    import h5py

    ids = np.empty(0, dtype=np.int64)
    with h5py.File("vox_out.h5", "w") as file:
        for key in ("Nx", "Ny", "Nz", "xv", "yv", "zv"):
            file[key] = getattr(grid, key)
        file["bn_ixyz"] = ids
        file["adj_bn"] = np.empty((0, 12 if fcc else 6), dtype=bool)
        file["mat_bn"] = np.empty(0, dtype=np.int8)
        file["saf_bn"] = np.empty(0)
    with h5py.File("sim_mats.h5", "w") as file:
        file["Nmat"] = 0
        file["Mb"] = np.empty(0, dtype=np.int8)
    return SimpleNamespace(bn_ixyz=ids)


def probe(ppw: int, fcc: bool) -> str:
    """Run two source and six reciprocal excitations in an isolated directory."""
    from fdtd.sim_consts import SimConsts
    from voxelizer.cart_grid import CartGrid

    sim = SimConsts(Tc=20, rh=50, fmax=cpu.FMAX, PPW=ppw, fcc=fcc)
    cpu.check_clock(sim, ppw, fcc)
    t = np.arange(int(np.ceil(DURATION / sim.Ts))) * sim.Ts
    x = pulse(t)
    # Even origin index on both grids. Allow two wavelengths plus a stencil margin.
    offset = 2 * int(np.ceil((len(t) + 2 * ppw + 10) / 4))
    grid = CartGrid(h=sim.h, offset=float(offset), bmin=np.zeros(3), bmax=np.zeros(3), fcc=fcc)
    sim.save(Path.cwd())
    grid.save(Path.cwd())
    air = write_air(grid, fcc)
    sources = np.array([[0, 0, 0], [0.007, -0.004, 0.003]])
    directions = np.array([[1, 0, 0], [2, 0, 0], [1, 1, 0], [1, 1, 1]])
    nodes = grid.xv[offset + ppw * directions]
    if not np.allclose(nodes, 0.1716 * directions, atol=1e-14, rtol=0):
        raise ValueError("grid changed the physical node positions")
    receivers = np.vstack([nodes, [0.1505, 0.024, -0.035], [0.296, 0.152, 0.065]])

    def excite(source: np.ndarray, monitors: np.ndarray) -> np.ndarray:
        com = cpu.prepare_points(grid, air, source, monitors, fcc=fcc)
        check_support(grid.Nxyz, com.in_ixyz, com.out_ixyz, len(t))
        com.prepare_source_signals(DURATION, sig_type="impulse")
        # Retain the engine's source volume and corner weights.
        com.in_sigs[:] = com.in_sigs[:, :1] * x
        eng = cpu.load_engine(com, ppw, fcc, [], {}, energy_on=True)
        # The pinned energy diagnostic needs the previous field rebound on each step.
        for n in range(len(t)):
            eng.run_steps(n, 1)
        cpu.check_balance(eng.H_tot, eng.E_lost, eng.E_in, int(np.flatnonzero(x)[-1]) + 1)
        return cpu.receiver_signals(eng)

    forward = np.stack([excite(s, receivers) for s in sources])
    reverse = np.stack([excite(r, sources) for r in receivers], axis=1)
    residual = np.linalg.norm(forward - reverse, axis=-1) / np.linalg.norm(forward, axis=-1)
    if not np.all(residual < 0.01):
        raise ValueError("reciprocity error reached -40 dB")
    distances = np.linalg.norm(sources[:, None, :] - receivers, axis=-1)
    ratio, change = compare(t, x, forward.reshape(-1, len(t)), distances.ravel())
    error = np.max(np.abs(ratio - 1))
    phase = np.max(np.abs(np.angle(ratio)))
    grid_name = "FCC" if fcc else "Cartesian"
    return (
        f"| {grid_name} | {ppw} | {error:.6f} | {phase:.6f} | "
        f"{20 * np.log10(abs(ratio[1, -1])):+.4f} | {change:.2e} | {residual.max():.2e} |"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppw", type=int, nargs="+", choices=cpu.PPW_VALUES, default=[8])
    args = parser.parse_args()
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    for resolution in sorted(set(args.ppw)):
        for use_fcc in (False, True):
            with cpu.scratch_directory():
                print(probe(resolution, use_fcc), flush=True)
