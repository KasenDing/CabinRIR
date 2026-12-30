"""Run the occupied hatchback check in the separate PFFDTD CPU environment."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

C0 = 343.2  # m/s, the one reference experiment at 20 °C
FMAX = 2000
DRIVE = 0.006
DURATION = 0.026


def check_clock(sim: Any, ppw: int, fcc: bool) -> None:
    """Check the physical medium and the scheme's stability margin independently."""
    h = C0 / (FMAX * ppw)
    courant = 0.999 if fcc else 0.999 / np.sqrt(3)
    expected = [C0, h, courant * h / C0, courant, courant**2]
    actual = [sim.c, sim.h, sim.Ts, sim.l, sim.l2]
    if sim.fcc != fcc or not np.allclose(actual, expected, atol=0, rtol=1e-12):
        raise ValueError("unexpected grid, sound speed, time step or Courant number")


def check_links(
    shape: tuple[int, int, int],
    nodes: np.ndarray,
    adjacent: np.ndarray,
    directions: np.ndarray,
) -> None:
    """Check blocked links in both directions without allocating a dense grid."""
    if (
        not nodes.size
        or np.unique(nodes).size != nodes.size
        or adjacent.shape != (nodes.size, len(directions))
        or adjacent.dtype != bool
        or adjacent.all(axis=1).any()
        or not np.array_equal(directions[::2], -directions[1::2])
    ):
        raise ValueError("invalid boundary adjacency")
    for j in range(0, len(directions), 2):
        start = nodes[~adjacent[:, j]]
        end = nodes[~adjacent[:, j + 1]]
        # Add in XYZ space so row boundaries cannot wrap around.
        xyz = np.array(np.unravel_index(start, shape)) + directions[j, :, None]
        if not np.array_equal(np.sort(np.ravel_multi_index(xyz, shape)), np.sort(end)):
            raise ValueError("blocked link with no matching reverse link")


def check_stencil(
    grid: Any, fcc: bool, point: np.ndarray, indices: np.ndarray, weights: np.ndarray
) -> None:
    """Verify all eight interpolation nodes, including zero-weight corners."""
    ijk = np.array(np.unravel_index(indices, grid.Nxyz))
    step = 2 if fcc else 1
    if (
        indices.shape != (8,)
        or weights.shape != (8,)
        or len(np.unique(indices)) != 8
        or np.any(ijk < 2)
        or np.any(ijk >= np.asarray(grid.Nxyz)[:, None] - 2)
        or (fcc and np.any(ijk.sum(axis=0) % 2))
        or any(not np.array_equal(np.unique(axis), [axis.min(), axis.min() + step]) for axis in ijk)
    ):
        raise ValueError("invalid interpolation stencil")
    xyz = np.column_stack([axis[i] for axis, i in zip((grid.xv, grid.yv, grid.zv), ijk)])
    factors = 1 - np.abs(xyz - point) / (step * grid.h)
    if (
        np.any(factors < -1e-12)
        or not np.allclose(weights, factors.prod(axis=1), atol=1e-12, rtol=0)
        or not np.allclose(weights @ xyz, point, atol=1e-12, rtol=0)
    ):
        raise ValueError("interpolation weights do not reconstruct the point")


def check_energy(energy: np.ndarray, losses: np.ndarray, work: np.ndarray, first: int) -> float:
    """H[n] is measured before update n, work and loss are cumulative through n-1."""
    if (
        energy.ndim != 1
        or losses.shape != (energy.size + 1,)
        or work.shape != losses.shape
        or not 0 < first < energy.size - 1
        or not all(np.isfinite(x).all() for x in (energy, losses, work))
        or energy.min() < 0
        or work[-1] <= 0
        or np.any(work[first:] != work[-1])
        or np.any(np.diff(losses) < 0)
        or energy[-1] >= energy[first]
        or np.max(np.diff(energy[first:])) > 1e-9 * energy[first]
        or np.max(np.abs(energy + losses[:-1] - work[:-1])) > 1e-8 * work[-1]
    ):
        raise ValueError("invalid energy, post-drive growth or energy imbalance")
    return float(energy[-1] / energy[first])


def reciprocity_db(forward: np.ndarray, reverse: np.ndarray) -> float:
    """Worst relative waveform error over all physical pairs on one grid."""
    if (
        forward.ndim != 3
        or reverse.ndim != 3
        or not forward.size
        or forward.shape != reverse.swapaxes(0, 1).shape
    ):
        raise ValueError("expected forward [S, R, T] and reverse [R, S, T]")
    reference = np.linalg.norm(forward, axis=-1)
    error = np.linalg.norm(forward - reverse.swapaxes(0, 1), axis=-1)
    if not np.all((reference > 0) & np.isfinite(reference) & np.isfinite(error)):
        raise ValueError("silent or nonfinite path")
    worst = float(np.max(error / reference))
    if worst >= 0.01:
        raise ValueError(f"reciprocity error must be below -40 dB, got {20 * np.log10(worst):g}")
    return float(20 * np.log10(worst)) if worst else -np.inf


def octave_spectrum(traces: np.ndarray, dt: float) -> np.ndarray:
    """Compare complex responses on common frequencies without shifting or resampling."""
    t = dt * np.arange(traces.shape[-1])
    window = np.cos(np.pi * np.clip((t - 0.020) / DRIVE, 0, 1) / 2) ** 2
    frequencies = np.arange(19, 37) / DURATION
    return dt * ((traces * window) @ np.exp(-2j * np.pi * np.outer(t, frequencies)))


def simulate(room: Any, grid: Any, scene: Any, ppw: int, fcc: bool) -> tuple[np.ndarray, float]:
    from fdtd.sim_comms import SimComms
    from fdtd.sim_fdtd import SimEngine

    fractions = []
    directions = []
    for sources, receivers in ((room.Sxyz, room.Rxyz), (room.Rxyz, room.Sxyz)):
        signals = []
        for source in sources:
            com = SimComms(Path.cwd())
            com.prepare_source_pts(source)
            com.prepare_receiver_pts(receivers)
            check_stencil(grid, fcc, source, com.in_ixyz, com.in_alpha)
            for point, ids, weights in zip(receivers, com.out_ixyz, com.out_alpha):
                check_stencil(grid, fcc, point, ids, weights)
            ids = np.concatenate((com.in_ixyz, com.out_ixyz.ravel()))
            if np.intersect1d(ids, scene.bn_ixyz).size:
                raise ValueError("interpolation stencil touches a boundary node")
            com.prepare_source_signals(DURATION, sig_type="impulse")
            t = com.Ts * np.arange(com.in_sigs.shape[1])
            pulse = np.where(t < DRIVE, np.sin(np.pi * t / DRIVE) ** 4, 0) * np.sin(
                2000 * np.pi * t
            )
            # Preserve the solver's cell volume and source interpolation factors.
            com.in_sigs = com.in_sigs[:, :1] * pulse[None, :]
            com.save()
            eng = SimEngine(Path.cwd(), energy_on=True, nthreads=2)
            eng.load_h5_data()
            check_clock(eng, ppw, fcc)
            eng.setup_mask()
            eng.allocate_mem()
            eng.set_coeffs()
            eng.checks()
            eng.run_all(nsteps=1)
            fractions.append(
                check_energy(eng.H_tot, eng.E_lost, eng.E_in, np.count_nonzero(t < DRIVE))
            )
            samples = eng.u_out[eng.out_reorder].reshape(len(receivers), 8, -1)
            signals.append(np.einsum("ri,rit->rt", eng.out_alpha, samples))
        directions.append(np.stack(signals))
    forward, reverse = directions
    error = reciprocity_db(forward, reverse)
    print(
        f"Reference {ppw} PPW {'FCC' if fcc else 'Cartesian'} | worst {error:.2f} dB | "
        f"remaining {min(fractions):.4g} to {max(fractions):.4g}",
        flush=True,
    )
    return forward, eng.Ts


def run_grid(path: Path, ppw: int, fcc: bool) -> np.ndarray:
    """Isolate the upstream solver even if one of its checks raises."""
    # PFFDTD clears mmap_dat relative to the working directory and replaces HDF5 files.
    path = path.resolve(strict=True)
    cwd = Path.cwd()
    with TemporaryDirectory() as folder:
        try:
            os.chdir(folder)
            return _run_in_scratch(path, ppw, fcc)
        finally:
            os.chdir(cwd)


def _run_in_scratch(path: Path, ppw: int, fcc: bool) -> np.ndarray:
    import h5py
    from common.room_geo import RoomGeo
    from fdtd.sim_consts import SimConsts
    from fdtd.sim_mats import SimMats
    from voxelizer.cart_grid import CartGrid
    from voxelizer.vox_grid import VoxGrid
    from voxelizer.vox_scene import VoxScene

    room = RoomGeo(str(path))
    if (
        room.tris.shape != (410, 3)
        or room.Nmat != 8
        or not np.all(room.mat_side == 2)
        or not np.isclose(-room.vol, 2.5086570407994855, rtol=1e-10, atol=0)
        or not np.array_equal(room.Sxyz, [[0.81, -0.05, 0.77], [0.855, 0.05, 0.80]])
        or not np.array_equal(room.Rxyz, [[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]])
    ):
        raise ValueError("expected the occupied hatchback from docs/specs/pffdtd_scene.md")
    sim = SimConsts(Tc=20, rh=50, fmax=FMAX, PPW=ppw, fcc=fcc)
    check_clock(sim, ppw, fcc)
    root = Path.cwd()
    sim.save(root)
    files = {}
    for i, tag in enumerate(room.mat_str):
        files[tag] = f"resistor_{i}.h5"
        with h5py.File(root / files[tag], "x") as out:
            out["DEF"] = [[0.0, (1000 + 100 * i) / (1.204 * C0), 0.0]]
    SimMats(root).package(files, room.mat_str, root)
    grid = CartGrid(h=sim.h, offset=3.5, bmin=room.bmin, bmax=room.bmax, fcc=fcc)
    grid.save(root)
    voxels = VoxGrid(room, grid, Nh=10)
    voxels.fill(Nprocs=1)
    scene = VoxScene(room, grid, voxels, fcc=fcc)
    scene.calc_adj(Nprocs=1)
    check_links(tuple(grid.Nxyz), scene.bn_ixyz, scene.adj_bn, scene.VV.astype(int))
    if set(np.unique(scene.mat_bn)) != {-1, *range(room.Nmat)}:
        raise ValueError("missing or unexpected voxelized boundary materials")
    scene.save(root)
    return octave_spectrum(*simulate(room, grid, scene, ppw, fcc))


def relative_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Symmetric complex spectral difference per path, without fitting gain or delay."""
    scale = np.sqrt(np.mean(np.abs([a, b]) ** 2, axis=0).sum(axis=-1))
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("undefined octave comparison")
    return np.linalg.norm(a - b, axis=-1) / scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="freshly exported occupied hatchback JSON")
    parser.add_argument("--ppw", type=int, nargs="+", choices=[8, 10, 12], default=[8])
    args = parser.parse_args()
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    path = args.scene.resolve(strict=True)
    previous = {}
    for ppw in sorted(set(args.ppw)):
        for fcc in (False, True):
            spectrum = run_grid(path, ppw, fcc)
            if fcc in previous:
                coarse, other = previous[fcc]
                difference = relative_difference(other, spectrum)
                print(
                    f"Refinement {coarse} to {ppw} PPW {'FCC' if fcc else 'Cartesian'} | "
                    f"relative differences by pair {np.round(difference, 5).tolist()}",
                    flush=True,
                )
            previous[fcc] = ppw, spectrum


if __name__ == "__main__":
    main()
