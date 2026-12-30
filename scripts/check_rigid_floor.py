"""Isolate one rigid or resistive reflection in the pinned PFFDTD CPU engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import check_free_field as free
import numpy as np
from _floor_modes import reflected
from _resistive_floor import ADMITTANCE, errors
from _rigid_box import A, check_floor, room_data

from cabinrir.solvers import _pffdtd_cpu as cpu


def verify(
    t: np.ndarray, air: np.ndarray, box: np.ndarray, reverse: np.ndarray, prediction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Guard the geometry, reflected waveform and reciprocal full record."""
    if air.shape != (4, len(t)) or box.shape != air.shape or reverse.shape != air[:2].shape:
        raise ValueError("expected two monitors, two shadow probes and two reverse records")
    if box[2:].any():
        raise ValueError("signal through the floor at a shadow probe")

    def residual(reference: np.ndarray, actual: np.ndarray) -> np.ndarray:
        scale = np.linalg.norm(reference, axis=1)
        if reference.shape != actual.shape or not np.all(scale > 0):
            raise ValueError("invalid or missing reference traces")
        return np.linalg.norm(actual - reference, axis=1) / scale

    difference = box[:2] - air[:2]
    discrete = residual(prediction, difference)
    reciprocal = residual(box[:2], reverse)
    if not np.all(discrete < 1e-11):
        raise ValueError("reflection disagrees with the discrete solution")
    if not np.all(reciprocal < 0.01):
        raise ValueError("reciprocity error reached -40 dB")

    return discrete, reciprocal


def compare(
    t: np.ndarray,
    distances: np.ndarray,
    air: np.ndarray,
    box: np.ndarray,
    reverse: np.ndarray,
    prediction: np.ndarray | None,
) -> np.ndarray:
    """Use the free-air mirror as the discrete reference only on Cartesian."""
    mirror = air[2:]
    discrete, reciprocal = verify(
        t, air, box, reverse, mirror if prediction is None else prediction
    )
    difference = box[:2] - air[:2]
    drive = free.pulse(t)
    d, tail = free.transfer(t, drive, difference, distances)
    m, _ = free.transfer(t, drive, mirror, distances)
    error = np.max(abs(d - 1), axis=1)
    phase = np.max(abs(np.angle(d)), axis=1)
    gap = np.max(abs(d - m), axis=1)
    if not (error.max() < 0.30 and phase.max() < 0.20 and tail.max() < 0.005):
        raise ValueError("level, phase or window change outside the rigid image envelope")
    if not gap.max() < (1e-12 if prediction is None else 0.16):
        raise ValueError("free-air mirror discrepancy outside the reference envelope")
    return np.column_stack((error, phase, gap, tail, discrete, reciprocal))


def probe(ppw: int, fcc: bool, *, resistive: bool = False, crossover: bool = False) -> str:
    """Run air and box on the same grid, then reverse both interior paths."""
    from common.room_geo import RoomGeo
    from fdtd.sim_consts import SimConsts
    from fdtd.sim_mats import SimMats
    from voxelizer.cart_grid import CartGrid
    from voxelizer.vox_grid import VoxGrid
    from voxelizer.vox_scene import VoxScene

    root = Path.cwd()
    path = root / "box.json"
    path.write_text(json.dumps(room_data(resistive=resistive)), encoding="utf-8")
    room = RoomGeo(str(path), bmin=np.full(3, -A))
    if room.Nmat != int(resistive) or not np.isclose(room.vol, -4 * A**3):
        raise ValueError("unexpected box volume or material count")
    sim = SimConsts(Tc=20, rh=50, fmax=cpu.FMAX, PPW=ppw, fcc=fcc)
    cpu.check_clock(sim, ppw, fcc)
    sim.save(root)
    grid = CartGrid(h=sim.h, offset=3.5, bmin=room.bmin, bmax=room.bmax, fcc=fcc)
    grid.save(root)
    s, r = room.Sxyz[0], room.Rxyz
    monitors = np.vstack([r, r * [1, 1, -1]])
    t = np.arange(int(np.ceil(free.DURATION / sim.Ts))) * sim.Ts
    x = free.pulse(t)
    dry = cpu.prepare_points(grid, free.write_air(grid, fcc), s, monitors, fcc=fcc)
    air = free.record(grid, dry, x, ppw, fcc)

    vox = VoxGrid(room, grid, Nh=10)
    vox.fill(Nprocs=1)
    scene = VoxScene(room, grid, vox, fcc=fcc)
    scene.calc_adj(Nprocs=1)
    com = cpu.prepare_points(grid, scene, s, monitors, fcc=fcc)
    for field in ("in_ixyz", "out_ixyz", "in_alpha", "out_alpha"):
        # SimComms flattens receiver IDs on save.
        if not np.array_equal(getattr(com, field).ravel(), getattr(dry, field).ravel()):
            raise ValueError("point mapping changed between air and box")
    k = check_floor(grid, scene, com, len(t), fcc, resistive=resistive)
    prediction = None
    if fcc or resistive:
        prediction = reflected(
            tuple(grid.Nxyz),
            k,
            com.in_ixyz,
            com.in_alpha,
            com.out_ixyz[:2],
            com.out_alpha[:2],
            x,
            sim.h,
            sim.l,
            fcc=fcc,
            admittance=ADMITTANCE if resistive else 0.0,
        )
    scene.save(root)
    files = {}
    materials = {}
    if resistive:
        import h5py

        # One exact, positive resistor in the engine's normalized DEF convention.
        files["floor"] = "floor.h5"
        materials["floor"] = np.array([[0.0, 1 / ADMITTANCE, 0.0]])
        with h5py.File(root / files["floor"], "x") as file:
            file["DEF"] = materials["floor"]
    SimMats(root).package(files, room.mat_str, root)
    box = free.record(grid, com, x, ppw, fcc, materials=materials)
    reverse = np.empty_like(box[:2])
    for i, point in enumerate(r):
        back = cpu.prepare_points(grid, scene, point, s[None, :], fcc=fcc)
        reverse[i] = free.record(grid, back, x, ppw, fcc, materials=materials)[0]
    grid_name = "FCC" if fcc else "Cartesian"
    if resistive:
        discrete, reciprocal = verify(t, air, box, reverse, prediction)
        values = errors(t, s, r, box[:2] - air[:2])
        rows = [
            f"| {grid_name} | {ppw} | R{i + 1} | {wave:.6f} | {plane:.6f} | {tail:.3e} | "
            f"{discrete[i]:.2e} | {reciprocal[i]:.2e} |"
            for i, (wave, plane, tail) in enumerate(values)
        ]
    else:
        distances = np.linalg.norm(s - monitors[2:], axis=1)
        values = compare(t, distances, air, box, reverse, prediction)
        rows = [
            f"| {grid_name} | {ppw} | R{i} | {error:.6f} | {phase:.6f} | {gap:.3e} | "
            f"{tail:.2e} | {discrete:.2e} | {reciprocal:.2e} |"
            for i, (error, phase, gap, tail, discrete, reciprocal) in enumerate(values, start=1)
        ]
    if crossover:
        from _floor_crossover import compare_clocks

        beta = ADMITTANCE if resistive else 0.0
        results = compare_clocks(t, s, r, air[:2], box[:2], reverse, beta)
        rows.extend(f"| {grid_name} | {ppw} | {row}" for row in results)
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppw", type=int, nargs="+", choices=cpu.PPW_VALUES, default=[8])
    parser.add_argument("--resistive", action="store_true", help="use Z = 2 rho c on the floor")
    parser.add_argument(
        "--crossover", action="store_true", help="also cross the full front records"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    for resolution in sorted(set(args.ppw)):
        for use_fcc in (False, True):
            with cpu.scratch_directory():
                print(
                    probe(resolution, use_fcc, resistive=args.resistive, crossover=args.crossover),
                    flush=True,
                )
