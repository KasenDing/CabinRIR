"""Check rigid MPV frequencies, mode shapes and source-receiver coupling across grids."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from _mode_shapes import ModeFields, common_samples, overlap, participation
from scipy.sparse import coo_matrix, csgraph, csr_matrix
from scipy.sparse.linalg import eigsh

from cabinrir.solvers import _pffdtd_cpu as cpu

STATES = ("seats", "occupied")
PPWS = (12, 16, 20)
POINTS_M = np.array([[1.38, 0, 0.84], [2.3, 0, 0.9]])
BAND_EDGE_HZ = 500
DIRECTIONS = np.repeat(np.eye(3, dtype=int), 2, axis=0)
DIRECTIONS[1::2] *= -1


def interior_operator(
    shape: tuple[int, int, int],
    nodes: np.ndarray,
    adjacent: np.ndarray,
    directions: np.ndarray,
) -> tuple[csr_matrix, np.ndarray]:
    """Return the positive Neumann Laplacian and the enclosed nodes in C order."""
    if not np.array_equal(directions, DIRECTIONS):
        raise ValueError("expected Cartesian links in +X, -X, +Y, -Y, +Z, -Z order")
    if (
        nodes.ndim != 1
        or nodes.dtype.kind not in "iu"
        or np.any(nodes < 0)
        or np.any(nodes >= np.prod(shape))
    ):
        raise ValueError("expected valid boundary node indices")
    cpu.check_links(shape, nodes, adjacent, DIRECTIONS)

    # Add each undirected edge once. Slice in XYZ so indices cannot wrap between rows.
    ids = np.arange(np.prod(shape)).reshape(shape)
    starts, ends = [], []
    for axis in range(3):
        lines = ids.swapaxes(0, axis)
        blocked = nodes[~adjacent[:, 2 * axis]]
        keep = ~np.isin(lines[:-1], blocked)
        starts.append(lines[:-1][keep])
        ends.append(lines[1:][keep])
    start, end = np.concatenate(starts), np.concatenate(ends)
    edges = coo_matrix((np.ones(start.size), (start, end)), shape=(ids.size, ids.size)).tocsr()
    graph = edges + edges.T
    count, labels = csgraph.connected_components(graph, directed=False)
    inside = labels != labels[0]
    if count != 2 or any(inside[ids.take([0, -1], axis=i)].any() for i in range(3)):
        raise ValueError("expected one enclosed air region and one connected exterior")
    return csgraph.laplacian(graph[inside, :][:, inside]).tocsr(), inside.reshape(shape)


def eigenmodes(
    operator: csr_matrix, h: float, dt: float, count: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve for nonconstant modes with the discrete time step of the pressure update."""
    if not (0 < h < np.inf and 0 < dt < np.inf and cpu.C0 * dt / h <= 1 / np.sqrt(3)):
        raise ValueError("invalid spacing or unstable Cartesian time step")
    if type(count) is not int or not 1 <= count < operator.shape[0] - 1:
        raise ValueError("invalid number of modes")
    initial = np.random.default_rng(19).normal(size=operator.shape[0])
    values, vectors = eigsh(operator, k=count + 1, which="SA", tol=1e-9, v0=initial)
    residual = np.linalg.norm(operator @ vectors - values * vectors, axis=0).max()
    if not (abs(values[0]) < 1e-10 < values[1] and residual < 1e-8):
        raise ValueError("expected a single constant mode and small eigenpair residuals")
    courant = cpu.C0 * dt / h
    freq = np.arcsin(courant * np.sqrt(values[1:]) / 2) / (np.pi * dt)
    # The eigenvectors have unit Euclidean norm. Use unit mean square over all air cells.
    fields = vectors[:, 1:] * np.sqrt(operator.shape[0])
    return freq, fields, float(residual)


def export(folder: Path) -> None:
    """Run in the geometry environment. The points enter only the participation check."""
    from cabinrir.geometry import load_cabin_spec
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.solvers.pffdtd_scene import export_scene

    path = Path(__file__).resolve().parents[1] / "configs/vehicles/mpv_3row.json"
    spec = load_cabin_spec(path)
    folder.mkdir()
    for state in STATES:
        shell = build_cabin(spec, seats=True, occupants=state == "occupied", seed=19, c0=cpu.C0)
        export_scene(
            folder / f"{state}.json",
            shell,
            spec=spec,
            c0=cpu.C0,
            source_positions=POINTS_M[:1].tolist(),
            receiver_positions=POINTS_M[1:].tolist(),
        )


@dataclass
class Cavity:
    grid: Any
    scene: Any
    dt: float
    inside: np.ndarray
    hz: np.ndarray
    fields: np.ndarray
    modes: ModeFields
    spectrum: str


def prepare(path: Path, ppw: int) -> Cavity:
    """Use the pinned voxelizer in isolation. Ignore all material admittances."""
    from fdtd.sim_consts import SimConsts
    from voxelizer.cart_grid import CartGrid
    from voxelizer.vox_grid import VoxGrid
    from voxelizer.vox_scene import VoxScene

    room = cpu.read_scene(path)
    if not (room.vol < 0 and np.all(room.mat_side == 2)):
        raise ValueError("expected inward, one-sided cabin surfaces")
    if not np.array_equal(room.Sxyz, POINTS_M[:1]) or not np.array_equal(room.Rxyz, POINTS_M[1:]):
        raise ValueError("expected the exported MPV source and receiver")
    sim = SimConsts(Tc=20, rh=50, fmax=BAND_EDGE_HZ, PPW=ppw, fcc=False)
    expected = [cpu.C0, cpu.C0 / (BAND_EDGE_HZ * ppw), 0.999 / np.sqrt(3)]
    if not np.allclose([sim.c, sim.h, cpu.C0 * sim.Ts / sim.h], expected, atol=0, rtol=1e-12):
        raise ValueError("unexpected Cartesian clock")
    grid = CartGrid(h=sim.h, offset=3.5, bmin=room.bmin, bmax=room.bmax, fcc=False)
    voxels = VoxGrid(room, grid, Nh=10)
    voxels.fill(Nprocs=1)
    scene = VoxScene(room, grid, voxels, fcc=False)
    scene.calc_adj(Nprocs=1)
    operator, inside = interior_operator(tuple(grid.Nxyz), scene.bn_ixyz, scene.adj_bn, scene.VV)
    volume = operator.shape[0] * grid.h**3
    freq, fields, residual = eigenmodes(operator, grid.h, sim.Ts, 12)
    frequencies = ", ".join(f"{f:.2f}" for f in freq)
    spectrum = (
        f"| {path.stem} | {ppw} | {operator.shape[0]} | {-room.vol:.5f} | {volume:.5f} "
        f"| {residual:.2e} | {frequencies} | {np.min(np.diff(freq)):.3f} |"
    )

    # Keep the original normalization, but exclude all wall nodes from interpolation.
    data = np.full((*inside.shape, 3), np.nan)
    data[inside] = fields[:, 6:9]
    data.reshape(-1, 3)[scene.bn_ixyz] = np.nan
    modes = ModeFields((grid.xv, grid.yv, grid.zv), data)
    sim.save(Path.cwd())
    grid.save(Path.cwd())
    return Cavity(grid, scene, sim.Ts, inside, freq[6:9], fields[:, 6:9], modes, spectrum)


def measure(path: Path, ppw: int) -> tuple[str, str, ModeFields, np.ndarray]:
    cavity = prepare(path, ppw)
    pair = ModeFields(cavity.modes.axes, cavity.modes.values[..., :2])
    s, r = participation(pair, cavity.grid, cavity.scene, POINTS_M)
    products = s * r
    entries = [*abs(s), *abs(r), *products, products.sum(), np.linalg.norm(s), np.linalg.norm(r)]
    coupling = f"| {path.stem} | {ppw} | " + " | ".join(f"{v:.5f}" for v in entries) + " |"
    return cavity.spectrum, coupling, cavity.modes, cavity.hz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Path for the two JSON scenes")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--drive", action="store_true", help="Drive modes 7–9 in the rigid CPU cavity"
    )
    action.add_argument("--export", action="store_true", help="Create scenes in a new folder")
    action.add_argument(
        "--array",
        type=Path,
        metavar="ZIP",
        help="Sample modes 7–9 at measured MPV positions on the seated grid only",
    )
    action.add_argument(
        "--predict",
        type=Path,
        metavar="ZIP",
        help="Run the array check and predict held-out sites in the measured 140–160 Hz field",
    )
    args = parser.parse_args()
    if args.export:
        export(args.folder)
        return
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    folder = args.folder.resolve()
    if args.drive:
        from _driven_modes import probe

        reports = [
            "| State | h (m) | Δf (Hz) | Recurrence | Trace | Drift | Reciprocal dB | "
            "Pair 85 | Pair 60 | Mic 85 | Mic 60 |",
            "| --- |" + " ---: |" * 10,
        ]
        for ppw in PPWS:
            for state in STATES:
                with cpu.scratch_directory():
                    cavity = prepare(folder / f"{state}.json", ppw)
                    reports.append(probe(cavity, POINTS_M, state))
        print("\n".join(reports))
        return
    if args.array or args.predict:
        from _modal_array import load_layout, sampling_report

        points, mouths, speakers, credit = load_layout(args.array or args.predict)
        results = [credit]
        measurements = None
        if args.predict:
            measurements = (mouths, speakers)
            results.append("Translated the layout and scored measured responses at omitted sites.")
        for ppw in PPWS:
            with cpu.scratch_directory():
                _, _, modes, hz = measure(folder / "seats.json", ppw)
            results.append(
                sampling_report(ppw, modes, hz, points, mouths.shape[-1], measurements=measurements)
            )
        print("\n\n".join(results))
        return
    rows = [
        "| State | PPW | Cells | Mesh (m³) | Grid (m³) | Residual | Modes (Hz) | Min gap (Hz) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    participation_rows = [
        "| State | PPW | abs S7 | abs S8 | abs R7 | abs R8 | S7 R7 | S8 R8 | Sum | ‖S‖ | ‖R‖ |",
        "| --- |" + " ---: |" * 10,
    ]
    pairs = {}
    for ppw in PPWS:
        for state in STATES:
            with cpu.scratch_directory():
                spectrum, coupling, modes, _ = measure(folder / f"{state}.json", ppw)
            pairs[state, ppw] = ModeFields(modes.axes, modes.values[..., :2])
            rows.append(spectrum)
            participation_rows.append(coupling)
    common = common_samples(list(pairs.values()))
    samples = dict(zip(pairs, common, strict=True))
    rows += [
        "",
        *participation_rows,
        "",
        f"Shared air samples  {common.shape[1]}",
        "",
        "| State | PPW | MAC 77 | MAC 78 | MAC 87 | MAC 88 | σ₁ | σ₂ |",
        "| --- | --- |" + " ---: |" * 6,
    ]
    for state in STATES:
        for a, b in combinations(PPWS, 2):
            mac, cosines = overlap(samples[state, a], samples[state, b])
            values = " | ".join(f"{v:.6f}" for v in [*mac.ravel(), *cosines])
            rows.append(f"| {state} | {a} vs {b} | {values} |")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
