"""Check low-frequency spacing in the rigid Cartesian limit of the generated MPV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csgraph, csr_matrix
from scipy.sparse.linalg import eigsh

from cabinrir.solvers import _pffdtd_cpu as cpu

STATES = ("seats", "occupied")
BAND_EDGE_HZ = 500
DIRECTIONS = np.repeat(np.eye(3, dtype=int), 2, axis=0)
DIRECTIONS[1::2] *= -1


def interior_operator(
    shape: tuple[int, int, int],
    nodes: np.ndarray,
    adjacent: np.ndarray,
    directions: np.ndarray,
) -> csr_matrix:
    """Return the unscaled positive Neumann Laplacian on the single enclosed component."""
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
    return csgraph.laplacian(graph[inside, :][:, inside]).tocsr()


def frequencies(operator: csr_matrix, h: float, dt: float, count: int) -> tuple[np.ndarray, float]:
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
    return freq, float(residual)


def export(folder: Path) -> None:
    """Run in the geometry environment. Only the surfaces enter the eigenproblem."""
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
            source_positions=[[1.38, 0, 0.84]],
            receiver_positions=[[2.3, 0, 0.9]],
        )


def measure(path: Path, ppw: int) -> str:
    """Use the pinned voxelizer in isolation. Ignore all material admittances."""
    from fdtd.sim_consts import SimConsts
    from voxelizer.cart_grid import CartGrid
    from voxelizer.vox_grid import VoxGrid
    from voxelizer.vox_scene import VoxScene

    room = cpu.read_scene(path)
    if not (room.vol < 0 and np.all(room.mat_side == 2)):
        raise ValueError("expected inward, one-sided cabin surfaces")
    sim = SimConsts(Tc=20, rh=50, fmax=BAND_EDGE_HZ, PPW=ppw, fcc=False)
    expected = [cpu.C0, cpu.C0 / (BAND_EDGE_HZ * ppw), 0.999 / np.sqrt(3)]
    if not np.allclose([sim.c, sim.h, cpu.C0 * sim.Ts / sim.h], expected, atol=0, rtol=1e-12):
        raise ValueError("unexpected Cartesian clock")
    grid = CartGrid(h=sim.h, offset=3.5, bmin=room.bmin, bmax=room.bmax, fcc=False)
    voxels = VoxGrid(room, grid, Nh=10)
    voxels.fill(Nprocs=1)
    scene = VoxScene(room, grid, voxels, fcc=False)
    scene.calc_adj(Nprocs=1)
    operator = interior_operator(tuple(grid.Nxyz), scene.bn_ixyz, scene.adj_bn, scene.VV)
    volume = operator.shape[0] * grid.h**3
    freq, residual = frequencies(operator, grid.h, sim.Ts, 12)
    modes = ", ".join(f"{f:.2f}" for f in freq)
    return (
        f"| {path.stem} | {ppw} | {operator.shape[0]} | {-room.vol:.5f} | {volume:.5f} "
        f"| {residual:.2e} | {modes} | {np.min(np.diff(freq)):.3f} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Path for the two JSON scenes")
    parser.add_argument("--export", action="store_true", help="Create scenes in a new folder")
    args = parser.parse_args()
    if args.export:
        export(args.folder)
        return
    folder = args.folder.resolve()
    rows = [
        "| State | PPW | Cells | Mesh (m³) | Grid (m³) | Residual | Modes (Hz) | Min gap (Hz) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for ppw in (12, 16, 20):
        for state in STATES:
            with cpu.scratch_directory():
                rows.append(measure(folder / f"{state}.json", ppw))
    print("\n".join(rows))


if __name__ == "__main__":
    main()
