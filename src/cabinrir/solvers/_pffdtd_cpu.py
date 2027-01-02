"""Isolated PFFDTD CPU worker. Keep imports compatible with the upstream environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

if __package__:
    from . import _wave_signal as wave
else:
    # The isolated interpreter executes this file directly, without CabinRIR installed.
    import _wave_signal as wave

C0 = 343.2  # m/s, the one reference experiment at 20 °C
BAND = wave.DESIGN_BAND_HZ
FMAX = BAND[1]
PPW_VALUES = (8, 10, 12)
ERROR_LIMIT = 0.02
DRIVE = 0.006
DURATION = 0.026


def grid_folder(root: Path, ppw: int, fcc: bool) -> Path:
    return root / f"{ppw}-{'fcc' if fcc else 'cartesian'}"


def read_materials(
    root: Path, ppw: int, sim: Any, tags: list[str], *, design_band_hz: tuple[int, int] = BAND
) -> dict[str, np.ndarray]:
    """Check the exposed set, physical models and clock before SimMats drops metadata."""
    import h5py

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    surfaces = manifest["profile"]["surfaces"]
    folder = grid_folder(root, ppw, sim.fcc)
    paths = {path.stem: path for path in folder.glob("*.h5")}
    if sorted(paths) != tags:
        raise ValueError("fitted tags do not match RoomGeo material order")
    matrices = {}
    for tag in tags:
        path = paths[tag]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if manifest["sha256"].get(path.relative_to(root).as_posix()) != digest:
            raise ValueError(f"material file changed for {tag}")
        with h5py.File(path, "r") as file:
            info = file.attrs
            air = json.loads(info["air_json"])
            rows = file["DEF"][()]
            if (
                air != manifest["air"]
                or air["c0"] != sim.c
                or air["rho0"] != 1.204
                or not np.isclose(info["time_step_s"], sim.Ts, rtol=1e-12, atol=0)
                or not np.array_equal(info["frequency_range_hz"], design_band_hz)
                or not 0 <= info["max_error"] <= info["max_reflection_error"] <= ERROR_LIMIT
                or json.loads(info["model_json"]) != surfaces[tag]["model"]
                or rows.dtype != np.float64
                or rows.ndim != 2
                or rows.shape[1] != 3
                or not 1 <= len(rows) <= 12
                or not np.all(np.isfinite(rows) & (rows >= 0))
                or not np.all(rows[:, 1] > 0)
            ):
                raise ValueError(f"incompatible fitted boundary for {tag}")
            matrices[tag] = rows
    return matrices


def check_loaded_materials(eng: Any, tags: list[str], expected: dict[str, np.ndarray]) -> None:
    """Compare each active branch in the engine with its original surface assignment."""
    if eng.Nm != len(tags) or list(expected) != tags:
        raise ValueError("material count or order changed")
    for i, tag in enumerate(tags):
        rows = expected[tag]
        if eng.Mb[i] != len(rows) or not np.array_equal(eng.DEF[i, : len(rows)], rows):
            raise ValueError(f"loaded branches changed for {tag}")


def check_clock(sim: Any, ppw: int, fcc: bool, *, fmax_hz: int = FMAX) -> None:
    """Check the physical medium and the scheme's stability margin independently."""
    h = C0 / (fmax_hz * ppw)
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


def check_balance(energy: np.ndarray, losses: np.ndarray, work: np.ndarray, first: int) -> None:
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
        or np.max(np.diff(energy[first:])) > 1e-9 * energy[first]
        or np.max(np.abs(energy + losses[:-1] - work[:-1])) > 1e-8 * work[-1]
    ):
        raise ValueError("invalid energy, post-drive growth or energy imbalance")


def check_energy(energy: np.ndarray, losses: np.ndarray, work: np.ndarray, first: int) -> float:
    """A cabin run also requires net decay over the observation window."""
    check_balance(energy, losses, work, first)
    if energy[-1] >= energy[first]:
        raise ValueError("no net energy decay after the drive")
    return float(energy[-1] / energy[first])


def check_monitor_decay(raw_corners: np.ndarray, first: int) -> float:
    """Verify finite non-silent decay across monitor corners for compiled runs without H_tot."""
    if (
        raw_corners.ndim != 2
        or not raw_corners.size
        or raw_corners.dtype != np.float64
        or not np.isfinite(raw_corners).all()
        or not np.any(raw_corners)
    ):
        raise ValueError("invalid, nonfinite or silent compiled monitor response")
    if not 0 < first < raw_corners.shape[1] - 3:
        raise ValueError("insufficient post-drive samples for monitor decay check")
    post = raw_corners[:, first:]
    quarter = max(1, post.shape[1] // 4)
    early = float(np.mean(post[:, :quarter] ** 2))
    tail = float(np.mean(post[:, -quarter:] ** 2))
    if not (np.isfinite(early) and np.isfinite(tail) and early > 0 and 0 <= tail < early):
        raise ValueError("no net post-drive monitor energy decay in compiled response")
    return float(tail / early)


def check_points(com: Any, eng: Any) -> None:
    """Guard injection and physical monitor order across the HDF5 handoff."""
    if (
        not np.array_equal(com.in_ixyz, eng.in_ixyz)
        or not np.array_equal(com.in_sigs, eng.in_sigs)
        or not np.array_equal(com.out_ixyz, eng.out_ixyz[eng.out_reorder])
        or not np.array_equal(com.out_alpha, eng.out_alpha)
    ):
        raise ValueError("point stencils or drive changed in the engine")


def prepare_points(
    grid: Any, scene: Any, source: np.ndarray, receivers: np.ndarray, *, fcc: bool
) -> Any:
    """Prepare the physical interpolation corners before selecting an excitation."""
    from fdtd.sim_comms import SimComms

    com = SimComms(Path.cwd())
    com.prepare_source_pts(source)
    com.prepare_receiver_pts(receivers)
    check_stencil(grid, fcc, source, com.in_ixyz, com.in_alpha)
    for point, ids, weights in zip(receivers, com.out_ixyz, com.out_alpha, strict=True):
        check_stencil(grid, fcc, point, ids, weights)
    if np.intersect1d(com.in_ixyz[com.in_alpha > 0], com.out_ixyz[com.out_alpha > 0]).size:
        raise ValueError("excitation and monitor share interpolation nodes")
    ids = np.concatenate((com.in_ixyz, com.out_ixyz.ravel()))
    if np.intersect1d(ids, scene.bn_ixyz).size:
        raise ValueError("interpolation stencil touches a boundary node")
    return com


def load_engine(
    com: Any,
    ppw: int,
    fcc: bool,
    tags: list[str],
    materials: dict[str, np.ndarray],
    *,
    energy_on: bool,
    fmax_hz: int = FMAX,
) -> Any:
    """Check the handoff and initialize the pinned CPU solver in the scratch directory."""
    import numba
    from fdtd.sim_fdtd import SimEngine

    com.save()
    eng = SimEngine(
        Path.cwd(), energy_on=energy_on, nthreads=min(2, numba.config.NUMBA_NUM_THREADS)
    )
    eng.load_h5_data()
    check_clock(eng, ppw, fcc, fmax_hz=fmax_hz)
    check_loaded_materials(eng, tags, materials)
    check_points(com, eng)
    eng.setup_mask()
    eng.allocate_mem()
    eng.set_coeffs()
    eng.checks()
    return eng


def run_compiled_excitation(
    executable: Path,
    com: Any,
    fcc: bool,
    *,
    precision: str = "double",
    cuda_device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate, fold (FCC), sort and execute a trusted PFFDTD C/CUDA binary on private copies."""
    import h5py
    from fdtd.rotate_sim_data import fold_fcc_sim_data, rotate_sim_data, sort_sim_data

    com.save()
    env = dict(os.environ)
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_device
    with TemporaryDirectory() as name:
        folder = Path(name)
        for filename in ("sim_consts.h5", "vox_out.h5", "sim_mats.h5", "comms_out.h5"):
            shutil.copyfile(filename, folder / filename)
        rotate_sim_data(folder)
        if fcc:
            fold_fcc_sim_data(folder)
        sort_sim_data(folder)
        with h5py.File(folder / "sim_consts.h5", "r") as constants:
            if constants["fcc_flag"][()] != (2 if fcc else 0):
                raise ValueError("expected Cartesian or folded FCC data")
        proc = subprocess.run(
            [str(executable)],
            cwd=folder,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.decode(errors="replace").strip()[-2048:]
            raise RuntimeError(f"compiled PFFDTD binary failed (exit {proc.returncode})\n{detail}")
        with h5py.File(folder / "sim_outs.h5", "r") as out_file:
            data = out_file.get("u_out")
            expected_shape = (len(com.out_ixyz), com.in_sigs.shape[1])
            if (
                not isinstance(data, h5py.Dataset)
                or data.shape != expected_shape
                or data.dtype != np.float64
            ):
                raise ValueError("expected float64 u_out matching physical monitor corners")
            # The compiled C/CUDA writer already applied out_reorder.
            raw = data[...]
    if not np.isfinite(raw).all():
        raise ValueError("compiled PFFDTD output contains nonfinite values")
    if precision == "single":
        from scipy.signal import lfilter

        # Exact algebraic inverse of SimComms.diff_source() bilinear differentiator.
        raw = lfilter([0.5 * com.Ts, 0.5 * com.Ts], [1.0, -1.0], raw, axis=-1)
    corners = raw.reshape(len(com.out_alpha), 8, -1)
    signals = np.einsum("ri,rit->rt", com.out_alpha, corners)
    return signals, raw


def receiver_signals(eng: Any) -> np.ndarray:
    """Combine eight samples per microphone in physical receiver order."""
    samples = eng.u_out[eng.out_reorder].reshape(len(eng.out_alpha), 8, -1)
    return np.einsum("ri,rit->rt", eng.out_alpha, samples)


def simulate(
    room: Any,
    grid: Any,
    scene: Any,
    ppw: int,
    fcc: bool,
    materials: dict[str, np.ndarray],
    *,
    reciprocal: bool,
    wave_band: tuple[int, int] | None = None,
    check_excitation: Callable[[Any], None] | None = None,
    compiled_executable: Path | None = None,
    precision: str = "double",
    cuda_device: str | None = None,
    fmax_hz: int = FMAX,
    duration_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one excitation per row and retain the raw monitor order."""
    sources, receivers = (room.Rxyz, room.Sxyz) if reciprocal else (room.Sxyz, room.Rxyz)
    fractions = []
    signals = []
    for source in sources:
        com = prepare_points(grid, scene, source, receivers, fcc=fcc)
        if wave_band is not None:
            out_s = wave.OUTPUT_S if duration_s is None else wave.validate_duration_s(duration_s)
            duration = out_s + wave.LOOKAHEAD_S
        else:
            duration = DURATION
        com.prepare_source_signals(duration, sig_type="impulse")
        if wave_band is not None:
            pulse = wave.drive(com.Ts, design_band_hz=wave_band, fmax_hz=fmax_hz)
        else:
            t = com.Ts * np.arange(com.in_sigs.shape[1])
            t = t[t < DRIVE]
            pulse = np.sin(np.pi * t / DRIVE) ** 4 * np.sin(2000 * np.pi * t)
        # Preserve the solver's cell volume and source interpolation factors.
        com.in_sigs[:, : pulse.size] = com.in_sigs[:, :1] * pulse[None, :]
        if compiled_executable is not None:
            if precision == "single":
                com.diff_source()
            rec, raw = run_compiled_excitation(
                compiled_executable,
                com,
                fcc,
                precision=precision,
                cuda_device=cuda_device,
            )
            fractions.append(check_monitor_decay(raw, pulse.size))
            signals.append(rec)
        else:
            eng = load_engine(
                com, ppw, fcc, room.mat_str, materials, energy_on=True, fmax_hz=fmax_hz
            )
            eng.run_all(nsteps=1)
            if np.any(eng.u0.flat[eng.bna_ixyz]) or np.any(eng.u1.flat[eng.bna_ixyz]):
                raise ValueError(
                    "nonzero field on the exterior grid boundary at the end of the run"
                )
            fractions.append(check_energy(eng.H_tot, eng.E_lost, eng.E_in, pulse.size))
            signals.append(receiver_signals(eng))
            if check_excitation is not None:
                check_excitation(eng)
    return np.stack(signals), np.array(fractions)


def voxelize(
    room: Any,
    ppw: int,
    fcc: bool,
    materials: Path | None,
    *,
    design_band_hz: tuple[int, int] = BAND,
    fmax_hz: int = FMAX,
) -> tuple[Any, Any, dict[str, np.ndarray], float]:
    """Prepare a single grid in a fresh working directory for one or both directions."""
    import h5py
    from fdtd.sim_consts import SimConsts
    from fdtd.sim_mats import SimMats
    from voxelizer.cart_grid import CartGrid
    from voxelizer.vox_grid import VoxGrid
    from voxelizer.vox_scene import VoxScene

    if not np.all(room.mat_side == 2) or not room.vol < 0:
        raise ValueError("expected inward triangles with materials on the front")
    sim = SimConsts(Tc=20, rh=50, fmax=fmax_hz, PPW=ppw, fcc=fcc)
    check_clock(sim, ppw, fcc, fmax_hz=fmax_hz)
    root = Path.cwd()
    sim.save(root)
    if materials is None:
        matrices = {
            tag: np.array([[0.0, (1000 + 100 * i) / (1.204 * C0), 0.0]])
            for i, tag in enumerate(room.mat_str)
        }
        files = {}
        for i, (tag, rows) in enumerate(matrices.items()):
            files[tag] = f"resistor_{i}.h5"
            with h5py.File(root / files[tag], "x") as out:
                out["DEF"] = rows
        folder = root
    else:
        matrices = read_materials(materials, ppw, sim, room.mat_str, design_band_hz=design_band_hz)
        files = {tag: f"{tag}.h5" for tag in matrices}
        folder = grid_folder(materials, ppw, fcc)
    SimMats(root).package(files, room.mat_str, folder)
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
    return grid, scene, matrices, sim.Ts


def read_scene(path: Path) -> Any:
    """Compare every inward triangle with the export after RoomGeo prunes the mesh."""
    from common.room_geo import RoomGeo

    room = RoomGeo(str(path))
    groups = json.loads(path.read_text(encoding="utf-8"))["mats_hash"]
    if room.mat_str != sorted(groups) or len(room.tris) != sum(
        len(g["tris"]) for g in groups.values()
    ):
        raise ValueError("upstream reader changed material groups or triangle count")
    for i, tag in enumerate(room.mat_str):
        group = groups[tag]
        expected = np.asarray(group["pts"])[np.asarray(group["tris"])]
        if not np.array_equal(room.pts[room.tris[room.mat_ind == i]], expected):
            raise ValueError(f"upstream reader changed triangles for {tag}")
    return room


@contextmanager
def scratch_directory() -> Iterator[None]:
    """Isolate the upstream voxelizer, which clears mmap_dat and replaces HDF5 files."""
    cwd = Path.cwd()
    with TemporaryDirectory() as folder:
        try:
            os.chdir(folder)
            yield
        finally:
            os.chdir(cwd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppw", type=int, required=True, choices=PPW_VALUES)
    parser.add_argument("--fcc", action="store_true")
    parser.add_argument("--reciprocal", action="store_true")
    parser.add_argument("--wave-band", nargs="*", type=int, metavar="HZ")
    parser.add_argument("--fmax", type=int, default=FMAX)
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--compiled", type=Path, default=None)
    parser.add_argument("--precision", choices=("double", "single"), default="double")
    parser.add_argument("--cuda-device", type=str, default=None)
    args = parser.parse_args()
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    fmax_hz = wave.validate_fmax_hz(args.fmax)
    default_band = (BAND[0], fmax_hz)
    band = None
    if args.wave_band is not None:
        band = tuple(args.wave_band) if args.wave_band else default_band
        wave.passband_hz(band, fmax_hz=fmax_hz)
    compiled = args.compiled.resolve(strict=True) if args.compiled is not None else None
    path, fits = Path("scene.json").resolve(strict=True), Path("fits").resolve(strict=True)
    with scratch_directory():
        room = read_scene(path)
        grid, scene, matrices, dt = voxelize(
            room,
            args.ppw,
            args.fcc,
            fits,
            design_band_hz=band or default_band,
            fmax_hz=fmax_hz,
        )
        samples, fractions = simulate(
            room,
            grid,
            scene,
            args.ppw,
            args.fcc,
            matrices,
            reciprocal=args.reciprocal,
            wave_band=band,
            compiled_executable=compiled,
            precision=args.precision,
            cuda_device=args.cuda_device,
            fmax_hz=fmax_hz,
            duration_s=args.duration_s,
        )
    payload: dict[str, Any] = {
        "samples": samples,
        "design_band_hz": band or default_band,
        "time_step_s": dt,
        "sources": room.Sxyz,
        "receivers": room.Rxyz,
        "reciprocal": args.reciprocal,
    }
    if compiled is not None:
        payload["monitor_energy_fraction"] = fractions
    else:
        payload["energy_fraction"] = fractions
    with Path("response.npz").open("xb") as stream:
        np.savez(stream, **payload)


if __name__ == "__main__":
    main()
