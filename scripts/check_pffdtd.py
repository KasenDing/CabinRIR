"""Fit materials in CabinRIR or run the occupied hatchback in the PFFDTD CPU environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu
from cabinrir.solvers._pffdtd_cpu import DRIVE, DURATION


def prepare_materials(scene: Path, profile_path: Path, root: Path, ppws: list[int]) -> None:
    """Run in the CabinRIR environment. Fit every grid before creating files."""
    from cabinrir._config import unique_fields
    from cabinrir.materials import load_material_profile
    from cabinrir.solvers.pffdtd_adapter import _write_materials

    if root.exists():
        raise FileExistsError(f"choose a new output directory: {root}")
    profile = load_material_profile(profile_path)
    data = json.loads(scene.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(data, dict) or not isinstance(data.get("mats_hash"), dict):
        raise ValueError("expected material groups in mats_hash")
    grids = [(ppw, fcc) for ppw in ppws for fcc in (False, True)]
    for folder, fits in _write_materials(root, profile, data["mats_hash"], grids).items():
        tag, worst = max(fits.items(), key=lambda item: item[1].max_error)
        print(f"{folder.name}: {len(fits)} tags, worst {tag} {worst.max_error:.6g}")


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


def run_grid(
    path: Path, ppw: int, fcc: bool, materials: Path | None = None, *, compiled: Path | None = None
) -> np.ndarray:
    """Isolate the upstream solver even if one of its checks raises."""
    # PFFDTD clears mmap_dat relative to the working directory and replaces HDF5 files.
    path = path.resolve(strict=True)
    if materials is not None:
        materials = materials.resolve(strict=True)
    if compiled is not None:
        compiled = compiled.resolve(strict=True)
    with cpu.scratch_directory():
        return _run_in_scratch(path, ppw, fcc, materials, compiled)


def _run_in_scratch(
    path: Path, ppw: int, fcc: bool, materials: Path | None, compiled: Path | None
) -> np.ndarray:
    room = cpu.read_scene(path)
    if (
        room.tris.shape != (410, 3)
        or room.Nmat != 8
        or not np.all(room.mat_side == 2)
        or not np.isclose(-room.vol, 2.5086570407994855, rtol=1e-10, atol=0)
        or not np.array_equal(room.Sxyz, [[0.81, -0.05, 0.77], [0.855, 0.05, 0.80]])
        or not np.array_equal(room.Rxyz, [[1.24, 0.045, 0.86], [1.15, -0.035, 0.70]])
    ):
        raise ValueError("expected the occupied hatchback from docs/specs/pffdtd_scene.md")
    grid, scene, matrices, dt = cpu.voxelize(room, ppw, fcc, materials)
    args = room, grid, scene, ppw, fcc, matrices
    checks = []

    def check(engine: Any) -> None:
        from _compiled_wave import run

        assert compiled is not None
        checks.append(run(compiled, engine))

    callback = check if compiled is not None else None
    forward, first = cpu.simulate(*args, reciprocal=False, check_excitation=callback)
    reverse, second = cpu.simulate(*args, reciprocal=True, check_excitation=callback)
    fractions = np.concatenate((first, second))
    error = reciprocity_db(forward, reverse)
    print(
        f"Reference {ppw} PPW {'FCC' if fcc else 'Cartesian'} | worst {error:.2f} dB | "
        f"remaining {min(fractions):.4g} to {max(fractions):.4g}",
        flush=True,
    )
    if compiled is not None:
        paths, corners, microphones = zip(*checks, strict=True)
        split = len(forward)
        native = reciprocity_db(np.stack(paths[:split]), np.stack(paths[split:]))
        print(
            f"Compiled {ppw} PPW {'FCC' if fcc else 'Cartesian'} | worst {native:.2f} dB | "
            f"corner {max(corners):.3e} | microphone {max(microphones):.3e}",
            flush=True,
        )
    return octave_spectrum(forward, dt)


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fit",
        nargs=2,
        type=Path,
        metavar=("PROFILE", "DIR"),
        help="fit exposed materials in CabinRIR and exit",
    )
    mode.add_argument("--materials", type=Path, help="use a fresh --fit directory with PFFDTD")
    parser.add_argument(
        "--compiled",
        type=Path,
        metavar="EXE",
        help="also check a trusted PFFDTD double-precision CPU executable",
    )
    args = parser.parse_args()
    if args.compiled is not None and args.fit:
        parser.error("--compiled needs a simulation, use --materials with the fitted directory")
    ppws = sorted(set(args.ppw))
    if args.fit:
        prepare_materials(args.scene, *args.fit, ppws)
        return
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    path = args.scene.resolve(strict=True)
    print("Boundaries:", args.materials or "synthetic resistors", flush=True)
    previous = {}
    for ppw in ppws:
        for fcc in (False, True):
            spectrum = run_grid(path, ppw, fcc, args.materials, compiled=args.compiled)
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
