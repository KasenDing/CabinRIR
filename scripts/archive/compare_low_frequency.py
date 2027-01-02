"""Compare low-frequency MPV point responses with omitted measured microphone sites."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _modal_array import load_layout
from check_pffdtd import reciprocity_db

from archive.check_cabin_modes import BAND_EDGE_HZ, interior_operator
from cabinrir.solvers import _pffdtd_cpu as cpu


def _run(
    grid: Any,
    scene: Any,
    ppw: int,
    materials: dict[str, np.ndarray],
    inside: np.ndarray,
    sources: np.ndarray,
    receivers: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    signals, fractions = [], []
    for source in sources:
        com = cpu.prepare_points(grid, scene, source, receivers, fcc=False)
        if not inside.flat[com.in_ixyz].all() or not inside.flat[com.out_ixyz].all():
            raise ValueError("interpolation stencil outside the cabin")
        com.prepare_source_signals(0.085, sig_type="impulse")
        com.in_sigs[:, 1] = -com.in_sigs[:, 0]
        engine = cpu.load_engine(com, ppw, False, list(materials), materials, energy_on=True)
        # The pinned energy calculation needs the state rebound after every step.
        for n in range(engine.Nt):
            engine.run_steps(n, 1)
        if np.any(engine.u0[~inside]) or np.any(engine.u1[~inside]):
            raise ValueError("pressure outside the cabin")
        fractions.append(cpu.check_energy(engine.H_tot, engine.E_lost, engine.E_in, 2))
        signals.append(cpu.receiver_signals(engine))
    return np.stack(signals), fractions


def run(
    path: Path, points: np.ndarray, resolution: int
) -> tuple[dict[str, tuple[np.ndarray, float]], list[str]]:
    """Keep the two wall settings on identical links and physical endpoints."""
    if resolution not in (16, 20) or points.shape != (22, 3) or not np.isfinite(points).all():
        raise ValueError("expected the complete layout at 16 or 20 PPW")
    import h5py
    from fdtd.sim_mats import SimMats

    path = path.resolve(strict=True)
    # The common CPU helper expresses this spacing at 2 kHz.
    ppw, remainder = divmod(resolution * BAND_EDGE_HZ, cpu.FMAX)
    if remainder:
        raise ValueError("incompatible reference grid")
    waves, rows = {}, []
    with cpu.scratch_directory():
        room = cpu.read_scene(path)
        grid, scene, materials, dt = cpu.voxelize(room, ppw, False, None)
        _, inside = interior_operator(tuple(grid.Nxyz), scene.bn_ixyz, scene.adj_bn, scene.VV)
        sources, receivers = points[:8], points[8:]
        for factor in (1, 10):
            if factor == 10:
                root = Path.cwd()
                files = {}
                for i, (name, matrix) in enumerate(materials.items()):
                    files[name] = f"resistance_{i}.h5"
                    matrix[:, 1] *= factor
                    with h5py.File(root / files[name], "x") as out:
                        out["DEF"] = matrix
                SimMats(root).package(files, room.mat_str, root)
            forward, a = _run(grid, scene, ppw, materials, inside, sources, receivers)
            reverse, b = _run(grid, scene, ppw, materials, inside, receivers, sources)
            worst = reciprocity_db(forward, reverse)
            label = f"{resolution} PPW, {factor}×"
            rows.append(f"| {label} | {max(a + b):.6f} | {worst:.2f} |")
            waves[label] = forward, dt
    return waves, rows


def main() -> None:
    from _cross_ratios import CROSS_HZ, cross_report
    from _field_prediction import report
    from _mode_prediction import FREQUENCIES_HZ

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--wave", type=Path, metavar="DIR", help="MPV scenes from check_cabin_modes.py --export"
    )
    mode.add_argument(
        "--box",
        action="store_true",
        help="Compare the second-order shoebox in the CabinRIR environment",
    )
    parser.add_argument("archive", type=Path, help="In-Car McVAMPIRE V1.0 ZIP")
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument(
        "--polarity", action="store_true", help="also reverse one measured channel at a time"
    )
    diagnostic.add_argument(
        "--cross-ratios",
        action="store_true",
        help="compare four-path ratios at 140–160 and 293–313 Hz instead of predicting sites",
    )
    args = parser.parse_args()
    if args.wave and not __debug__:
        parser.error("PFFDTD requires Python assertions")
    points, mouths, _, credit = load_layout(args.archive)
    points += [0.635, -0.420, 1.21]
    box = None
    waves = {}
    rows = [credit]
    if args.box:
        from _shoebox import steering

        from cabinrir.geometry import load_cabin_spec

        spec = load_cabin_spec(
            Path(__file__).resolve().parents[2] / "configs/vehicles/mpv_3row.json"
        )
        env = spec.envelope
        lengths = np.array([env.cabin_length, env.cabin_width_shoulder, env.cabin_height])
        hz = CROSS_HZ if args.cross_ratios else FREQUENCIES_HZ
        _, box = steering(lengths, points[:8], points[8:], hz, cpu.C0)
    else:
        path = args.wave.resolve() / "seats.json"
        rows += [
            "",
            "| MPV | Maximum final energy fraction | Worst reciprocal error (dB) |",
            "| --- | ---: | ---: |",
        ]
        for resolution in (16, 20):
            responses, diagnostics = run(path, points, resolution)
            waves.update(responses)
            rows.extend(diagnostics)
    print("\n".join(rows))
    if args.cross_ratios:
        print(cross_report(points, mouths, waves, box=box))
    else:
        print(report(points, mouths, waves, box=box, polarity=args.polarity))


if __name__ == "__main__":
    main()
