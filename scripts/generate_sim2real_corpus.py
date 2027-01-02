"""Generate matched multi-vehicle RIR corpora (Shoebox ISM, CPU GA, CabinRIR Hybrid).

Writes HDF5 RIRTensor files and a SHA-256 verified manifest.json strictly to an
external output directory outside Git. All three generators share identical
cabin transducer coordinates, seated talker mouth poses, and literature-sourced
material draws per vehicle variant seed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _speech_ml.corpus import (
    GENERATORS,
    HELD_OUT_VEHICLES,
    TRAIN_VEHICLES,
    build_vehicle_corpus,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="External output directory for HDF5 RIR tensors and manifest.json (never in Git)",
    )
    parser.add_argument(
        "--generators",
        nargs="+",
        choices=GENERATORS,
        default=["shoebox_ism", "cpu_ga"],
        help="RIR generators to synthesize on matched cabin geometries",
    )
    parser.add_argument(
        "--train-vehicles",
        nargs="+",
        default=list(TRAIN_VEHICLES),
        help="Training vehicle presets (default: hatchback sedan suv coupe pickup)",
    )
    parser.add_argument(
        "--held-out-vehicles",
        nargs="+",
        default=list(HELD_OUT_VEHICLES),
        help="Held-out vehicle presets excluded from training (default: mpv_3row)",
    )
    parser.add_argument(
        "--variants-per-vehicle",
        type=int,
        default=2,
        help="Number of seeded material/cabin variants per vehicle (variant 0 uses default profile)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        choices=(16000, 48000),
        default=16000,
        help="Output RIR sample rate in Hz",
    )
    parser.add_argument(
        "--base-seed", type=int, default=100, help="Deterministic base integer seed"
    )
    parser.add_argument("--n-rays", type=int, default=2048, help="Ray count for cpu_ga")
    parser.add_argument("--ppw", type=int, default=10, help="Grid PPW for cabinrir_hybrid")
    parser.add_argument("--pffdtd-python", type=Path, help="Python executable for PFFDTD")
    parser.add_argument("--pffdtd-root", type=Path, help="Root checkout of bsxfun/pffdtd")
    parser.add_argument(
        "--compiled-executable",
        type=Path,
        default=None,
        help="Optional compiled PFFDTD CUDA/C binary path (e.g. fdtd_main_gpu_double.x)",
    )
    parser.add_argument(
        "--precision",
        choices=("double", "single"),
        default="double",
        help="Compiled PFFDTD solver precision",
    )
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="Optional CUDA device index for compiled PFFDTD GPU runs",
    )
    parser.add_argument(
        "--max-branches",
        type=int,
        default=None,
        help="Optional passive boundary fit branch limit (1-12) for PFFDTD",
    )
    parser.add_argument(
        "--fmax-hz",
        type=int,
        default=None,
        help="Optional PFFDTD upper frequency limit in Hz",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = build_vehicle_corpus(
            args.output_dir,
            generators=tuple(args.generators),
            train_vehicles=tuple(args.train_vehicles),
            held_out_vehicles=tuple(args.held_out_vehicles),
            variants_per_vehicle=args.variants_per_vehicle,
            sample_rate_hz=args.sample_rate,
            base_seed=args.base_seed,
            n_rays=args.n_rays,
            ppw=args.ppw,
            python_executable=args.pffdtd_python,
            pffdtd_root=args.pffdtd_root,
            compiled_executable=args.compiled_executable,
            precision=args.precision,
            cuda_device=args.cuda_device,
            max_branches=args.max_branches,
            fmax_hz=args.fmax_hz,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(
        f"Generated {len(manifest.entries)} RIR tensors across {list(manifest.generators)} -> "
        f"{args.output_dir / 'manifest.json'}",
        file=sys.stdout,
    )


if __name__ == "__main__":
    main()
