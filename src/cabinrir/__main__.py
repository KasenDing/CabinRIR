"""Command-line interface for CabinRIR."""

import argparse
from pathlib import Path

from .geometry import CabinSpec, load_cabin_spec


def _build_shell(spec: CabinSpec, args: argparse.Namespace) -> None:
    # Keep validate and --help available with only the standard library.
    try:
        from .geometry.interior import build_cabin
        from .geometry.shell import build_shell
    except ImportError as exc:
        raise ValueError(
            f"could not load geometry dependencies ({exc}). "
            'Install them with python -m pip install -e ".[geometry]"'
        ) from exc

    builder = build_cabin if args.interior else build_shell
    shell = builder(spec, seed=args.seed, c0=args.c0)
    if args.output:
        shell.export_obj(args.output)
    report = shell.report
    label = (
        f"{spec.body_class} with dashboard and console"
        if args.interior
        else f"Empty {spec.body_class}"
    )
    print(f"{label} | {report.triangle_count} triangles | air volume {report.volume_m3:.6f} m³")
    print(
        f"Minimum edge {report.minimum_edge_m:.6f} m | altitude {report.minimum_altitude_m:.6f} m"
    )
    for tag, area in report.area_by_tag_m2.items():
        print(f"  {tag:<18} {area:.6f} m²")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m cabinrir")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Check a JSON or YAML cabin specification")
    validate.add_argument("path", type=Path)
    build = commands.add_parser("build-shell", help="Build and verify a cabin on CPU")
    build.add_argument("path", type=Path)
    build.add_argument(
        "--interior",
        action="store_true",
        help="Include the dashboard and center console only (requires an interior layout)",
    )
    build.add_argument("--seed", type=int, default=0, help="Reproducibility seed (default 0)")
    build.add_argument("--c0", type=float, default=343.0, help="Sound speed in m/s (default 343)")
    build.add_argument("--output", type=Path, help="Write a new grouped .obj file")
    args = parser.parse_args()

    try:
        spec = load_cabin_spec(args.path)
        if args.command == "build-shell":
            _build_shell(spec, args)
            return
        size = spec.minimum_feature_size_m()
    except OSError as exc:
        commands.choices[args.command].error(str(exc))
    except ValueError as exc:
        commands.choices[args.command].error(f"{args.path}: {exc}")

    subject = "envelope" if spec.interior is None and spec.transducers is None else "configuration"
    print(
        f"Valid {spec.body_class} {subject} | {spec.target_transition_hz:g} Hz | "
        f"minimum feature size {size:.4g} m"
    )


if __name__ == "__main__":
    main()
