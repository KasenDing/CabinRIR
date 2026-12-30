"""Command-line interface for CabinRIR."""

import argparse
from pathlib import Path

from .geometry import load_cabin_spec


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m cabinrir")
    commands = parser.add_subparsers(required=True)
    validate = commands.add_parser("validate", help="Check a cabin envelope JSON file")
    validate.add_argument("path", type=Path)
    args = parser.parse_args()

    try:
        spec = load_cabin_spec(args.path)
        size = spec.minimum_feature_size_m()
    except OSError as exc:
        validate.error(str(exc))
    except ValueError as exc:
        validate.error(f"{args.path}: {exc}")

    print(
        f"Valid {spec.body_class} envelope | {spec.target_transition_hz:g} Hz | "
        f"minimum feature size {size:.4g} m"
    )


if __name__ == "__main__":
    main()
