"""Reproduce material checks or export carpet profiles and tube readings with NumPy."""

import argparse
from pathlib import Path

if __package__:
    from ._material_checks import EXAMPLE, carpets, installed, pads, roof, seats, textiles
else:
    from _material_checks import EXAMPLE, carpets, installed, pads, roof, seats, textiles

# Preserve the imports used by the array examples and carpet comparisons.
__all__ = [
    "CARPETS",
    "EXAMPLE",
    "carpet_bounds",
    "corduroy_bounds",
    "export_carpets",
    "seat_cutouts",
]
CARPETS = carpets.CARPETS
carpet_bounds = carpets.carpet_bounds
corduroy_bounds = textiles.corduroy_bounds
export_carpets = carpets.export_carpets
seat_cutouts = seats.seat_cutouts

TOPICS = {
    "installed": installed.tables,
    "roof": roof.tables,
    "seats": seats.tables,
    "pads": pads.tables,
    "carpets": carpets.tables,
    "textiles": textiles.tables,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--topic",
        action="append",
        choices=TOPICS,
        help="Run one group of offline checks. Repeat for more groups. Each runs once "
        "in report order. Omit to run all six.",
    )
    parser.add_argument(
        "--export-carpets",
        type=Path,
        action="append",
        metavar="DIR",
        help="write C3–C5 profiles and comparison CSVs to a new directory instead of the report",
    )
    parser.add_argument("--jute-csv", type=Path, help="numeric S1 Data cells A3:D2878, no headers")
    parser.add_argument(
        "--cabin",
        action="store_true",
        help="include hatchback and sedan comparisons (geometry extra)",
    )
    args = parser.parse_args(argv)
    if args.export_carpets:
        if len(args.export_carpets) != 1 or args.cabin or args.jute_csv or args.topic:
            parser.error("use --export-carpets once, without report options")
        try:
            export_carpets(args.export_carpets[0])
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return

    tables: list[str] = []
    for name, run in TOPICS.items():
        if not args.topic or name in args.topic:
            tables.extend(run())
    print("\n\n".join(tables))
    if args.cabin:
        try:
            print("\n" + seats.cabin_comparison())
            print("\n" + seats.sedan_trim_comparison())
        except ImportError as exc:
            parser.error(f'{exc}. Install with python -m pip install -e ".[geometry]"')
    if args.jute_csv:
        try:
            print("\n" + pads.jute_comparison(args.jute_csv))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
