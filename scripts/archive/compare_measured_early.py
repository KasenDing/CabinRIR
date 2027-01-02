"""Compare measured mouth sweeps with the MPV or check placement of measured points."""

import argparse
import sys
from functools import partial
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from _arrivals import early
from download_mcvampire import ARCHIVE, CREDIT, verify_archive

from cabinrir.calibration.mcvampire import iter_responses
from cabinrir.surfaces import SURFACE_TAGS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--clearance",
        action="store_true",
        help="check all 88 mouth positions and 14 mics without rendering",
    )
    modes.add_argument(
        "--speaker-gaps",
        action="store_true",
        help="check nearest surfaces for six built-in speakers and 14 mics, and what lies "
        "directly above the mics, without rendering",
    )
    modes.add_argument(
        "--side-arrivals",
        action="store_true",
        help="check side-window delays against competing paths and measured mouth sweeps",
    )
    modes.add_argument(
        "--blocked-arrivals",
        action="store_true",
        help="compare released onsets with the earliest specular arrival on blocked paths",
    )
    modes.add_argument(
        "--yaw-occlusion",
        action="store_true",
        help="compare measured onset changes across adjacent angles where visibility changes",
    )
    modes.add_argument(
        "--scattering-limit",
        action="store_true",
        help="bound early window ratios when only scalar scattering changes",
    )
    modes.add_argument(
        "--compare-trim",
        action="store_true",
        help="compare two fixed trim profiles with measured microphone responses",
    )
    modes.add_argument(
        "--compare-profiles",
        type=Path,
        nargs=2,
        action="append",
        metavar=("REFERENCE", "CANDIDATE"),
        help="compare two saved material JSONs on the same fabric MPV without occupants",
    )
    modes.add_argument(
        "--cpu-rays",
        type=int,
        nargs="+",
        action="extend",
        metavar="SEED",
        help="compare CPU rays with up to two specular reflections for each ray seed "
        "(solvers-cpu extra, put the archive path first)",
    )
    modes.add_argument(
        "--ray-turns",
        type=int,
        nargs="+",
        action="extend",
        metavar="SEED",
        help="separate motion and rotation in ±90° mouth sweeps with CPU rays "
        "(solvers-cpu extra, put the archive path first)",
    )
    modes.add_argument(
        "--pool-rays",
        type=int,
        nargs="+",
        action="extend",
        metavar="SEED",
        help="pool window energies from 8192 rays per seed and compare each seed at the full "
        "ray count (at least two distinct seeds, solvers-cpu extra, put the archive path first)",
    )
    modes.add_argument(
        "--third-order",
        action="store_true",
        help="add a third reflection and compare window errors and spatial loss",
    )
    parser.add_argument(
        "--design-band",
        type=int,
        nargs=2,
        action="append",
        metavar=("LOW", "HIGH"),
        help="shared early design limits in Hz for --compare-trim or --compare-profiles "
        "(default 1500 4000). Score only 10 Hz bins inside the passband",
    )
    parser.add_argument(
        "--omit-surface",
        action="append",
        choices=sorted(SURFACE_TAGS),
        default=[],
        help="also score both profiles without paths that touch this material. "
        "Repeat to check each tag separately",
    )
    parser.add_argument(
        "--polarity",
        action="store_true",
        help="add a held-out microphone sign check to --compare-trim or --compare-profiles",
    )
    args = parser.parse_args(argv)
    if not (args.compare_trim or args.compare_profiles):
        for option, value in (
            ("--design-band", args.design_band),
            ("--polarity", args.polarity),
            ("--omit-surface", args.omit_surface),
        ):
            if value:
                parser.error(f"{option} requires --compare-trim or --compare-profiles")
    if args.ray_turns:
        from _arrivals.rays import compare_turns

        command = partial(compare_turns, seeds=args.ray_turns)
        description = "±90° mouths. Translated points, resampled and filtered recordings."
    elif args.cpu_rays or args.pool_rays:
        from _arrivals.rays import compare_rays

        command = partial(
            compare_rays, seeds=args.cpu_rays or args.pool_rays, pool=bool(args.pool_rays)
        )
        description = "Forward mouths. Translated points, resampled and filtered recordings."
    elif args.compare_trim or args.compare_profiles:
        from _arrivals import trim

        if args.compare_profiles and len(args.compare_profiles) != 1:
            parser.error("supply --compare-profiles only once")
        paths = tuple(args.compare_profiles[0]) if args.compare_profiles else None
        if args.design_band and len(args.design_band) != 1:
            parser.error("supply --design-band only once")
        band = tuple(args.design_band[0]) if args.design_band else trim.DESIGN
        if len(set(args.omit_surface)) != len(args.omit_surface):
            parser.error("supply each --omit-surface tag only once")
        command = partial(
            trim.compare,
            paths=paths,
            polarity=args.polarity,
            design_band_hz=band,
            omit_surfaces=tuple(args.omit_surface),
        )
        description = "Fixed fabric MPV. Released microphone signs and native measurement clock."
    elif args.scattering_limit:
        from _arrivals.scattering import compare as command

        description = "Fixed MPV impedance and placements. Independent reflected path attenuation."
    elif args.blocked_arrivals:
        from _arrivals.blocked import compare as command

        description = "Released 24 kHz forward responses without additional filtering and simulated path times."
    elif args.yaw_occlusion:
        from _arrivals.blocked import compare_yaw as command

        description = "Released 24 kHz mouth sweeps. Modeled visibility changes in a seated MPV."
    elif args.side_arrivals:
        from _arrivals.side import compare as command

        description = "Side-window timing, measured peak counts and cyclic yaw controls at 24 kHz."
    elif args.speaker_gaps:
        command = early.speaker_gaps
        description = "Translated positions. Signed gaps to the seated MPV air boundary."
    elif args.clearance:
        command = early.clearance
        description = "Translated positions. Minimum wall gaps and channels failing the grid check."
    else:
        command = partial(early.compare, max_order=3 if args.third_order else 2)
        description = "Translated positions and resampled, filtered impulse responses."
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = command(iter_responses(archive))
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print(description, end="\n\n")
    print(report)


if __name__ == "__main__":
    main()
