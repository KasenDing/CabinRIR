"""Evaluate simulated steering on measured in-car transfer functions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _steering.weights import Complex, evaluate, improvements, spectrum, steering_models
from download_mcvampire import ARCHIVE, CREDIT, verify_archive

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, SAMPLE_RATE_HZ, iter_responses

if TYPE_CHECKING:
    from _arrivals.early import Experiment


def compare(data: Experiment) -> str:
    measured = spectrum(data.raw, SAMPLE_RATE_HZ)
    rows = [
        "| Mic 1 Z (m) | Steering | Target (dB) | ΔSIR (dB) | Positive |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    paired = [
        "| Mic 1 Z (m) | MPV minus | Median (dB) | Better | By target seat (dB) |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for index, (shift, _, _) in enumerate(data.runs):
        models = steering_models(data, index)
        z = shift[2]
        scores = {}
        for name, model in models.items():
            target, delta = evaluate(model, measured)
            scores[name] = delta
            rows.append(
                f"| {z:.2f} | {name} | {np.median(target):+.2f} | {np.median(delta):+.2f} "
                f"| {improvements(delta)}/{delta.size} |"
            )
        for name in ("Nearest", "Free", "Box"):
            diff = scores["MPV"] - scores[name]
            seats = ", ".join(f"{v:+.2f}" for v in np.median(diff, axis=1))
            paired.append(
                f"| {z:.2f} | {name} | {np.median(diff):+.2f} | {improvements(diff)}/{diff.size} "
                f"| {seats} |"
            )
    return "\n".join([*rows, "", *paired])


def free_controls(free: Complex) -> tuple[Complex, Complex]:
    """Update the free-space phase or magnitude alone, keeping the other at 0°."""
    forward = free[:, [MOUTH_ANGLES_DEG.index(0)]]
    return abs(forward) * (free / abs(free)), abs(free) * (forward / abs(forward))


def compare_positions(archive: ZipFile) -> str:
    """Use the hybrid comparison's placement and air for every mouth position."""
    from _arrivals.early import experiment, seated_mpv
    from _steering.yaw import position_report

    from cabinrir.materials import Air
    from cabinrir.solvers.pffdtd_adapter import C0

    data = experiment(
        iter_responses(archive), drops_m=(0.06,), mpv=seated_mpv(Air(c0=C0)), all_angles=True
    )

    def by_angle(x: Complex) -> Complex:
        return x.reshape(-1, len(MOUTH_ANGLES_DEG), *x.shape[1:])

    models = {name: by_angle(model) for name, model in steering_models(data, 0).items()}
    models["Free phase only"], models["Free level only"] = free_controls(models["Free"])
    return position_report(models, by_angle(spectrum(data.raw, SAMPLE_RATE_HZ)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument(
        "--target-position", action="store_true", help="update steering at known target angles"
    )
    args = parser.parse_args(argv)
    try:
        verify_archive(args.archive)
        from _arrivals.early import experiment

        with ZipFile(args.archive) as archive:
            if args.target_position:
                report = compare_positions(archive)
            else:
                report = compare(experiment(iter_responses(archive)))
    except (OSError, BadZipFile, ValueError) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    if args.target_position:
        print("Translated points and updated omnidirectional steering at known mouth positions.")
        print("Mic 1 at 1.21 m, 343.2 m/s, 500–4000 Hz.\n")
    else:
        print("Translated points and evaluated simulated weights on measured 0° responses.\n")
    print(report)


if __name__ == "__main__":
    main()
