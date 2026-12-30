"""Compare wave and image-source steering on all forward-facing McVAMPIRE seats."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

import numpy as np
from compare_beamforming import (
    FREQUENCIES,
    Complex,
    Real,
    evaluate,
    improvements,
    spectrum,
    steering_models,
)
from download_mcvampire import ARCHIVE, CREDIT, verify_archive

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, iter_responses

if TYPE_CHECKING:
    from compare_measured_early import Experiment, SeatedMPV

    from cabinrir.solvers.pffdtd_adapter import WaveBandResponse

COMMON = (500 <= FREQUENCIES) & (FREQUENCIES <= 1800)


def band(samples: Real, rate: int) -> Complex:
    """Use the common frequencies at each record's own output clock."""
    return spectrum(samples, rate)[..., COMMON]


def reciprocity(forward: Real, reverse: Real) -> float:
    """Require < −40 dB waveform error on each M1 path in physical seat order."""
    if (
        forward.ndim != 3
        or not forward.size
        or reverse.shape != forward[:, :1].shape
        or not np.isfinite(forward).all()
        or not np.isfinite(reverse).all()
    ):
        raise ValueError("expected finite forward and reciprocal M1 records in seat order")
    reference = forward[:, 0]
    norm = np.linalg.norm(reference, axis=-1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("invalid forward M1 waveform")
    errors = np.linalg.norm(reference - reverse[:, 0], axis=-1) / norm
    if not np.all(errors < 0.01):
        raise ValueError("M1 reciprocity error must be below −40 dB on every seat")
    return float(errors.max())


def run_grid(
    mpv: SeatedMPV, data: Experiment, trial: Path, ppw: int
) -> tuple[WaveBandResponse, WaveBandResponse]:
    """Excite all eight seats, then excite just microphone one for the reverse check."""
    from cabinrir.solvers.pffdtd_adapter import simulate_wave_band

    shift, _, early = data.runs[0]
    settings = dict(
        spec=mpv.spec,
        profile=mpv.profile,
        source_positions=data.sources + shift,
        python_executable=trial / "env/bin/python",
        pffdtd_root=trial / "pffdtd",
        ppw=ppw,
        fcc=False,
    )
    mics = data.microphones + shift
    print(f"Cartesian {ppw} PPW, exciting M1 for the reverse check", file=sys.stderr)
    reverse = simulate_wave_band(
        mpv.shell, receiver_positions=mics[:1], direction="reciprocal", **settings
    )
    for lo, hi in (reverse.passband_hz, early.passband_hz):
        if lo > 500 or hi < 1800:
            raise ValueError("need the full 500–1800 Hz band")
    print(f"Cartesian {ppw} PPW, exciting all eight seats", file=sys.stderr)
    forward = simulate_wave_band(
        mpv.shell, receiver_positions=mics, direction="forward", **settings
    )
    return forward, reverse


def compare(archive: ZipFile, trial: Path, grids: list[int]) -> str:
    from compare_measured_early import experiment, seated_mpv

    from cabinrir.materials import Air
    from cabinrir.solvers.pffdtd_adapter import C0

    mpv = seated_mpv(Air(c0=C0))
    data = experiment(iter_responses(archive), drops_m=(0.06,), mpv=mpv)
    measured = band(data.raw, SAMPLE_RATE_HZ)
    controls = steering_models(data, placement=0)
    scores = {name: evaluate(a[..., COMMON], measured) for name, a in controls.items()}
    references = {name: scores[name][1] for name in ("Nearest", "Free", "Box", "MPV")}
    lines = [
        f"Mic 1 height {data.runs[0][0][2]:.2f} m, {C0} m/s, 500–1800 Hz.",
        "",
        "| Cartesian PPW | Max final energy fraction | Max relative M1 L2 error "
        "(native, 16, 48 kHz) | Max absolute ΔSIR change across clocks (dB) |",
        "| ---: | ---: | --- | ---: |",
    ]
    paired = [
        "| PPW | Wave at 16 kHz minus | Median (dB) | Max absolute (dB) "
        "| Better | By target seat (dB) |",
        "| ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for ppw in grids:
        forward, reverse = run_grid(mpv, data, trial, ppw)
        energy = max(forward.energy_fraction.max(), reverse.energy_fraction.max())
        errors = [reciprocity(forward.native_samples, reverse.native_samples)]
        changes = {}
        for rate in (16_000, 48_000):
            samples = forward.at_rate(rate)
            errors.append(reciprocity(samples, reverse.at_rate(rate)))
            target, changes[rate] = evaluate(band(samples, rate), measured)
            scores[f"Wave {ppw} at {rate // 1000} kHz"] = (target, changes[rate])
        delta = changes[16_000]
        clock = np.max(abs(delta - changes[48_000]))
        residuals = ", ".join(f"{e:.2e}" for e in errors)
        lines.append(f"| {ppw} | {energy:.3e} | {residuals} | {clock:.3e} |")
        for name, baseline in references.items():
            diff = delta - baseline
            seats = ", ".join(f"{v:+.2f}" for v in np.median(diff, axis=1))
            paired.append(
                f"| {ppw} | {name} | {np.median(diff):+.2f} | {abs(diff).max():.2f} "
                f"| {improvements(diff)}/{diff.size} | {seats} |"
            )
        references[f"Wave {ppw} at 16 kHz"] = delta

    lines.extend(
        [
            "",
            "| Steering | Target (dB) | ΔSIR (dB) | Positive |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, (target, delta) in scores.items():
        lines.append(
            f"| {name} | {np.median(target):+.2f} | {np.median(delta):+.2f} "
            f"| {improvements(delta)}/{delta.size} |"
        )
    return "\n".join([*lines, "", *paired])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument(
        "--ppw",
        type=int,
        choices=(10, 12),
        nargs="+",
        default=[10],
        help="Cartesian resolutions, nine excitations per grid (default 10)",
    )
    args = parser.parse_args(argv)
    trial = os.environ.get("CABINRIR_PFFDTD_TRIAL")
    if not trial:
        parser.error("set CABINRIR_PFFDTD_TRIAL to the trusted CPU experiment directory")
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = compare(archive, Path(trial), sorted(set(args.ppw)))
    except (OSError, ValueError, BadZipFile, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print("Translated points and evaluated simulated steering on measured 0° responses.\n")
    print(report)


if __name__ == "__main__":
    main()
