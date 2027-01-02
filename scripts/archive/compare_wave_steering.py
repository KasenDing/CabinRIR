"""Compare wave and image-source steering on measured McVAMPIRE sweeps."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _steering.weights import (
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
from cabinrir.calibration.spatial import spatial_loss

if TYPE_CHECKING:
    from _arrivals.early import Experiment, SeatedMPV
    from _steering.overlap import Overlap

    from cabinrir.solvers.pffdtd_adapter import WaveBandResponse

COMMON = (500 <= FREQUENCIES) & (FREQUENCIES <= 1800)


def band(samples: Real, rate: int) -> Complex:
    """Use the common frequencies at each record's own output clock."""
    return spectrum(samples, rate)[..., COMMON]


def array_loss(predicted: Complex, measured: Complex) -> Real:
    """Equal weight per crossover bin, one relative field loss per forward seat."""
    if (
        predicted.ndim != 3
        or predicted.shape != measured.shape
        or predicted.shape[-1] != len(FREQUENCIES)
    ):
        raise ValueError("expected matching seat, microphone and full steering frequency axes")
    overlap = (1200 <= FREQUENCIES) & (FREQUENCIES <= 1800)
    return spatial_loss(predicted[..., overlap], measured[..., overlap])


def _array_table(losses: dict[str, dict[int, Real]]) -> list[str]:
    rows = [
        "Relative array loss, 1200–1800 Hz at 10 Hz intervals. Lower is better. "
        "Compare the 16 kHz results by seat. Clock is the largest absolute seat change at 48 kHz.",
        "",
        "| Model | Mean | Beats MPV | Beats Box | Clock | Loss by seat |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, rates in losses.items():
        values = rates[16_000]
        counts = [improvements(losses[key][16_000] - values) for key in ("MPV", "Box")]
        clock = f"{abs(values - rates[48_000]).max():.3e}" if 48_000 in rates else "—"
        seats = ", ".join(f"{value:.6f}" for value in values)
        rows.append(
            f"| {name} | {values.mean():.6f} | {counts[0]}/{values.size} | "
            f"{counts[1]}/{values.size} | {clock} | {seats} |"
        )
    return rows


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


def early_pairs(mpv: SeatedMPV, data: Experiment) -> dict[int, tuple[Real, Real]]:
    """Render both rates and independently exchange source and microphone one."""
    from cabinrir.rendering import early_impulses

    shift, _, original = data.runs[0]
    sources = data.sources + shift
    mics = data.microphones + shift
    pairs = {}
    for rate in (16_000, 48_000):
        settings = dict(
            spec=mpv.spec, profile=mpv.profile, air=mpv.air, sample_rate_hz=rate, max_order=2
        )
        forward = (
            original
            if rate == original.sample_rate_hz
            else early_impulses(
                mpv.shell, source_positions=sources, receiver_positions=mics, **settings
            )
        )
        reverse = early_impulses(
            mpv.shell, source_positions=mics[:1], receiver_positions=sources, **settings
        )
        for response in (forward, reverse):
            lo, hi = response.passband_hz
            if response.latency_s != 0.015 or lo > 1200 or hi < 4000:
                raise ValueError("early paths need 15 ms latency and 1200–4000 Hz coverage")
        a, b = forward.samples, reverse.samples.swapaxes(0, 1)
        reciprocity(a, b)
        pairs[rate] = a, b
    return pairs


def cross(
    wave: Real, back: Real, early: tuple[Real, Real], rate: int
) -> tuple[Real, float, Overlap]:
    """Cross the forward pressure and the M1 check on their shared emission clock."""
    from _steering.overlap import overlap

    from cabinrir.solvers.crossover import combine_bands

    def combine(low: Real, high: Real) -> Real:
        samples, latency = combine_bands(
            low, high, sample_rate_hz=rate, crossover_hz=1500, wave_delay_samples=0
        )
        if latency != round(0.008 * rate) or samples.shape[-1] != round(0.096 * rate):
            raise ValueError("expected the full 96 ms record with 8 ms crossover latency")
        return samples

    samples = combine(wave, early[0])
    error = reciprocity(samples, combine(back, early[1]))
    return samples, error, overlap(wave, early[0], samples, rate)


def compare(
    archive: ZipFile,
    trial: Path,
    grids: list[int],
    *,
    hybrid: bool = False,
    yaw_csv: Path | None = None,
    spatial: bool = False,
) -> str:
    from _arrivals.early import experiment, seated_mpv

    from cabinrir.materials import Air
    from cabinrir.solvers.pffdtd_adapter import C0

    if spatial and not hybrid:
        raise ValueError("--spatial requires --hybrid")
    mpv = seated_mpv(Air(c0=C0))
    records = list(iter_responses(archive)) if yaw_csv is not None else None
    data = experiment(
        records if records is not None else iter_responses(archive), drops_m=(0.06,), mpv=mpv
    )
    method = "Hybrid" if hybrid else "Wave"
    transform = spectrum if hybrid else band
    measured = transform(data.raw, SAMPLE_RATE_HZ)
    pairs = early_pairs(mpv, data) if hybrid else {}
    models = {
        name: a if hybrid else a[..., COMMON]
        for name, a in steering_models(data, placement=0).items()
    }
    scores = {name: evaluate(a, measured) for name, a in models.items()}
    references = {name: scores[name][1] for name in ("Nearest", "Free", "Box", "MPV")}
    lines = [
        f"Mic 1 height {data.runs[0][0][2]:.2f} m, {C0} m/s, 500–{4000 if hybrid else 1800} Hz.",
        "",
        "| Cartesian PPW | Max final energy fraction | Max relative M1 L2 error "
        "(native, 16, 48 kHz) | Max absolute ΔSIR change across clocks (dB) |",
        "| ---: | ---: | --- | ---: |",
    ]
    paired = [
        f"| PPW | {method} at 16 kHz minus | Median (dB) | Max absolute (dB) "
        "| Better | By target seat (dB) |",
        "| ---: | --- | ---: | ---: | ---: | --- |",
    ]
    diagnostics = [
        "| PPW | Rate (Hz) | Hybrid M1 error | Channel min (dB) | Array min (dB) "
        "| Array step (dB) | Steering step (°) | Worst channel |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    losses: dict[str, dict[int, Real]] = {}
    if spatial:
        for key in ("Free", "Box", "MPV direct", "MPV"):
            losses[key] = {16_000: array_loss(models[key], measured)}
        losses["MPV"][48_000] = array_loss(spectrum(pairs[48_000][0], 48_000), measured)
    for ppw in grids:
        forward, reverse = run_grid(mpv, data, trial, ppw)
        if hybrid and (
            any(r.latency_s != 0.015 for r in (forward, reverse))
            or forward.passband_hz != reverse.passband_hz
        ):
            raise ValueError("need matching wave passbands and 15 ms latency")
        energy = max(forward.energy_fraction.max(), reverse.energy_fraction.max())
        errors = [reciprocity(forward.native_samples, reverse.native_samples)]
        changes = {}
        for rate in (16_000, 48_000):
            samples = forward.at_rate(rate)
            back = reverse.at_rate(rate)
            errors.append(reciprocity(samples, back))
            if spatial:
                # Use the complete wave record before the low-pass FIR suppresses its upper edge.
                losses.setdefault(f"Wave {ppw}", {})[rate] = array_loss(
                    spectrum(samples, rate), measured
                )
            if hybrid:
                samples, error, check = cross(samples, back, pairs[rate], rate)
                levels = " | ".join(f"{v:.4f}" for v in check[:4])
                diagnostics.append(
                    f"| {ppw} | {rate} | {error:.3e} | {levels} | {check.worst_channel} |"
                )
            name = f"{method} {ppw} at {rate // 1000} kHz"
            models[name] = transform(samples, rate)
            if spatial:
                losses.setdefault(f"Hybrid {ppw}", {})[rate] = array_loss(models[name], measured)
            target, changes[rate] = evaluate(models[name], measured)
            scores[name] = (target, changes[rate])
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
        references[f"{method} {ppw} at 16 kHz"] = delta

    if hybrid:
        # Compare the early control and Box at the wave placement and sound speed.
        diff = references["MPV"] - references["Box"]
        lines.extend(
            [
                "",
                *diagnostics,
                "",
                f"MPV minus Box, paired ΔSIR at this placement: {np.median(diff):+.2f} dB median, "
                f"{improvements(diff)}/{diff.size} better.",
            ]
        )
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
    lines.extend(["", *paired])
    if spatial:
        lines.extend(["", *_array_table(losses)])
    if yaw_csv is not None and records is not None:
        from _steering.yaw import ordered_sweeps, yaw_report

        sweeps = transform(ordered_sweeps(records), SAMPLE_RATE_HZ)
        lines.extend(["", yaw_report(models, sweeps, yaw_csv)])
    return "\n".join(lines)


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
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="cross wave and early pressure at 1500 Hz and score 500–4000 Hz",
    )
    parser.add_argument(
        "--yaw-csv",
        type=Path,
        metavar="FILE",
        help="also score all measured target and interferer angles and save to a new CSV",
    )
    parser.add_argument(
        "--spatial",
        action="store_true",
        help="also compare 0° microphone vectors at 1200–1800 Hz (requires --hybrid)",
    )
    args = parser.parse_args(argv)
    if args.spatial and not args.hybrid:
        parser.error("--spatial requires --hybrid")
    if args.yaw_csv is not None:
        if args.yaw_csv.exists() or args.yaw_csv.is_symlink():
            parser.error("choose a new file for --yaw-csv")
        if not args.yaw_csv.parent.is_dir():
            parser.error("choose an existing directory for --yaw-csv")
    trial = os.environ.get("CABINRIR_PFFDTD_TRIAL")
    if not trial:
        parser.error("set CABINRIR_PFFDTD_TRIAL to the trusted CPU experiment directory")
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = compare(
                archive,
                Path(trial),
                sorted(set(args.ppw)),
                hybrid=args.hybrid,
                yaw_csv=args.yaw_csv,
                spatial=args.spatial,
            )
    except (OSError, ValueError, BadZipFile, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    sweeps = "responses at all mouth angles" if args.yaw_csv is not None else "0° responses"
    print(f"Translated points and evaluated simulated steering on measured {sweeps}.\n")
    print(report)


if __name__ == "__main__":
    main()
