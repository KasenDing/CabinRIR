"""Check MPV arrival timing and early energy, including held-out blocked onsets."""

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _arrivals.blocked import excess_samples
from _arrivals.early import (
    LATENCY_S,
    RATE,
    Array,
    Experiment,
    experiment,
    measured_arrivals,
    seated_mpv,
    window_db,
)
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from numpy.typing import NDArray
from scipy.signal import fftconvolve, firwin, resample_poly

from archive.compare_wave_steering import reciprocity, run_grid
from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, iter_responses
from cabinrir.materials import Air
from cabinrir.solvers.pffdtd_adapter import C0


def analysis_band(samples: Array, rate: int) -> Array:
    """Keep the measured clock and add the same 15 ms analysis delay to every path."""
    if rate == RATE:
        samples = resample_poly(samples, 3, 2, axis=-1) * (2 / 3)
    elif rate != SAMPLE_RATE_HZ:
        raise ValueError("expected 16 or 24 kHz impulse weights")
    taps = firwin(721, [600, 1600], window=("kaiser", 8.6), pass_zero=False, fs=SAMPLE_RATE_HZ)
    return fftconvolve(samples, taps.reshape((1,) * (samples.ndim - 1) + (-1,)), axes=-1)


def lags(samples: Array, seat: NDArray[np.intp], fraction: float) -> Array:
    """Signed differences within a sweep, one entry per unordered visible mic pair."""
    if samples.ndim != 2 or seat.shape != (len(samples),) or not 0 < fraction <= 1:
        raise ValueError("expected one seat per trace and a positive peak fraction up to one")
    amplitude = abs(samples)
    peak = amplitude.max(axis=-1, keepdims=True)
    if not np.all(np.isfinite(peak) & (peak > 0)):
        raise ValueError("each visible path needs a finite non-silent response")
    onset = np.argmax(amplitude >= fraction * peak, axis=1)
    return _differences(onset.astype(float), seat)


def _differences(values: Array, seat: NDArray[np.intp]) -> Array:
    i, j = np.triu_indices(len(values), k=1)
    same = seat[i] == seat[j]
    if not same.any():
        raise ValueError("need two visible microphones for at least one seat")
    return values[i[same]] - values[j[same]]


def blocked_timing(
    measured: Array,
    models: dict[str, Array],
    flight_samples: Array,
    visible: NDArray[np.bool_],
    blocked: NDArray[np.bool_],
) -> list[str]:
    """Score the lowest placement with a separate visible-only clock for each filtered sweep."""
    if blocked.dtype != bool or blocked.shape != visible.shape or (visible & blocked).any():
        raise ValueError("expected disjoint reference and blocked masks")
    if not blocked.any():
        return ["No blocked paths at the lowest placement."]
    rows = [
        f"Filtered onsets on {blocked.sum()} blocked paths, in samples at {SAMPLE_RATE_HZ} Hz.",
        "Closer counts strictly smaller errors than straight flight.",
        "",
        "| Fraction | Model | Median absolute error | P90 | Closer |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for fraction in (0.05, 0.10, 0.20):
        target = excess_samples(measured, flight_samples, visible, fraction)[blocked]
        straight = abs(target)
        rows.append(
            f"| {fraction:.2f} | Straight | {np.median(straight):.2f} | "
            f"{np.percentile(straight, 90):.2f} | — |"
        )
        for key, samples in models.items():
            predicted = excess_samples(samples, flight_samples, visible, fraction)[blocked]
            error = abs(predicted - target)
            rows.append(
                f"| {fraction:.2f} | {key} | {np.median(error):.2f} | "
                f"{np.percentile(error, 90):.2f} | {np.count_nonzero(error < straight)} |"
            )
    return rows


def summarize(data: Experiment, waves: dict[int, Array]) -> str:
    """Use the same visibility mask for all models, grids and placements."""
    visible = np.logical_and.reduce([r.path_counts[..., 0] > 0 for _, _, r in data.runs])
    seat = np.nonzero(visible)[0]
    flight = np.linalg.norm(data.sources[:, None] - data.microphones, axis=-1) / data.c0
    # Estimate the emission offset on the original full sweep, before any masking or filtering.
    arrival = measured_arrivals(data.raw, flight)[visible]
    filtered = analysis_band(data.raw, SAMPLE_RATE_HZ)
    measured = filtered[visible]
    expected = flight[visible] + LATENCY_S
    ordered = sorted(data.runs, key=lambda r: r[0][2], reverse=True)
    models = {"Direct": ordered[-1][2].by_order[..., 0, :]}
    for shift, _, response in ordered:
        models[f"MPV {shift[2]:.2f} m"] = response.samples
    reference = f"MPV {ordered[-1][0][2]:.2f} m"
    for ppw, pressure in waves.items():
        models[f"Wave {ppw}"] = pressure
    full = {key: analysis_band(x, RATE) for key, x in models.items()}
    traces = {key: x[visible] for key, x in full.items()}

    raw_error = abs(
        lags(data.raw[visible], seat, 0.1) - _differences(flight[visible] * SAMPLE_RATE_HZ, seat)
    )
    rows = [
        f"{len(seat)} visible paths at all heights, {data.c0} m/s. "
        f"Compare absolute lag errors at {SAMPLE_RATE_HZ} Hz. Wave and {reference} share a layout.",
        "",
        "| Peak fraction | Model | Pairs | Median (samples) | P90 | Mean |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
        f"| 0.1 | Raw vs flight | {raw_error.size} | {np.median(raw_error):.1f} | "
        f"{np.percentile(raw_error, 90):.1f} | {raw_error.mean():.2f} |",
    ]
    for fraction in (0.1, 0.2):
        observed = lags(measured, seat, fraction)
        for key, x in traces.items():
            error = abs(lags(x, seat, fraction) - observed)
            rows.append(
                f"| {fraction:.1f} | {key} | {error.size} | {np.median(error):.1f} | "
                f"{np.percentile(error, 90):.1f} | {error.mean():.2f} |"
            )
    rows.extend(
        [
            "",
            f"Window ratios in dB. Compare absolute paired errors with {reference}.",
            "",
            "| Split (ms) | Model | Measured | Predicted | Median Δ | Median absolute Δ | Closer |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for split in (2.5, 2.0, 3.0):
        target = window_db(measured, arrival, split, rate=SAMPLE_RATE_HZ)
        levels = {
            key: window_db(x, expected, split, rate=SAMPLE_RATE_HZ) for key, x in traces.items()
        }
        baseline = abs(levels[reference] - target)
        for key, level in levels.items():
            delta = level - target
            closer = "—" if key == reference else str(np.count_nonzero(abs(delta) < baseline))
            rows.append(
                f"| {split:.1f} | {key} | {np.median(target):.2f} | {np.median(level):.2f} | "
                f"{np.median(delta):+.2f} | {np.median(abs(delta)):.2f} | {closer} |"
            )
    rows.append("")
    rows.extend(
        blocked_timing(
            filtered,
            {k: full[k] for k in (reference, *(f"Wave {ppw}" for ppw in waves))},
            flight * SAMPLE_RATE_HZ,
            visible,
            ordered[-1][2].path_counts[..., 0] == 0,
        )
    )
    return "\n".join(rows)


def compare(archive: ZipFile, trial: Path, grids: list[int]) -> str:
    mpv = seated_mpv(Air(c0=C0))
    data = experiment(iter_responses(archive), mpv=mpv)
    # Only the lowest placement clears the wave stencils.
    lowest = replace(data, runs=[min(data.runs, key=lambda r: r[0][2])])
    checks = []
    waves = {}
    for ppw in grids:
        forward, reverse = run_grid(mpv, lowest, trial, ppw)
        if any(
            r.latency_s != LATENCY_S or r.passband_hz != (400, 1800) for r in (forward, reverse)
        ):
            raise ValueError("expected the wave band with 15 ms latency")
        native = reciprocity(forward.native_samples, reverse.native_samples)
        waves[ppw] = forward.at_rate(RATE)
        converted = reciprocity(waves[ppw], reverse.at_rate(RATE))
        checks.append(
            f"{ppw} PPW M1 relative error at native and 16 kHz clocks was {native:.2e} and {converted:.2e}."
        )
    return "\n\n".join([*checks, summarize(data, waves)])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument("--ppw", type=int, choices=(10, 12), nargs="+", default=[10])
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
    print(report)


if __name__ == "__main__":
    main()
