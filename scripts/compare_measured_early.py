"""Compare eight 0° mouth sweeps with early reflections in the synthetic MPV."""

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from numpy.typing import NDArray
from scipy.signal import fftconvolve, resample_poly
from trimesh.proximity import closest_point_naive

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, MeasuredResponse, iter_responses
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.materials import Air, load_material_profile
from cabinrir.rendering import EarlyBandResponse, early_impulses
from cabinrir.rendering._early_signal import LATENCY_S, _bandpass

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RATE = 16_000
AIR = Air(c0=343.0)
Array = NDArray[np.float64]


def measured_arrivals(samples: Array, flight_s: Array) -> Array:
    """Align one common offset per sweep using native-rate −20 dB onsets."""
    amplitude = abs(samples)
    peak = amplitude.max(axis=-1, keepdims=True)
    if not np.isfinite(peak).all() or (peak == 0).any():
        raise ValueError("each sweep needs a finite non-silent response at every microphone")
    onset_s = np.argmax(amplitude >= 0.1 * peak, axis=-1) / SAMPLE_RATE_HZ
    return flight_s + np.median(onset_s - flight_s, axis=1, keepdims=True)


def window_db(samples: Array, arrival_s: Array, split_ms: float) -> Array:
    """Energy after the split relative to the initial window, for each selected pair."""
    # Compare sample indices to fractional arrivals. Each window excludes its right edge.
    t = np.arange(samples.shape[-1]) - RATE * (arrival_s[..., None] + LATENCY_S)
    start, split, end = np.array([-0.5, split_ms, 10.0]) * RATE / 1000
    if (t[..., 0] > start).any() or (t[..., -1] + 1 < end).any():
        raise ValueError("recording does not cover both windows")
    power = samples**2
    first = np.sum(power, axis=-1, where=(start <= t) & (t < split))
    second = np.sum(power, axis=-1, where=(split <= t) & (t < end))
    if not (np.isfinite(first + second) & (first > 0) & (second > 0)).all():
        raise ValueError("each window must contain finite positive energy")
    return 10 * np.log10(second / first)


def summarize(
    measured: Array,
    arrival_s: Array,
    flight_s: Array,
    runs: list[tuple[float, float, EarlyBandResponse]],
) -> str:
    """Keep the same pairs across all heights, split times and reflection orders."""
    common = np.logical_and.reduce([r.path_counts[..., 0] > 0 for _, _, r in runs])
    if not common.any():
        raise ValueError("no common direct paths")
    rows = [
        f"Common direct visibility for {common.sum()} of {common.size} pairs.",
        "",
        "| Mic 1 Z (m) | Minimum gap (mm) | Direct | One bounce | Two bounces |",
        "| --- | --- | --- | --- | --- |",
    ]
    for z, gap, response in runs:
        counts = response.path_counts.sum(axis=(0, 1))
        rows.append(f"| {z:.2f} | {1000 * gap:.2f} | {counts[0]} | {counts[1]} | {counts[2]} |")
    rows.extend(
        [
            "",
            "Median window levels and median paired differences in dB.",
            "",
            "| Split (ms) | Mic 1 Z (m) | Measured | Up to one | Δ1 | Up to two | Δ2 | Closer |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for split in (2.5, 2.0, 3.0):
        reference = window_db(measured[common], arrival_s[common], split)
        for z, _, response in runs:
            row = f"| {split:.1f} | {z:.2f} | {np.median(reference):+.2f} |"
            errors = []
            for order in (1, 2):
                samples = response.by_order[common][:, : order + 1].sum(axis=1)
                model = window_db(samples, flight_s[common], split)
                error = model - reference
                errors.append(np.abs(error))
                row += f" {np.median(model):+.2f} | {np.median(error):+.2f} |"
            rows.append(row + f" {np.count_nonzero(errors[1] < errors[0])} |")
    return "\n".join(rows)


@dataclass(frozen=True, eq=False)
class Experiment:
    """The same point layout and translations for all MPV comparisons."""

    sources: Array
    microphones: Array
    raw: Array
    lengths: Array
    runs: list[tuple[Array, float, EarlyBandResponse]]


def experiment(
    responses: Iterable[MeasuredResponse], *, drops_m: tuple[float, ...] = (0.0, 0.03, 0.06)
) -> Experiment:
    """Use the dataset's seat order and one shared translation for each trial."""
    mouths = [r for r in responses if r.mouth_angle_deg == 0]
    if len(mouths) != 8:
        raise ValueError("expected eight forward-facing mouths in seat order")
    mics = mouths[0].microphones_m
    if mics.shape != (14, 3) or any(not np.array_equal(r.microphones_m, mics) for r in mouths):
        raise ValueError("expected the same 14 microphones in every sweep")
    sources = np.stack([r.source_m for r in mouths])
    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    profile = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")
    shell = build_cabin(spec, seats=True, occupants=False, c0=AIR.c0)
    seats = spec.interior
    overhead = resolve_transducers(spec).mic_array_layout
    if seats is None or seats.row_sizes != (2, 3, 3) or isinstance(overhead, str):
        raise ValueError("expected the three-row MPV and its overhead microphones")
    # Fit X with mouth centers. Use the offset acoustic points only for propagation.
    row_x = np.repeat([seats.row1_x, seats.row2_x, seats.row3_x], seats.row_sizes)
    dx = np.median(row_x - [r.center_m[0] for r in mouths])
    dy = -mics[12, 1]  # Microphone 13 on the centerline.
    runs = []
    for drop in drops_m:
        z = overhead[0].position_m[2] - drop
        shift = np.array([dx, dy, z])
        response = early_impulses(
            shell,
            spec=spec,
            profile=profile,
            source_positions=sources + shift,
            receiver_positions=mics + shift,
            sample_rate_hz=RATE,
            air=AIR,
            max_order=2,
        )
        _, gaps, _ = closest_point_naive(shell.mesh, np.vstack([sources, mics]) + shift)
        runs.append((shift, float(gaps.min()), response))
    env = spec.envelope
    lengths = np.array([env.cabin_length, env.cabin_width_shoulder, env.cabin_height])
    return Experiment(sources, mics, np.stack([r.rirs for r in mouths]), lengths, runs)


def compare(responses: Iterable[MeasuredResponse]) -> str:
    data = experiment(responses)
    sources, mics, raw = data.sources, data.microphones, data.raw
    flight = np.linalg.norm(sources[:, None] - mics, axis=-1) / AIR.c0
    arrival = measured_arrivals(raw, flight)
    converted = resample_poly(raw, RATE, SAMPLE_RATE_HZ, axis=-1)
    measured = fftconvolve(converted, _bandpass(RATE)[None, None], axes=-1)

    dx, dy, _ = data.runs[0][0]
    runs = [(shift[2], gap, response) for shift, gap, response in data.runs]
    return (
        f"Assumed MPV placement with mic 1 at X {dx:.3f} m and Y {dy:.3f} m. "
        "Each Δ is model minus measurement.\n\n" + summarize(measured, arrival, flight, runs)
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    args = parser.parse_args(argv)
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = compare(iter_responses(archive))
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print("Translated positions and resampled, filtered impulse responses.\n")
    print(report)


if __name__ == "__main__":
    main()
