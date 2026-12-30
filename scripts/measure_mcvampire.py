"""Summarize the verified local In-Car McVAMPIRE V1.0 archive without resampling."""

import argparse
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import median
from zipfile import BadZipFile, ZipFile

import numpy as np
from download_mcvampire import ARCHIVE, CREDIT, verify_archive

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, MeasuredResponse, iter_responses
from cabinrir.calibration.metrics import evaluate_rirs
from cabinrir.geometry import CabinEnvelope, load_cabin_spec

_Measures = dict[str, list[float | None]]


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else 1000 * seconds


def _collect(response: MeasuredResponse, values: _Measures) -> None:
    report = evaluate_rirs(response.rirs, SAMPLE_RATE_HZ)
    channels = report["channels"]
    for channel in channels:
        for field in ("edt", "t60", "t30"):
            values[f"Broadband {field.upper()} (ms)"].append(
                _ms(channel["broadband"][field + "_s"])
            )
        values["DRR (dB)"].append(channel["drr_db"])
        values["C50 (dB)"].append(channel["c50_db"])
        for hz, decay in channel["octaves"].items():
            values[f"T60 at {hz} Hz (ms)"].append(_ms(decay["t60_s"]))

    # Separate the DRR distribution of the paths that survive the decay checks.
    resolved = values["DRR, broadband T60 resolved (dB)"]
    unresolved = values["DRR, broadband T60 unresolved (dB)"]
    for channel in channels:
        subset = unresolved if channel["broadband"]["t60_s"] is None else resolved
        subset.append(channel["drr_db"])

    msc = report["msc"]
    index = msc["frequency_hz"].index(1000)
    for pair in msc["pairs"]:
        i, j = pair["channels"]
        separation = np.linalg.norm(response.microphones_m[i] - response.microphones_m[j])
        group = "under 5 cm" if separation < 0.05 else "at least 5 cm"
        values["MSC at 1000 Hz"].append(pair["values"][index])
        values[f"MSC at 1000 Hz, {group}"].append(pair["values"][index])

    # Each sweep may have a different common delay. Compare relative arrival
    # times within a complete 14-channel sweep, preserving the WAV channel order.
    starts = [channel["onset_sample"] for channel in channels]
    sources = {"Acoustic reference": response.source_m}
    if response.mouth_angle_deg is not None:
        sources["Mouth center"] = response.center_m
    for name, point in sources.items():
        errors = values[f"{name} timing error (ms)"]
        if None in starts:
            errors.extend([None] * len(starts))
            continue
        distance = np.linalg.norm(response.microphones_m - point, axis=1)
        delay = np.asarray(starts) / SAMPLE_RATE_HZ - distance / 343.0
        errors.extend((1000 * np.abs(delay - np.median(delay))).tolist())


def _cell(samples: list[float | None]) -> str:
    if not samples:
        return "—"
    valid = [value for value in samples if value is not None]
    result = f"{median(valid):.4f}" if valid else "—"
    return f"{result} ({len(valid)}/{len(samples)})"


def summarize(responses: Iterable[MeasuredResponse]) -> str:
    """Pool microphone paths or pairs within each source group and show median and coverage."""
    mouth: _Measures = defaultdict(list)
    speakers: _Measures = defaultdict(list)
    for response in responses:
        _collect(response, speakers if response.mouth_angle_deg is None else mouth)
    rows = [
        "| Metric | Mouth (valid/total) | Built-in (valid/total) |",
        "| --- | ---: | ---: |",
    ]
    for label in dict.fromkeys([*mouth, *speakers]):
        rows.append(f"| {label} | {_cell(mouth[label])} | {_cell(speakers[label])} |")
    return "\n".join(rows)


def position_spans(responses: Iterable[MeasuredResponse], envelope: CabinEnvelope) -> str:
    """Screen a shared translation against the outer box in cabin axes."""
    microphones = None
    speakers, mouths = [], []
    for r in responses:
        if microphones is None:
            microphones = r.microphones_m
        elif not np.array_equal(microphones, r.microphones_m):
            raise ValueError("all source conditions must share microphone coordinates")
        group = speakers if r.mouth_angle_deg is None else mouths
        group.append(r.source_m)
    if microphones is None or not speakers or not mouths:
        raise ValueError("expected microphones, built-in speakers and mouth positions")

    size = np.array([envelope.cabin_length, envelope.cabin_width_shoulder, envelope.cabin_height])
    rows = [
        "| Point set | Count | X span (m) | Y span (m) | Z span (m) | Limiting axis | Box minus span (m) |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for label, points in (
        ("Microphones", microphones),
        ("Built-in", np.stack(speakers)),
        ("Mouth", np.stack(mouths)),
        ("Mouth + microphones", np.vstack([*mouths, microphones])),
        ("All", np.vstack([*speakers, *mouths, microphones])),
    ):
        span = np.ptp(points, axis=0)
        spare = size - span
        i = int(np.argmin(spare))
        cells = " | ".join(f"{x:.4f}" for x in span)
        rows.append(f"| {label} | {len(points)} | {cells} | {'XYZ'[i]} | {spare[i]:+.4f} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument(
        "--spans",
        type=Path,
        metavar="CABIN",
        help="compare measured point spans with a cabin envelope instead of computing metrics",
    )
    args = parser.parse_args(argv)
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            responses = iter_responses(archive)
            if args.spans is None:
                table = summarize(responses)
            else:
                envelope = load_cabin_spec(args.spans).envelope
                table = position_spans(responses, envelope)
                table += (
                    "\n\nA nonpositive difference rules out a strictly interior translation."
                    " Positive differences still require registration and mesh checks."
                )
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Derived from {CREDIT}\n\n{table}")


if __name__ == "__main__":
    main()
