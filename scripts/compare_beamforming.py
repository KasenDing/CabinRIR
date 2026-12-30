"""Evaluate simulated steering on measured in-car transfer functions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

import numpy as np
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from numpy.typing import NDArray

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, iter_responses

if TYPE_CHECKING:
    from compare_measured_early import Experiment

FREQUENCIES = np.arange(500, 4001, 10)
Complex = NDArray[np.complex128]
Real = NDArray[np.float64]


def spectrum(samples: Real, rate: int) -> Complex:
    """Retain the full record at its native clock, sampled on the same 10 Hz grid."""
    nfft = rate // 10
    if rate not in (16_000, 24_000) or not 0 < samples.shape[-1] <= nfft:
        raise ValueError("expected a record up to 100 ms at 16 or 24 kHz")
    return np.fft.rfft(samples, nfft)[..., FREQUENCIES // 10]


def evaluate(steering: Complex, measured: Complex) -> tuple[Real, Real]:
    """Return target gains and off-diagonal SIR improvements by target and interferer."""
    if (
        steering.shape != measured.shape
        or measured.ndim != 3
        or measured.shape[0] < 2
        or not measured.size
        or not np.isfinite(steering).all()
        or not np.isfinite(measured).all()
    ):
        raise ValueError("expected matching finite [seat, microphone, frequency] arrays")
    norm = np.linalg.norm(steering, axis=1, keepdims=True)
    reference = np.sum(abs(measured) ** 2, axis=(1, 2)) / measured.shape[1]
    if np.any(norm == 0) or np.any(reference == 0):
        raise ValueError("missing steering vector or silent measured seat")
    weights = steering / norm
    output = np.einsum("tmf,smf->tsf", weights.conj(), measured)
    power = np.sum(abs(output) ** 2, axis=-1)
    if not np.all(np.isfinite(power) & (power > 0)):
        raise ValueError("nonfinite power or exact broadband null")
    gains = 10 * np.log10(power / reference)
    target = np.diag(gains)
    change = target[:, None] - gains
    others = ~np.eye(len(target), dtype=bool)
    return target, change[others].reshape(len(target), -1)


def compare(data: Experiment) -> str:
    from _shoebox import steering
    from compare_measured_early import AIR

    measured = spectrum(data.raw, SAMPLE_RATE_HZ)
    distance = np.linalg.norm(data.sources[:, None] - data.microphones, axis=-1)
    # An amplitude taper can favor nearby microphones even without phase alignment.
    nearest = np.eye(distance.shape[1])[distance.argmin(axis=1)]
    one_mic = np.broadcast_to(nearest[..., None], measured.shape)
    rows = [
        "| Mic 1 Z (m) | Steering | Target (dB) | ΔSIR (dB) | Positive |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    paired = [
        "| Mic 1 Z (m) | MPV minus | Median (dB) | Better | By target seat (dB) |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for shift, _, response in data.runs:
        direct, box = steering(
            data.lengths, data.sources + shift, data.microphones + shift, FREQUENCIES, AIR.c0
        )
        models = {
            "Nearest": one_mic,
            "Free": direct,
            "Box": box,
            "MPV direct": spectrum(response.by_order[:, :, 0], response.sample_rate_hz),
            "MPV through one": spectrum(
                response.by_order[:, :, :2].sum(axis=2), response.sample_rate_hz
            ),
            "MPV": spectrum(response.samples, response.sample_rate_hz),
        }
        z = shift[2]
        scores = {}
        for name, model in models.items():
            target, delta = evaluate(model, measured)
            scores[name] = delta
            rows.append(
                f"| {z:.2f} | {name} | {np.median(target):+.2f} | {np.median(delta):+.2f} "
                f"| {(delta > 0).sum()}/{delta.size} |"
            )
        for name in ("Nearest", "Free", "Box"):
            diff = scores["MPV"] - scores[name]
            seats = ", ".join(f"{v:+.2f}" for v in np.median(diff, axis=1))
            paired.append(
                f"| {z:.2f} | {name} | {np.median(diff):+.2f} | {(diff > 0).sum()}/{diff.size} "
                f"| {seats} |"
            )
    return "\n".join([*rows, "", *paired])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    args = parser.parse_args(argv)
    try:
        verify_archive(args.archive)
        from compare_measured_early import experiment

        with ZipFile(args.archive) as archive:
            data = experiment(iter_responses(archive))
        report = compare(data)
    except (OSError, BadZipFile, ValueError) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print("Translated points and evaluated simulated weights on measured 0° responses.\n")
    print(report)


if __name__ == "__main__":
    main()
