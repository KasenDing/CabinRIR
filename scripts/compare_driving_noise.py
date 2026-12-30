"""Evaluate fixed seat steering on synchronized McVAMPIRE driving noise."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from compare_beamforming import (
    Complex,
    Real,
    gains_db,
    improvements,
    spectrum,
    steering_models,
    unit_weights,
)
from download_mcvampire import ARCHIVE, CREDIT, verify_archive

from cabinrir.calibration.mcvampire import (
    DRIVING_SPEEDS_KPH,
    SAMPLE_RATE_HZ,
    iter_responses,
    read_driving_noise,
)


def noise_spectra(samples: Real) -> Complex:
    """Apply the same Hann window to every microphone in each 100 ms block."""
    length = SAMPLE_RATE_HZ // 10
    if samples.ndim != 2 or not samples.size or samples.shape[1] % length:
        raise ValueError("expected microphones and complete 100 ms noise blocks")
    blocks = samples.reshape(len(samples), -1, length).transpose(1, 0, 2)
    return spectrum(blocks * np.hanning(length), SAMPLE_RATE_HZ)


def noise_gain(weights: Complex, noise: Complex) -> Real:
    """Power change relative to the mean microphone power, one result per beam."""
    if weights.ndim != 3 or noise.ndim != 3 or weights.shape[1:] != noise.shape[1:]:
        raise ValueError("weights and noise must share microphone and frequency axes")
    baseline = np.sum(abs(noise) ** 2) / noise.shape[1]
    output = np.einsum("tmf,bmf->tbf", weights.conj(), noise)
    power = np.sum(abs(output) ** 2, axis=(1, 2))
    if not np.isfinite(baseline) or baseline <= 0 or not np.all(np.isfinite(power) & (power > 0)):
        raise ValueError("silent noise, nonfinite power or broadband null")
    return 10 * np.log10(power / baseline)


def compare(archive: ZipFile) -> str:
    from compare_measured_early import experiment

    data = experiment(iter_responses(archive), drops_m=(0.0,))
    models = steering_models(data, placement=0)
    measured = spectrum(data.raw, SAMPLE_RATE_HZ)
    weights = {name: unit_weights(a) for name, a in models.items()}
    target = {name: gains_db(w, measured) for name, w in weights.items()}
    rows = [
        "| km/h | " + " | ".join(models) + " | MPV − Box | Better |",
        "| ---: |" + " ---: |" * (len(models) + 2),
    ]
    for speed in DRIVING_SPEEDS_KPH:
        noise = noise_spectra(read_driving_noise(archive, speed))
        changes = {name: target[name] - noise_gain(w, noise) for name, w in weights.items()}
        paired = changes["MPV"] - changes["Box"]
        gains = " | ".join(f"{np.median(values):+.2f}" for values in changes.values())
        rows.append(
            f"| {speed} | {gains} | {np.median(paired):+.2f} | {improvements(paired)}/{len(paired)} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    args = parser.parse_args(argv)
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = compare(archive)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print("Evaluated array gains on 0° mouth responses and windowed driving noise.")
    print("Median SNR improvement in dB at the nominal MPV placement.\n")
    print(report)


if __name__ == "__main__":
    main()
