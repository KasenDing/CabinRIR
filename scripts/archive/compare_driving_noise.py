"""Evaluate fixed seat steering on synchronized McVAMPIRE driving noise."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _steering.weights import (
    Complex,
    Real,
    evaluate,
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


def reverse_m13(spectra: Complex) -> Complex:
    """Reverse only WAV channel 13 in all seats or noise blocks on the same clock."""
    if spectra.ndim != 3 or spectra.shape[1] != 14:
        raise ValueError("expected 14 microphone channels on axis 1")
    result = spectra.copy(order="K")
    result[:, 12] *= -1
    return result


def _polarity_table(metric: str, scores: dict[str, Real]) -> str:
    rows = [
        f"| {metric} (dB) | Released | M13 reversed | Paired | Better | S3 | S4 | S5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, (original, flipped) in scores.items():
        delta = flipped - original
        if name == "Nearest" and np.any(abs(delta) > 1e-10):
            raise ValueError("a single-channel power ratio changed with polarity")
        seats = " | ".join(f"{v:+.2f}" for v in np.median(delta[2:5], axis=1))
        rows.append(
            f"| {name} | {np.median(original):+.2f} | {np.median(flipped):+.2f} "
            f"| {np.median(delta):+.2f} | {improvements(delta)}/{delta.size} | {seats} |"
        )
    return "\n".join(rows)


def polarity_report(archive: ZipFile, models: dict[str, Complex], measured: Complex) -> str:
    """Keep weights fixed for both sign hypotheses and every interfering signal."""
    names = ("Nearest", "Free", "Box", "MPV")
    if measured.shape[:2] != (8, 14):
        raise ValueError("expected eight forward sweeps with 14 microphones")
    observations = measured, reverse_m13(measured)
    weights = {name: unit_weights(models[name]) for name in names}
    targets, sir = {}, {}
    for name in names:
        results = [evaluate(models[name], obs) for obs in observations]
        targets[name] = np.stack([target for target, _ in results])
        sir[name] = np.stack([delta for _, delta in results])

    snr = {name: np.empty((2, 8, len(DRIVING_SPEEDS_KPH))) for name in names}
    for i, speed in enumerate(DRIVING_SPEEDS_KPH):
        noise = noise_spectra(read_driving_noise(archive, speed))
        for sign, blocks in enumerate((noise, reverse_m13(noise))):
            for name, w in weights.items():
                snr[name][sign, :, i] = targets[name][sign] - noise_gain(w, blocks)
    return _polarity_table("ΔSIR", sir) + "\n\n" + _polarity_table("ΔSNR", snr)


def compare(archive: ZipFile, *, polarity: bool = False) -> str:
    from _arrivals.early import experiment

    data = experiment(iter_responses(archive), drops_m=(0.0,))
    models = steering_models(data, placement=0)
    measured = spectrum(data.raw, SAMPLE_RATE_HZ)
    if polarity:
        return polarity_report(archive, models, measured)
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
    parser.add_argument(
        "--polarity", action="store_true", help="compare released and M13-reversed measurements"
    )
    args = parser.parse_args(argv)
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = compare(archive, polarity=args.polarity)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print("Evaluated array gains on 0° mouth responses and windowed driving noise.")
    if args.polarity:
        print("Reversed M13 in both mouth and noise spectra at the nominal MPV placement.")
        print("Medians over ordered pairs or seat-speed pairs. Paired = reversed − released.")
        print("S3–S5 give the paired median for each second-row target.\n")
    else:
        print("Median SNR improvement in dB at the nominal MPV placement.\n")
    print(report)


if __name__ == "__main__":
    main()
