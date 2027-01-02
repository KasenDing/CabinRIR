"""Score measured loudspeaker echo after cancellation and fixed passenger steering."""

import argparse
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _steering.weights import (
    FREQUENCIES,
    Complex,
    Real,
    gains_db,
    spectrum,
    steering_models,
    unit_weights,
)
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from scipy.signal import fftconvolve

from cabinrir._arrays import finite_numbers
from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, iter_responses

BEAMS = ("Nearest", "Free", "Box", "MPV")


def _frames(samples: Real) -> Complex:
    """Keep two overlapping 100 ms windows per sample at the 16 kHz replay clock."""
    samples = finite_numbers(samples, "samples")
    if samples.ndim != 3 or not samples.size:
        raise ValueError("expected nonempty [speaker, microphone, time] samples")
    hop = 800
    right = hop + (-samples.shape[-1]) % hop
    padded = np.pad(samples, ((0, 0), (0, 0), (hop, right)))
    blocks = np.lib.stride_tricks.sliding_window_view(padded, 2 * hop, axis=-1)[..., ::hop, :]
    window = np.sin(np.pi * (np.arange(2 * hop) + 0.5) / (2 * hop))
    return np.fft.rfft(blocks * window)[..., FREQUENCIES // 10]


def scores(speech: Real, plant: Real, taps: Real, weights: Complex) -> tuple[Real, Real]:
    """Return ERLE per speaker by microphone and by beam on the same frequency bins."""
    x = finite_numbers(speech, "speech")
    h = finite_numbers(plant, "plant")
    frozen = finite_numbers(taps, "taps")
    if x.ndim != 1 or not x.size:
        raise ValueError("expected nonempty mono speech")
    if h.ndim != 3 or h.shape != frozen.shape or not h.size:
        raise ValueError("expected matching [speaker, microphone, tap] filters")
    if (
        weights.ndim != 3
        or weights.shape[1:] != (h.shape[1], len(FREQUENCIES))
        or not weights.size
        or weights.dtype.kind not in "cfi"
        or not np.isfinite(weights).all()
        or not np.allclose(np.linalg.norm(weights, axis=1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("expected unit steering weights per beam and frequency")

    def levels(filters: Real) -> Real:
        field = _frames(fftconvolve(filters, x[None, None], axes=-1))
        # Combine complex microphone spectra before squaring. The same
        # steering weights apply to the complete echo and its residual.
        output = np.einsum("bmf,smnf->sbnf", weights.conj(), field)
        power = np.hstack([np.sum(abs(a) ** 2, axis=(-2, -1)) for a in (field, output)])
        if not np.all(np.isfinite(power) & (power > 0)):
            raise ValueError("silent or nonfinite echo or residual")
        return 10 * np.log10(power)

    erle = levels(h) - levels(h - frozen)
    return erle[:, : h.shape[1]], erle[:, h.shape[1] :]


def _row(split: str, label: str, results: dict[str, Real]) -> str:
    from archive.compare_echo import TIE_DB

    medians = " | ".join(f"{np.median(results[p]):.3f}" for p in ("Uniform", "Free", "Box", "MPV"))
    delta = results["MPV"] - results["Box"]
    wins = np.count_nonzero(delta > TIE_DB)
    losses = np.count_nonzero(delta < -TIE_DB)
    return (
        f"| {split} | {label} | {medians} | {np.median(delta):+.3f} | {wins}/{losses} | "
        f"{delta.min():+.4f} to {delta.max():+.4f} |"
    )


def benchmark(archive: Path, clips: Path) -> str:
    from _arrivals.early import experiment

    from archive.compare_echo import LIBRITTS, prepare, read_speech

    speech = {key: read_speech(clips, key) for key in LIBRITTS}
    verify_archive(archive)
    with ZipFile(archive) as source:
        records = list(iter_responses(source))
    plant, priors = prepare(records)
    data = experiment(records, drops_m=(0.0,))
    steering = steering_models(data, 0)
    measured = spectrum(data.raw, SAMPLE_RATE_HZ)
    beams = [unit_weights(steering[name]) for name in BEAMS]
    rows = [
        f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}",
        "LibriTTS, Zen et al. (2019), CC BY 4.0, https://www.openslr.org/60/",
        "Original clips from Koizumi et al. (2023), https://google.github.io/df-conformer/librittsr/",
        "https://creativecommons.org/licenses/by/4.0/",
        "",
        "Fixed target gains (dB) on the eight measured forward mouth responses in seat order.",
        "",
        "| Steering | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, beam in zip(BEAMS, beams, strict=True):
        gains = " | ".join(f"{g:+.3f}" for g in gains_db(beam, measured))
        rows.append(f"| {name} | {gains} |")
    rows.append("")
    rows.append(replay_table(plant, priors, speech, np.concatenate(beams)))
    return "\n".join(rows)


def replay_table(
    plant: Real, priors: dict[str, Real], speech: dict[str, Real], weights: Complex
) -> str:
    """Use the same frozen coefficients for both tests and every output beam."""
    from archive.compare_echo import LIBRITTS_PILOTS, LIBRITTS_TESTS, freeze

    rows = [
        "Single-talk replay at 16 kHz. Adapt for 1 s, freeze, then test from rest.",
        "Median ERLE at 500–4000 Hz (dB), by tap prior. Pair MPV minus Box before summarizing.",
        "Each split covers 28 paths or two speakers × eight seats per steering method.",
        "All pools the individual scores over six splits in one vehicle.",
        "",
        "| Pilot → test | Output | Uniform | Free | Box | MPV | Paired Δ | Wins/losses | Δ range |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    shape = (2, 14, -1)
    labels = ("Mics", *BEAMS)
    splits = []
    for i, pilot in enumerate(LIBRITTS_PILOTS, 1):
        frozen = freeze(plant, priors, speech[pilot], pilot_ms=1000)
        for j, test in enumerate(LIBRITTS_TESTS, 4):
            runs = {}
            for name, taps in frozen.items():
                mics, outputs = scores(
                    speech[test], plant.reshape(shape), taps.reshape(shape), weights
                )
                runs[name] = (mics, *np.split(outputs, len(BEAMS), axis=1))
            splits.append(runs)
            for index, label in enumerate(labels):
                rows.append(_row(f"{i} → {j}", label, {k: v[index] for k, v in runs.items()}))
    # Preserve each speaker and output until after the paired differences.
    for index, label in enumerate(labels):
        pooled = {k: np.stack([run[k][index] for run in splits]) for k in splits[0]}
        rows.append(_row("All", label, pooled))
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument("--libritts-dir", type=Path, default=Path("data/libritts"))
    args = parser.parse_args()
    try:
        print(benchmark(args.archive, args.libritts_dir))
    except (OSError, BadZipFile, ValueError, FloatingPointError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
