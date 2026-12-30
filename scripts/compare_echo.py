"""Compare adaptive echo cancellation priors on measured single-talk replay."""

import argparse
from collections.abc import Iterable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from _echo_filter import Real, adapt, erle_db, tap_weights
from _shoebox import impulses
from check_measured_taps import resample_taps
from compare_measured_early import _translation, seated_mpv
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from scipy.io import wavfile
from scipy.signal import fftconvolve, resample_poly

from cabinrir.calibration.mcvampire import MeasuredResponse, iter_responses
from cabinrir.rendering import early_impulses
from cabinrir.rendering._early_signal import _bandpass
from cabinrir.solvers._cavity import _inside

SPEECH = {
    "LJ037-0171": "d4c1fdbe920c2efeb525dcc067ed01c7feaa07ded719a98bd7e62a8f277cd0cd",
    "LJ025-0076": "b31133c05e9667a27db5be539ca089aa99e95ca7bef52040c902ff781680873a",
}
RATE = 16_000
PILOT = RATE // 4
PATHS = [f"LS{s}/M{m}" for s in (5, 6) for m in range(1, 15)]


def read_speech(folder: Path, name: str) -> Real:
    """Read one of the two official LJ Speech examples on the replay clock."""
    with (folder / f"{name}.wav").open("rb") as stream:
        data = stream.read(1_048_576)
    if sha256(data).hexdigest() != SPEECH[name]:
        raise ValueError(f"unexpected SHA-256 for {name}.wav")
    rate, pcm = wavfile.read(BytesIO(data))
    if rate != 22050 or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError("expected mono PCM16 speech at 22050 Hz")
    return resample_poly(pcm.astype(float) / 32768, RATE, rate)


def prepare(responses: Iterable[MeasuredResponse]) -> tuple[Real, dict[str, Real]]:
    """Build the measured plant and simulation-only priors in LS5 then LS6 order."""
    speakers, mouths = [], []
    for response in responses:
        if response.mouth_angle_deg is None:
            speakers.append(response)
        elif response.mouth_angle_deg == 0:
            mouths.append(response)
    mpv = seated_mpv()
    shift = _translation(mpv.spec, mouths)
    mics = mouths[0].microphones_m
    if [r.member for r in speakers] != [f"ir/ir_ls{i}.wav" for i in range(1, 7)] or any(
        not np.array_equal(r.microphones_m, mics) for r in speakers
    ):
        raise ValueError("expected LS1 through LS6 with the same 14 microphones")
    positions = np.stack([r.source_m for r in speakers]) + shift
    if [_inside(mpv.shell.mesh, p) for p in positions] != [False] * 4 + [True] * 2:
        raise ValueError("expected only LS5 and LS6 inside the seated MPV")
    sources, receivers = positions[4:], mics + shift
    env = mpv.spec.envelope
    lengths = np.array([env.cabin_length, env.cabin_width_shoulder, env.cabin_height])
    free, box = impulses(lengths, sources, receivers, mpv.air.c0)
    cabin = early_impulses(
        mpv.shell,
        spec=mpv.spec,
        profile=mpv.profile,
        source_positions=sources,
        receiver_positions=receivers,
        sample_rate_hz=RATE,
        air=mpv.air,
        max_order=2,
    )
    raw = np.vstack([r.rirs for r in speakers[4:]])
    converted = resample_taps(raw, RATE)
    plant = fftconvolve(converted, _bandpass(RATE)[None], axes=-1)
    priors = {"Uniform": np.ones_like(plant)}
    for name, model in (("Free", free), ("Box", box), ("MPV", cabin.samples)):
        priors[name] = tap_weights(model.reshape(len(PATHS), -1), plant.shape[1])
    return plant, priors


def replay(plant: Real, priors: dict[str, Real], train: Real, test: Real) -> dict[str, Real]:
    """Use one 250 ms pilot for every method. Start the test from rest."""
    if len(train) < PILOT:
        raise ValueError("speech must cover the complete adaptation interval")
    pilot = train[:PILOT]
    echoes = fftconvolve(plant, pilot[None], axes=-1)[:, :PILOT]
    return {
        name: erle_db(test, plant, adapt(pilot, echoes, weights))
        for name, weights in priors.items()
    }


def compare(plant: Real, priors: dict[str, Real], speech: dict[str, Real]) -> str:
    fallback = np.flatnonzero(np.all(priors["MPV"] == 1, axis=1))
    rows = [
        "MPV uniform fallback on " + (", ".join(PATHS[i] for i in fallback) or "no paths"),
        "",
        "| Pilot | Test | Prior | ERLE (dB) | Negative | Paired vs Box (dB) | Wins | Min Δ | Max Δ |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    first, second = SPEECH
    for a, b in ((first, second), (second, first)):
        scores = replay(plant, priors, speech[a], speech[b])
        for name, score in scores.items():
            change = score - scores["Box"]
            lo, hi = change.argmin(), change.argmax()
            comparison = (
                "— | — | — | —"
                if name == "Box"
                else f"{np.median(change):+.3f} | {np.count_nonzero(change > 1e-10)}/{len(change)} "
                f"| {change[lo]:+.3f} {PATHS[lo]} | {change[hi]:+.3f} {PATHS[hi]}"
            )
            rows.append(
                f"| {a} | {b} | {name} | {np.median(score):.3f} | {np.count_nonzero(score < 0)} | {comparison} |"
            )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument("--speech-dir", type=Path, default=Path("data/lj-speech"))
    args = parser.parse_args(argv)
    try:
        speech = {name: read_speech(args.speech_dir, name) for name in SPEECH}
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            plant, priors = prepare(iter_responses(archive))
        report = compare(plant, priors, speech)
    except (OSError, BadZipFile, ValueError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print(
        "The LJ Speech Dataset, Keith Ito and Linda Johnson (2017), https://keithito.com/LJ-Speech-Dataset/"
    )
    print("Resampled speech replayed through filtered measured RIRs. Single talk at 16 kHz.")
    print("Median ERLE and paired changes over 28 paths. Higher is better.")
    print(report)


if __name__ == "__main__":
    main()
