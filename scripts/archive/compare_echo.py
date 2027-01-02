"""Compare adaptive echo cancellation priors on measured single-talk replay."""

import argparse
import os
import sys
from collections.abc import Iterable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _arrivals.early import SeatedMPV, _translation, seated_mpv
from _echo_filter import Real, adapt, erle_db, tap_weights
from _shoebox import impulses
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from scipy.io import wavfile
from scipy.signal import fftconvolve, resample_poly

from archive.check_measured_taps import resample_taps
from cabinrir.calibration.mcvampire import MeasuredResponse, iter_responses
from cabinrir.geometry import DeviceSpec
from cabinrir.materials import Air
from cabinrir.rendering import EarlyBandResponse, early_impulses, hybrid_rir_tensor
from cabinrir.rendering._early_signal import LATENCY_S, _bandpass
from cabinrir.solvers._cavity import _inside
from cabinrir.solvers.crossover import combine_bands
from cabinrir.solvers.pffdtd_adapter import C0, simulate_wave_band

SPEECH = {
    "LJ037-0171": "d4c1fdbe920c2efeb525dcc067ed01c7feaa07ded719a98bd7e62a8f277cd0cd",
    "LJ025-0076": "b31133c05e9667a27db5be539ca089aa99e95ca7bef52040c902ff781680873a",
}
LIBRITTS = {
    "gt1_orig": "3e7276ba98678893dda7f8b5aa86dabd7a86cee304abee913ffdcb76be55369a",
    "gt2_orig": "0759e7ac95ddf6126d3b2a919909700fb68c8624d1f8312cf109e4f444ba961f",
    "gt3_orig": "87a2b8767fd10dc4682436945c77d2286bdb349430f6d23b0f4a327322feb6e8",
    "gt4_orig": "e759eb013919fa73fa6eb73d2b8e9f4f57ddc29a0bc5bd79b3595719c7f8f5e9",
    "gt5_orig": "7f03c42bfacc32475bae850bc65ff02c8dcd34ef473716155861add4381e2221",
}
LIBRITTS_PILOTS = tuple(LIBRITTS)[:3]
LIBRITTS_TESTS = tuple(LIBRITTS)[3:]
TIE_DB = 1e-10
RATE = 16_000
DEFAULT_PILOT_MS = 250
PILOT_CHOICES_MS = (DEFAULT_PILOT_MS, 1000)
PATHS = [f"LS{s}/M{m}" for s in (5, 6) for m in range(1, 15)]


def read_speech(folder: Path, name: str) -> Real:
    """Verify an original speech example and convert it to the replay clock."""
    if name in SPEECH:
        digest, expected_rate = SPEECH[name], 22050
    elif name in LIBRITTS:
        digest, expected_rate = LIBRITTS[name], 24000
    else:
        raise ValueError("unknown speech example")
    with (folder / f"{name}.wav").open("rb") as stream:
        data = stream.read(1_048_576)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected SHA-256 for {name}.wav")
    rate, pcm = wavfile.read(BytesIO(data))
    if rate != expected_rate or pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError(f"expected mono PCM16 speech at {expected_rate} Hz")
    return resample_poly(pcm.astype(float) / 32768, RATE, rate)


def _hybrid_prior(
    mpv: SeatedMPV,
    sources: Real,
    receivers: Real,
    counts: np.ndarray,
    trial: Path,
    ppw: int,
) -> tuple[Real, int]:
    """Use only simulated paths for the prior. Keep physical LS5/M1 through LS6/M14 order."""

    def poses(xyz: Real) -> list[DeviceSpec]:
        return [
            DeviceSpec(position_m=tuple(row.tolist()), orientation_deg=(0, 0, 0)) for row in xyz
        ]

    tensor = hybrid_rir_tensor(
        mpv.spec,
        profile=mpv.profile,
        sources=poses(sources),
        receivers=poses(receivers),
        sample_rate_hz=RATE,
        seats=True,
        seed=0,
        ppw=ppw,
        python_executable=trial / "env/bin/python",
        pffdtd_root=trial / "pffdtd",
    )
    meta = tensor.metadata
    if (
        tensor.sample_rate_hz != RATE
        or tensor.rirs.shape != (2, 14, 1536)
        or meta["time_origin"] != "digital_drive_start"
        or meta["latency_samples"] != 368
        or meta["c0"] != mpv.air.c0
        or meta["direction"] != "forward"
        or not np.array_equal(meta["source_positions"], sources)
        or not np.array_equal(meta["receiver_positions"], receivers)
        or not np.array_equal(meta["path_counts"], counts)
    ):
        raise ValueError("hybrid clock, geometry or physical channel order disagrees with controls")
    extra = meta["latency_samples"] - round(LATENCY_S * RATE)
    return tensor.rirs.astype(np.float64), extra


def _hybrid_orders(
    mpv: SeatedMPV,
    sources: Real,
    receivers: Real,
    cabin: EarlyBandResponse,
    trial: Path,
    ppw: int,
) -> tuple[Real, dict[str, Real], int]:
    """Keep the second-order early control and cross both orders with one wave field."""
    if (
        mpv.air.c0 != C0
        or cabin.sample_rate_hz != RATE
        or cabin.latency_s != LATENCY_S
        or cabin.by_order.shape != (2, 14, 4, 1280)
        or cabin.passband_hz[0] > 1200
        or cabin.passband_hz[1] < 1800
    ):
        raise ValueError("expected orders 0–3 on the 16 kHz early clock with crossover coverage")
    wave = simulate_wave_band(
        mpv.shell,
        spec=mpv.spec,
        profile=mpv.profile,
        source_positions=sources,
        receiver_positions=receivers,
        direction="forward",
        ppw=ppw,
        python_executable=trial / "env/bin/python",
        pffdtd_root=trial / "pffdtd",
    )
    if (
        wave.direction != "forward"
        or wave.latency_s != cabin.latency_s
        or wave.passband_hz[0] > 1200
        or wave.passband_hz[1] < 1800
    ):
        raise ValueError(
            "expected forward wave pressure on the early clock with crossover coverage"
        )
    low = wave.at_rate(RATE)
    second = cabin.by_order[:, :, :3].sum(axis=2)
    extra = round(0.008 * RATE)
    hybrids = {}
    for name, early in (("Hybrid", second), ("Hybrid 3", cabin.samples)):
        samples, delay = combine_bands(
            low, early, sample_rate_hz=RATE, crossover_hz=1500, wave_delay_samples=0
        )
        if delay != extra or samples.shape != (2, 14, 1536):
            raise ValueError("expected the full 96 ms response with 8 ms crossover latency")
        # Match hybrid_rir_tensor storage precision after each coherent sum.
        hybrids[name] = samples.astype(np.float32).astype(np.float64)
    return second, hybrids, extra


def prepare(
    responses: Iterable[MeasuredResponse],
    *,
    hybrid: tuple[Path, int] | None = None,
    compare_orders: bool = False,
) -> tuple[Real, dict[str, Real]]:
    """Build the measured plant and simulation-only priors in LS5 then LS6 order."""
    if compare_orders and hybrid is None:
        raise ValueError("comparing reflection orders requires a hybrid run")
    speakers, mouths = [], []
    for response in responses:
        if response.mouth_angle_deg is None:
            speakers.append(response)
        elif response.mouth_angle_deg == 0:
            mouths.append(response)
    mpv = seated_mpv() if hybrid is None else seated_mpv(Air(c0=C0))
    shift = _translation(mpv.spec, mouths)
    if hybrid is not None:
        # Match the steering placement. Move the entire array together.
        shift = shift - [0, 0, 0.06]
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
        max_order=3 if compare_orders else 2,
    )
    raw = np.vstack([r.rirs for r in speakers[4:]])
    converted = resample_taps(raw, RATE)
    plant = fftconvolve(converted, _bandpass(RATE)[None], axes=-1)
    models = {"Free": free, "Box": box}
    if not compare_orders:
        models["MPV"] = cabin.samples
    if hybrid is not None:
        if compare_orders:
            models["MPV"], hybrids, extra = _hybrid_orders(mpv, sources, receivers, cabin, *hybrid)
        else:
            simulated, extra = _hybrid_prior(mpv, sources, receivers, cabin.path_counts, *hybrid)
            hybrids = {"Hybrid": simulated}
        # Delay the plant and each 15 ms control equally. Never advance the hybrid or fit arrivals.
        plant = np.pad(plant, ((0, 0), (extra, 0)))
        models = {
            name: np.pad(model, ((0, 0), (0, 0), (extra, 0))) for name, model in models.items()
        }
        models.update(hybrids)
    priors = {"Uniform": np.ones_like(plant)}
    for name, model in models.items():
        priors[name] = tap_weights(model.reshape(len(PATHS), -1), plant.shape[1])
    return plant, priors


def freeze(
    plant: Real,
    priors: dict[str, Real],
    train: Real,
    *,
    pilot_ms: int,
) -> dict[str, Real]:
    """Learn from the pilot alone, with one filter per path and prior."""
    if type(pilot_ms) is not int or pilot_ms not in PILOT_CHOICES_MS:
        raise ValueError("pilot duration must be 250 or 1000 ms")
    count = RATE * pilot_ms // 1000
    if len(train) < count:
        raise ValueError("speech must cover the complete adaptation interval")
    pilot = train[:count]
    echoes = fftconvolve(plant, pilot[None], axes=-1)[:, :count]
    return {name: adapt(pilot, echoes, weights) for name, weights in priors.items()}


def replay(
    plant: Real,
    priors: dict[str, Real],
    train: Real,
    tests: dict[str, Real],
    *,
    pilot_ms: int = DEFAULT_PILOT_MS,
) -> dict[str, dict[str, Real]]:
    """Adapt once per method, then score each full test from rest with the same taps."""
    frozen = freeze(plant, priors, train, pilot_ms=pilot_ms)
    return {
        test: {name: erle_db(track, plant, taps) for name, taps in frozen.items()}
        for test, track in tests.items()
    }


def _flips(changes: list[Real]) -> int:
    """Count paths with both a strict win and a strict loss, ignoring ties."""
    delta = np.stack(changes)
    return int(np.count_nonzero((delta.min(axis=0) < -TIE_DB) & (delta.max(axis=0) > TIE_DB)))


def _median_wins(delta: Real) -> str:
    if not delta.size:
        return "— | 0/0"
    return f"{np.median(delta):+.3f} | {np.count_nonzero(delta > TIE_DB)}/{len(delta)}"


def _paired(delta: Real) -> str:
    """Summarize changes computed within each physical path."""
    lo, hi = delta.argmin(), delta.argmax()
    return f"{_median_wins(delta)} | {delta[lo]:+.3f} {PATHS[lo]} | {delta[hi]:+.3f} {PATHS[hi]}"


def compare(
    plant: Real,
    priors: dict[str, Real],
    speech: dict[str, Real],
    *,
    pilot_ms: int = DEFAULT_PILOT_MS,
    show_fallbacks: bool = False,
) -> str:
    # Fix both cohorts from the simulated MPV alone, before any measured replay.
    fallback = np.all(priors["MPV"] == 1, axis=1)
    names = ", ".join(PATHS[i] for i in np.flatnonzero(fallback))
    groups = []
    rows = [
        "MPV uniform fallback on " + (names or "no paths"),
        "",
        "| Pilot | Test | Prior | ERLE (dB) | Negative | Paired vs Box (dB) | Wins | Min Δ | Max Δ |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    fixed = speech.keys() == LIBRITTS.keys()
    if fixed:
        splits = {pilot: LIBRITTS_TESTS for pilot in LIBRITTS_PILOTS}
    elif speech.keys() == SPEECH.keys():
        if pilot_ms != DEFAULT_PILOT_MS:
            raise ValueError("LJ Speech uses a 250 ms pilot")
        first, second = SPEECH
        splits = {first: (second,), second: (first,)}
    else:
        raise ValueError("expected the complete LJ Speech or LibriTTS example set")

    comparisons = []
    order_changes = {}
    candidate = "Hybrid" if "Hybrid" in priors else "MPV"
    deltas = {}
    for a, test_ids in splits.items():
        tests = {b: speech[b] for b in test_ids}
        for b, scores in replay(plant, priors, speech[a], tests, pilot_ms=pilot_ms).items():
            for name, score in scores.items():
                delta = score - scores["Box"]
                comparison = "— | — | — | —" if name == "Box" else _paired(delta)
                if show_fallbacks and name in ("MPV", "Hybrid"):
                    groups.append(
                        f"| {a} | {b} | {name} | {_median_wins(delta[~fallback])} "
                        f"| {_median_wins(delta[fallback])} |"
                    )
                rows.append(
                    f"| {a} | {b} | {name} | {np.median(score):.3f} | {np.count_nonzero(score < 0)} | {comparison} |"
                )
            if "Hybrid" in scores:
                delta = scores["Hybrid"] - scores["MPV"]
                comparisons.append(f"| {a} | {b} | {_paired(delta)} |")
            if "Hybrid 3" in scores:
                order_changes[a, b] = scores["Hybrid 3"] - scores["Hybrid"]
            deltas[a, b] = scores[candidate] - scores["Box"]
    if comparisons:
        rows.extend(
            [
                "",
                "| Pilot | Test | Hybrid minus MPV (dB) | Wins | Min Δ | Max Δ |",
                "| --- | --- | ---: | ---: | --- | --- |",
                *comparisons,
            ]
        )
    if order_changes:
        changes = np.stack(list(order_changes.values()))
        losses = np.flatnonzero(np.all(changes < -TIE_DB, axis=0))
        names = ", ".join(PATHS[i] for i in losses) or "none"
        rows.extend(
            [
                "",
                "| Pilot | Test | Hybrid 3 minus Hybrid (dB) | Wins | Min Δ | Max Δ |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
                *(f"| {a} | {b} | {_paired(d)} |" for (a, b), d in order_changes.items()),
                "",
                f"Hybrid 3 below Hybrid on every split | {names}",
            ]
        )
    if fixed:
        rows.extend(
            [
                "",
                f"| Fixed | Utterance | {candidate} minus Box sign flips |",
                "| --- | --- | ---: |",
            ]
        )
        for b in LIBRITTS_TESTS:
            flips = _flips([deltas[a, b] for a in LIBRITTS_PILOTS])
            rows.append(f"| Test | {b} | {flips}/{len(PATHS)} |")
        for a in LIBRITTS_PILOTS:
            flips = _flips([deltas[a, b] for b in LIBRITTS_TESTS])
            rows.append(f"| Pilot | {a} | {flips}/{len(PATHS)} |")
    if groups:
        rows.extend(
            [
                "",
                "Median paired ERLE changes vs Box by simulated MPV prior.",
                "",
                "| Pilot | Test | Prior | MPV nonuniform (dB) | Wins | MPV uniform (dB) | Wins |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: |",
                *groups,
            ]
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    clips = parser.add_mutually_exclusive_group()
    clips.add_argument("--speech-dir", type=Path, default=Path("data/lj-speech"))
    clips.add_argument(
        "--libritts-dir",
        type=Path,
        help="use three LibriTTS pilots and two held-out examples instead of LJ Speech",
    )
    parser.add_argument(
        "--pilot-ms",
        type=int,
        choices=PILOT_CHOICES_MS,
        action="append",
        help="adapt for 250 ms (default) or 1000 ms with --libritts-dir, repeat to reuse priors",
    )
    parser.add_argument(
        "--hybrid-ppw",
        type=int,
        choices=(10, 12),
        help="add a hybrid prior at the shifted placement, two CPU excitations",
    )
    parser.add_argument(
        "--compare-orders",
        action="store_true",
        help="compare two and three reflections on the same wave field (requires --hybrid-ppw)",
    )
    args = parser.parse_args(argv)
    durations = args.pilot_ms or [DEFAULT_PILOT_MS]
    if 1000 in durations and args.libritts_dir is None:
        parser.error("--pilot-ms 1000 requires --libritts-dir")
    if args.compare_orders and args.hybrid_ppw is None:
        parser.error("--compare-orders requires --hybrid-ppw")
    hybrid = None
    if args.hybrid_ppw is not None:
        trial = os.environ.get("CABINRIR_PFFDTD_TRIAL")
        if not trial:
            parser.error("set CABINRIR_PFFDTD_TRIAL to the trusted CPU experiment directory")
        hybrid = (Path(trial), args.hybrid_ppw)
    try:
        if args.libritts_dir is not None:
            speech = {name: read_speech(args.libritts_dir, name) for name in LIBRITTS}
        else:
            speech = {name: read_speech(args.speech_dir, name) for name in SPEECH}
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            plant, priors = prepare(
                iter_responses(archive), hybrid=hybrid, compare_orders=args.compare_orders
            )
        reports = {
            ms: compare(plant, priors, speech, pilot_ms=ms) for ms in dict.fromkeys(durations)
        }
    except (OSError, BadZipFile, ValueError, FloatingPointError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    if args.libritts_dir is not None:
        print("LibriTTS, Zen et al. (2019), CC BY 4.0, https://www.openslr.org/60/")
        print(
            "Original examples from Koizumi et al. (2023), https://google.github.io/df-conformer/librittsr/"
        )
    else:
        print(
            "The LJ Speech Dataset, Keith Ito and Linda Johnson (2017), https://keithito.com/LJ-Speech-Dataset/"
        )
    print("Resampled speech replayed through filtered measured RIRs. Single talk at 16 kHz.")
    if list(reports) == [1000]:
        print("Adaptation uses the first 1000 ms of each pilot.")
    if hybrid:
        print(
            f"Cartesian {hybrid[1]} PPW, 343.2 m/s, M1 at 1.21 m, 23 ms latency, {plant.shape[1]} taps."
        )
    if args.compare_orders:
        print("Hybrid includes up to two reflections. Hybrid 3 includes the third order.")
    print("Median ERLE and paired changes over 28 paths. Higher is better.")
    for ms, report in reports.items():
        if len(reports) > 1:
            print(f"\n## Adaptation for {ms} ms\n")
        print(report)


if __name__ == "__main__":
    main()
