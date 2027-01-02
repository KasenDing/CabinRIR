"""Train on simulated cabin paths and classify isolated digits through measured paths."""

import argparse
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import _fsdd
import numpy as np
from _arrivals.early import AIR, RATE, _translation, seated_mpv
from _digit_features import features
from _shoebox import impulses
from download_mcvampire import ARCHIVE, CREDIT, MD5, verify_archive
from numpy.typing import NDArray
from scipy.signal import fftconvolve

from archive.check_measured_taps import resample_taps
from cabinrir.calibration.mcvampire import MeasuredResponse, iter_responses
from cabinrir.rendering import early_impulses
from cabinrir.rendering._early_signal import _bandpass

Array = NDArray[np.float64]
MODELS = ("Dry", "Free", "Box", "MPV 2", "MPV 3")
TEST_COUNT = 5
RIDGE = 0.1


def responses(mouths: list[MeasuredResponse]) -> tuple[dict[str, Array], Array]:
    """Return training conditions and measured test taps at overhead microphone 13."""
    if [r.member for r in mouths] != [f"ir/ir_mouth_pos{i}_0.wav" for i in range(1, 9)]:
        raise ValueError("expected eight forward-facing mouths in seat order")
    scene = seated_mpv()
    shift = _translation(scene.spec, mouths)
    sources = np.stack([r.source_m for r in mouths]) + shift
    receiver = mouths[0].microphones_m[12:13] + shift
    env = scene.spec.envelope
    lengths = np.array([env.cabin_length, env.cabin_width_shoulder, env.cabin_height])
    free, box = impulses(lengths, sources, receiver, AIR.c0)
    early = early_impulses(
        scene.shell,
        spec=scene.spec,
        profile=scene.profile,
        source_positions=sources,
        receiver_positions=receiver,
        sample_rate_hz=RATE,
        max_order=3,
        air=AIR,
    )
    if not np.all(early.path_counts[..., 0] == 1):
        raise ValueError("expected direct visibility from every seat to M13")
    taps = _bandpass(RATE)
    measured = resample_taps(np.stack([r.rirs[12] for r in mouths]), RATE)
    test = fftconvolve(measured, taps[None, :], axes=-1)
    models = {
        "Dry": taps[None, :],
        "Free": free[:, 0],
        "Box": box[:, 0],
        "MPV 2": early.by_order[:, 0, :3].sum(axis=1),
        "MPV 3": early.samples[:, 0],
    }
    # Give every condition the same analysis duration. Keep all recorded arrivals.
    return {
        name: np.pad(h, ((0, 0), (0, test.shape[1] - h.shape[1]))) for name, h in models.items()
    }, test


def examples(clips: NDArray[np.object_], paths: Array) -> Array:
    """Return [speaker, digit, repetition, path, feature] without saving audio."""
    result = np.empty((*clips.shape, len(paths), 192))
    for index in np.ndindex(clips.shape):
        result[index] = features(clips[index], paths)
    return result


def recognize(train: Array, test: Array) -> NDArray[np.intp]:
    """Fit feature scaling and class weights on the other speakers only."""
    if (
        train.ndim != 5
        or test.ndim != 5
        or train.shape[:2] != test.shape[:2]
        or train.shape[-1] != test.shape[-1]
        or train.shape[0] < 2
        or train.shape[1] < 2
        or not train.size
        or not test.size
        or not np.isfinite(train).all()
        or not np.isfinite(test).all()
    ):
        raise ValueError("expected finite matching speaker, digit and feature axes")
    speakers, digits, _, _, width = train.shape
    predictions = np.empty(test.shape[:-1], dtype=np.intp)
    for held in range(speakers):
        # Move digit first so each class occupies a contiguous equal-sized block.
        block = train[np.arange(speakers) != held].swapaxes(0, 1).reshape(digits, -1, width)
        x = block.reshape(-1, width)
        center, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale < 1e-12] = 1
        x = (x - center) / scale
        # One-hot least squares with the same penalty per example in every condition.
        gram = x.T @ x / len(x) + RIDGE * np.eye(width)
        cross = x.reshape(digits, -1, width).sum(axis=1).T / len(x)
        weights = np.linalg.solve(gram, cross)
        scores = ((test[held] - center) / scale) @ weights
        predictions[held] = scores.argmax(axis=-1)
    return predictions


def score(
    clips: NDArray[np.object_], models: dict[str, Array], measured: Array
) -> dict[str, NDArray[np.bool_]]:
    """Cross every eligible recording with every path in its condition."""
    test = examples(clips[:, :, :TEST_COUNT], measured)
    labels = np.arange(clips.shape[1])[None, :, None, None]
    correct = {}
    for name in MODELS:
        train = examples(clips[:, :, TEST_COUNT:], models[name])
        correct[name] = recognize(train, test) == labels
    return correct


def report(correct: dict[str, NDArray[np.bool_]]) -> str:
    """Count paired changes, keeping test speaker, digit, clip and seat fixed."""
    box = correct["Box"]
    if box.shape != (len(_fsdd.SPEAKERS), 10, TEST_COUNT, 8) or box.dtype.kind != "b":
        raise ValueError("expected boolean decisions for each speaker, digit, test clip and seat")
    rows = [
        "# Isolated spoken digits through measured cabin paths",
        "",
        "M13, eight seats, 16 kHz analysis. Simulation assumes M1 at 1.27 m and 343 m/s. "
        "Train on indices 5–49 of the other speakers. Test on 0–4 of the held speaker. "
        "The 300 test clips each appear at eight seats. Decisions share recordings and paths.",
        "",
        "| Training | Correct | Accuracy | Gains vs Box | Losses vs Box |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    speakers = []
    for name in MODELS:
        hits = correct[name]
        if hits.shape != box.shape or hits.dtype.kind != "b":
            raise ValueError("expected matching boolean scores")
        rows.append(
            f"| {name} | {hits.sum()}/{hits.size} | {hits.mean():.2%} "
            f"| {(hits & ~box).sum()} | {(~hits & box).sum()} |"
        )
    for i, speaker in enumerate(_fsdd.SPEAKERS):
        counts = " | ".join(str(correct[name][i].sum()) for name in MODELS)
        speakers.append(f"| {speaker} | {counts} |")
    rows.extend(
        [
            "",
            f"Correct decisions per held speaker out of {box[0].size}.",
            "",
            "| Speaker | " + " | ".join(MODELS) + " |",
            "| --- |" + " ---: |" * len(MODELS),
            *speakers,
            "",
            "Training uses simulated paths or dry speech. Test speech is convolved with "
            "measured transfers. This evaluates isolated words with known clip boundaries.",
            "",
            "Derived from " + _fsdd.CREDIT + ". Resampled, filtered and scored locally.",
            "",
            f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}. "
            "Translated the measured layout and filtered the forward mouth sweeps.",
            "",
            f"FSDD ZIP SHA-256 `{_fsdd.SHA256}`. McVAMPIRE ZIP MD5 `{MD5}`.",
            "",
            f"Python {platform.python_version()}, "
            + ", ".join(
                f"{name} {version(name)}"
                for name in ("numpy", "scipy", "pyroomacoustics", "cadquery", "trimesh")
            )
            + ".",
        ]
    )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("digits", type=Path, help="Local FSDD v1.0.10 archive")
    parser.add_argument("--vehicle", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    args = parser.parse_args(argv)
    try:
        verify_archive(args.vehicle)
        clips = _fsdd.read_digits(args.digits)
        with ZipFile(args.vehicle) as data:
            mouths = [r for r in iter_responses(data) if r.mouth_angle_deg == 0]
        models, measured = responses(mouths)
        print(report(score(clips, models, measured)))
    except (
        OSError,
        ValueError,
        BadZipFile,
        ArithmeticError,
        RuntimeError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
