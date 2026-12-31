"""Evaluate fixed forward beams on independently turned McVAMPIRE mouths."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from compare_beamforming import Complex, Real, gains_db, improvements, unit_weights

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, MeasuredResponse


def ordered_sweeps(records: list[MeasuredResponse]) -> Real:
    """Keep archive seat order and index each seat by the same signed angles."""
    from compare_measured_early import mouth_groups

    groups = mouth_groups(records)
    mics = groups[0][0].microphones_m
    sweeps = []
    for group in groups:
        if any(not np.array_equal(r.microphones_m, mics) for r in group):
            raise ValueError("microphone positions changed across mouth sweeps")
        by_angle = {r.mouth_angle_deg: r.rirs for r in group}
        sweeps.append(np.stack([by_angle[a] for a in MOUTH_ANGLES_DEG]))
    return np.stack(sweeps)


def yaw_scores(steering: Complex, measured: Complex) -> Real:
    """Return [ordered seat pair, target angle, interferer angle] changes in SIR."""
    if (
        measured.ndim != 4
        or measured.shape[0] < 2
        or measured.shape[1] != len(MOUTH_ANGLES_DEG)
        or not measured.size
        or steering.shape != measured[:, 0].shape
        or not np.isfinite(measured).all()
    ):
        raise ValueError("expected finite [seat, yaw, microphone, frequency] and matching beams")
    # Each forward beam sees each measured sweep just once. Form pairs in dB.
    weights = unit_weights(steering)
    gains = gains_db(weights[:, None, None], measured[None])
    target, other = np.where(~np.eye(len(steering), dtype=bool))
    return gains[target, target, :, None] - gains[target, other, None, :]


def summarize(scores: dict[str, Real]) -> str:
    """Compare each task with its controls and the same seat pair facing forward."""
    zero = MOUTH_ANGLES_DEG.index(0)
    angles = np.asarray(MOUTH_ANGLES_DEG)
    turned = angles != 0
    lines = [
        "Fixed forward beams on measured mouth sweeps. All scores in dB.",
        "",
        "| Turned | Steering | Median ΔSIR | Minimum | Positive | Median vs Box "
        "| Beats Box | Beats Nearest | Median vs forward |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, a, b in (
        ("Neither", ~turned, ~turned),
        ("Target", turned, ~turned),
        ("Interferer", ~turned, turned),
        ("Both", turned, turned),
    ):
        selected = a[:, None] & b[None, :]
        box = scores["Box"][:, selected]
        nearest = scores["Nearest"][:, selected]
        for name, score in scores.items():
            delta = score[:, selected]
            diff = delta - box
            change = delta - score[:, zero, zero, None]
            lines.append(
                f"| {label} | {name} | {np.median(delta):+.2f} | {delta.min():+.2f} "
                f"| {improvements(delta)}/{delta.size} | {np.median(diff):+.2f} "
                f"| {improvements(diff)}/{delta.size} | {improvements(delta - nearest)}/{delta.size} "
                f"| {np.median(change):+.2f} |"
            )
    return "\n".join(lines)


def yaw_report(models: dict[str, Complex], measured: Complex, path: Path) -> str:
    """Save one row per condition. Take differences within rows before summarizing."""
    scores = {name: yaw_scores(beam, measured) for name, beam in models.items()}
    report = summarize(scores)
    angles = np.asarray(MOUTH_ANGLES_DEG)
    pairs = np.where(~np.eye(len(measured), dtype=bool))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "target_seat",
                "interferer_seat",
                "target_yaw_deg",
                "interferer_yaw_deg",
                *(name.lower().replace(" ", "_") + "_db" for name in scores),
            ]
        )
        for k, (target, other) in enumerate(zip(*pairs, strict=True)):
            for i, a_deg in enumerate(angles):
                for j, b_deg in enumerate(angles):
                    writer.writerow(
                        [
                            target + 1,
                            other + 1,
                            a_deg,
                            b_deg,
                            *(s[k, i, j] for s in scores.values()),
                        ]
                    )
    return report
