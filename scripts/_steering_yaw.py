"""Evaluate fixed and position-dependent beams on independently turned McVAMPIRE mouths."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from compare_beamforming import Complex, Real, gains_db, improvements, unit_weights

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, MeasuredResponse


def ordered_sweeps(records: list[MeasuredResponse]) -> Real:
    """Keep archive seat order and index each seat by the same signed angles."""
    from compare_measured_early import ordered_mouths

    raw = np.stack([r.rirs for r in ordered_mouths(records)])
    return raw.reshape(-1, len(MOUTH_ANGLES_DEG), *raw.shape[1:])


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


def target_scores(steering: Complex, measured: Complex) -> tuple[Real, Real, Real]:
    """Keep the interferer forward. Return fixed, matched and reversed [pair, target yaw]."""
    if steering.shape != measured.shape or measured.ndim != 4:
        raise ValueError("expected matching [seat, yaw, microphone, frequency] arrays")
    zero = MOUTH_ANGLES_DEG.index(0)
    fixed = yaw_scores(steering[:, zero], measured)[:, :, zero]
    # A target's beam applies to both measured powers. Only the beam index changes.
    reverse = [MOUTH_ANGLES_DEG.index(-a) for a in MOUTH_ANGLES_DEG]
    weights = unit_weights(steering.reshape(-1, *steering.shape[2:])).reshape(steering.shape)
    target, other = np.where(~np.eye(len(steering), dtype=bool))

    def scores(w: Complex) -> Real:
        signal = gains_db(w, measured)
        interference = gains_db(w[:, None], measured[None, :, zero, None])
        return signal[target] - interference[target, other]

    return fixed, scores(weights), scores(weights[:, reverse])


def position_report(models: dict[str, Complex], measured: Complex) -> str:
    """Compare known positions with fixed forward beams and a wrong-sign control."""
    zero = MOUTH_ANGLES_DEG.index(0)
    turned = np.asarray(MOUTH_ANGLES_DEG) != 0
    scores = {name: target_scores(beam, measured) for name, beam in models.items()}
    nearest = scores["Nearest"][0][:, turned]
    lines = [
        "Target turns with the interferer facing forward. All scores in dB.",
        "",
        "| Steering | Fixed | Matched | Reversed | Matched − fixed | Beats fixed | Losses "
        "| Matched − reversed | Beats reversed | Beats fixed Nearest |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, (fixed, matched, wrong) in scores.items():
        if any(np.max(abs(x[:, zero] - fixed[:, zero])) > 1e-10 for x in (matched, wrong)):
            raise ValueError("forward scores changed when updating target position")
        f, m, w = fixed[:, turned], matched[:, turned], wrong[:, turned]
        lines.append(
            f"| {name} | {np.median(f):+.2f} | {np.median(m):+.2f} | {np.median(w):+.2f} "
            f"| {np.median(m - f):+.2f} | {improvements(m - f)} | {improvements(f - m)} "
            f"| {np.median(m - w):+.2f} | {improvements(m - w)} | {improvements(m - nearest)} |"
        )

    lines.append("")
    for control in ("Box", "MPV direct"):
        diff = scores["MPV"][1][:, turned] - scores[control][1][:, turned]
        lines.append(
            f"Matched MPV minus matched {control} has a median of {np.median(diff):+.2f} dB, "
            f"{improvements(diff)}/{diff.size} better."
        )
    return "\n".join(lines)
