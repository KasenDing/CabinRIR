"""Can scalar scattering account for the early energy ratio on a fixed set of paths?"""

from collections.abc import Iterable
from dataclasses import replace
from math import inf, log10, prod, sqrt

import numpy as np
from compare_measured_early import (
    DROPS_M,
    RATE,
    Array,
    _translation,
    filtered_recordings,
    seated_mpv,
    window_db,
    window_masks,
)

from cabinrir._arrays import finite_numbers
from cabinrir.calibration.mcvampire import MeasuredResponse
from cabinrir.geometry import DeviceSpec
from cabinrir.materials import MaterialProfile
from cabinrir.rendering import PathContribution, early_response
from cabinrir.rendering._early_signal import frequencies_hz, synthesize

SPLITS_MS = (2.5, 2.0, 3.0)
ORDERS = (2, 3)
MIN_SCATTERING = 0.1
TOLERANCE_DB = 1e-9


def upper_db(first: Array, later: Array) -> float:
    """Bound the later/initial ratio with row zero fixed and other gains in [0, 1]."""
    a = finite_numbers(first, "first")
    b = finite_numbers(later, "later")
    if a.ndim != 2 or b.ndim != 2 or not a.size or not b.size or len(a) != len(b):
        raise ValueError("expected nonempty [path, time] windows with matching paths")

    # Project onto direct sound. Only negative projections can reduce this component.
    scale = np.max(abs(a))
    if not scale:
        return inf
    a = a / scale
    dots = a @ a[0]
    projection = dots[0] + np.minimum(dots[1:], 0).sum()
    # Treat a cancellation within rounding error as inconclusive.
    margin = 4 * np.finfo(float).eps * sum(a.shape) * (abs(a) @ abs(a[0])).sum()
    if projection <= margin:
        return inf

    # Each pair of paths carries a product of gains in [0, 1]. Keep both
    # symmetric cross terms when positive, including the direct path's tail.
    peak = np.max(abs(b))
    if not peak:
        return -inf
    b = b / peak
    high = np.maximum(b @ b.T, 0).sum()
    low_amplitude = (projection - margin) / sqrt(dots[0])
    return 20 * (log10(peak) - log10(scale) + log10(sqrt(high)) - log10(low_amplitude))


def _scores(
    paths: tuple[PathContribution, ...], profile: MaterialProfile, flight_s: float
) -> Array:
    """Return baseline and upper limit by split and order. The input uses minimum scattering."""
    taps = np.stack([synthesize(p.transfer, p.delay_s, p.distance_m, RATE) for p in paths])
    orders = np.array([len(p.reflections) for p in paths])
    if orders[0] != 0 or (orders[1:] == 0).any():
        raise ValueError("expected a single direct path first")
    # Restore the illustrative profile on every hit, including repeated tags.
    gains = {
        tag: sqrt((1 - surface.scattering) / (1 - MIN_SCATTERING))
        for tag, surface in profile.surfaces.items()
    }
    weights = np.array([prod(gains[h.tag] for h in p.reflections) for p in paths])
    scores = np.empty((len(SPLITS_MS), len(ORDERS), 2))
    start = np.asarray(flight_s)
    for j, order in enumerate(ORDERS):
        keep = orders <= order
        rows = taps[keep]
        base = weights[keep] @ rows
        for i, split in enumerate(SPLITS_MS):
            first, later = window_masks(rows.shape[1], start, split)
            baseline = window_db(base, start, split)
            ceiling = upper_db(rows[:, first], rows[:, later])
            if baseline > ceiling + TOLERANCE_DB:
                raise ValueError("illustrative response exceeds scattering bound")
            scores[i, j] = baseline, ceiling
    return scores


def _device(point: Array) -> DeviceSpec:
    return DeviceSpec(position_m=tuple(point.tolist()), orientation_deg=(0, 0, 0))


def compare(responses: Iterable[MeasuredResponse]) -> str:
    """Keep every pair with visible direct sound at all three placements."""
    mouths = [r for r in responses if r.mouth_angle_deg == 0]
    mpv = seated_mpv()
    nominal = _translation(mpv.spec, mouths)
    sources = np.stack([r.source_m for r in mouths])
    microphones = mouths[0].microphones_m
    flight = np.linalg.norm(sources[:, None] - microphones, axis=-1) / mpv.air.c0
    measured, arrival = filtered_recordings(np.stack([r.rirs for r in mouths]), flight)
    surfaces = {t: replace(m, scattering=MIN_SCATTERING) for t, m in mpv.profile.surfaces.items()}
    profile = replace(mpv.profile, surfaces=surfaces)
    freq = frequencies_hz()
    common = np.ones(flight.shape, dtype=bool)
    runs = []
    for drop in DROPS_M:
        shift = nominal - [0, 0, drop]
        scores = np.empty((*flight.shape, len(SPLITS_MS), len(ORDERS), 2))
        for i, j in zip(*np.nonzero(common), strict=True):
            paths = early_response(
                mpv.shell,
                spec=mpv.spec,
                profile=profile,
                air=mpv.air,
                max_order=3,
                source=_device(sources[i] + shift),
                receiver=_device(microphones[j] + shift),
                frequencies_hz=freq,
            ).paths
            if not paths or paths[0].reflections:
                common[i, j] = False
                continue
            scores[i, j] = _scores(paths, mpv.profile, flight[i, j])
        runs.append((shift[2], scores))

    if not common.any():
        raise ValueError("no common direct paths")
    lines = [
        f"Common direct visibility for {common.sum()} of {common.size} pairs.",
        "Median paired model minus measurement (dB). Below counts upper limits below measurement.",
        "",
        "| M1 Z (m) | Split (ms) | Order | Baseline | Upper limit | Below | No finite limit |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    always_below = np.ones((len(ORDERS), common.sum()), dtype=bool)
    for i, split in enumerate(SPLITS_MS):
        target = window_db(measured[common], arrival[common], split)
        for z, scores in runs:
            for j, order in enumerate(ORDERS):
                baseline, limit = scores[common][:, i, j].T - target
                below = limit < -TOLERANCE_DB
                always_below[j] &= below
                lines.append(
                    f"| {z:.2f} | {split:.1f} | {order} | {np.median(baseline):+.3f} "
                    f"| {np.median(limit):+.3f} | {below.sum()} "
                    f"| {np.isposinf(limit).sum()} |"
                )
    lines.append("")
    for order, below in zip(ORDERS, always_below, strict=True):
        pairs = [f"S{i + 1}/M{j + 1}" for i, j in np.argwhere(common)[below]]
        lines.append(
            f"Through order {order}, {below.sum()} of {below.size} pairs remain below "
            "at all heights and splits."
        )
        if pairs:
            lines.append("Seat/microphone pairs (one-based) " + ", ".join(pairs))
    return "\n".join(lines)
