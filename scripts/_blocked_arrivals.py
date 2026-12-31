"""Check microphone onsets without additional filtering where the seated MPV blocks the straight path."""

from collections.abc import Iterable
from itertools import pairwise
from math import dist, inf

import numpy as np
from compare_measured_early import DROPS_M, Array, _translation, seated_mpv
from numpy.typing import NDArray

from cabinrir._arrays import finite_numbers
from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, MeasuredResponse
from cabinrir.geometry.shell import CabinShell
from cabinrir.materials import Air
from cabinrir.solvers._cavity import verify_points
from cabinrir.solvers._specular import Reflection, trace, trace_pairs, trace_triples
from cabinrir.solvers.pffdtd_adapter import C0

Mask = NDArray[np.bool_]
SAMPLES_M = SAMPLE_RATE_HZ / C0


def excess_samples(samples: Array, flight_samples: Array, visible: Mask, fraction: float) -> Array:
    """Subtract straight flight and one visible-only clock offset per source."""
    level = abs(finite_numbers(samples, "samples"))
    flight = finite_numbers(flight_samples, "flight_samples")
    if level.ndim != 3 or not level.size or flight.shape != level.shape[:2] or (flight < 0).any():
        raise ValueError("expected nonempty [source, mic, time] and matching flight times")
    if (
        not isinstance(visible, np.ndarray)
        or np.ma.isMaskedArray(visible)
        or visible.dtype != bool
        or visible.shape != flight.shape
        or not visible.any(axis=1).all()
    ):
        raise ValueError("expected a boolean mask with a visible microphone for each source")
    threshold = finite_numbers(fraction, "fraction")
    if threshold.ndim or not 0 < threshold <= 1:
        raise ValueError("expected a peak fraction in (0, 1]")
    peak = level.max(axis=-1, keepdims=True)
    if (peak == 0).any():
        raise ValueError("each microphone needs a non-silent response")
    residual = (level >= threshold * peak).argmax(axis=-1) - flight
    offsets = [np.median(row[mask]) for row, mask in zip(residual, visible, strict=True)]
    return residual - np.asarray(offsets)[:, None]


def _paths(
    shell: CabinShell, source: Array, mic: Array, *, triples: bool
) -> tuple[bool, float, float]:
    """Direct visibility and shortest excess times through orders two and optionally three."""
    args = (shell.mesh, shell.tags, source, mic)
    clear, first = trace(*args)
    if clear:
        return True, 0.0, 0.0
    straight = dist(source, mic)

    def lag(path: tuple[Reflection, ...]) -> float:
        points = [source, *(hit.point_m for hit in path), mic]
        length = sum(dist(a, b) for a, b in pairwise(points))
        return (length - straight) * SAMPLES_M

    best = min((lag((hit,)) for hit in first), default=inf)
    best = min(best, min(map(lag, trace_pairs(*args)), default=inf))
    third = min(map(lag, trace_triples(*args)), default=inf) if triples else inf
    return False, best, min(best, third)


def compare(responses: Iterable[MeasuredResponse]) -> str:
    """Score blocked channels against a clock fixed by microphones clear at every height."""
    mouths = [r for r in responses if r.mouth_angle_deg == 0]
    mpv = seated_mpv(Air(c0=C0))
    nominal = _translation(mpv.spec, mouths)
    sources = np.stack([r.source_m for r in mouths])
    mics = mouths[0].microphones_m
    flight = np.linalg.norm(sources[:, None] - mics, axis=-1) * SAMPLES_M
    common = np.ones(flight.shape, dtype=bool)
    runs = []
    for drop in DROPS_M:
        shift = nominal - [0, 0, drop]
        src, rec = verify_points(mpv.shell, mpv.spec, sources + shift, mics + shift, C0)
        lowest = drop == max(DROPS_M)
        clear, lag, third = np.empty_like(common), np.empty_like(flight), np.empty_like(flight)
        for i, j in np.ndindex(flight.shape):
            clear[i, j], lag[i, j], third[i, j] = _paths(mpv.shell, src[i], rec[j], triples=lowest)
        common &= clear
        runs.append((shift[2], 2, ~clear, lag))
        if lowest:
            runs.append((shift[2], 3, ~clear, third))
            earlier = np.count_nonzero(np.isfinite(lag) & (third < lag))

    rows = [
        f"Common visible clock references at {C0} m/s, in seat order "
        + ", ".join(map(str, common.sum(axis=1)))
        + f" ({common.sum()} total). Third order advances {earlier} existing predictions "
        "at the lowest placement.",
        "",
        "Median excess times and absolute errors in samples exclude missing routes. "
        "Closer counts strictly smaller errors than straight flight.",
        "",
        "| Fraction | M1 Z (m) | Max order | Blocked | Missing | Measured | Predicted "
        "| Straight error | Specular error | Closer |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    raw = np.stack([r.rirs for r in mouths])
    for fraction in (0.05, 0.10, 0.20):
        excess = excess_samples(raw, flight, common, fraction)
        for z, order, blocked, prediction in runs:
            paired = blocked & np.isfinite(prediction)
            missing = blocked.sum() - paired.sum()
            row = f"| {fraction:.2f} | {z:.2f} | {order} | {blocked.sum()} | {missing} |"
            if not paired.any():
                rows.append(row + " — | — | — | — | — |")
                continue
            observed, lag = excess[paired], prediction[paired]
            straight, error = abs(observed), abs(lag - observed)
            medians = " | ".join(f"{np.median(x):.3f}" for x in (observed, lag, straight, error))
            rows.append(f"{row} {medians} | {np.count_nonzero(error < straight)} |")
    return "\n".join(rows)
