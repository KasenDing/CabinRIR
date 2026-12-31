"""Screen side-window delays against other paths before looking at measured peaks."""

from collections.abc import Iterable

import numpy as np
from compare_measured_early import (
    DROPS_M,
    SeatedMPV,
    _translation,
    measured_arrivals,
    ordered_mouths,
    seated_mpv,
)
from scipy.signal import find_peaks

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, SAMPLE_RATE_HZ, MeasuredResponse
from cabinrir.geometry import CabinEnvelope
from cabinrir.geometry.shell import CabinShell
from cabinrir.materials import Air
from cabinrir.solvers._cavity import verify_points
from cabinrir.solvers._specular import trace, trace_pairs
from cabinrir.solvers.pffdtd_adapter import C0

ANGLES = len(MOUTH_ANGLES_DEG)
SAMPLES_M = SAMPLE_RATE_HZ / C0
GUARD = 12  # 0.5 ms


def _panel(env: CabinEnvelope, point: np.ndarray) -> int | None:
    """Classify a glass_side_rear hit on the MPV's ruled side or rear planes."""
    x, y, z = point
    rise = z - env.sill_height
    fraction = rise / (env.cabin_height - env.sill_height)
    width = (1 - fraction) * env.cabin_width_shoulder + fraction * env.cabin_width_roof
    rear_x = env.cabin_length - rise / np.tan(np.deg2rad(env.rear_glass_rake_deg))
    side = abs(abs(y) - width / 2) < 1e-7
    rear = abs(x - rear_x) < 1e-7
    if side == rear:
        raise ValueError("expected one unambiguous glazing plane")
    return int(y > 0) if side else None


def _paths(
    mpv: SeatedMPV, source: np.ndarray, mic: np.ndarray
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Excess and nearest other first-order or direct delay in samples, left then right."""
    clear, hits = trace(mpv.shell.mesh, mpv.shell.tags, source, mic)
    direct = np.linalg.norm(source - mic)
    delays = [0.0]
    indices = {}
    for hit in hits:
        length = np.linalg.norm(source - hit.point_m) + np.linalg.norm(mic - hit.point_m)
        delays.append((length - direct) * SAMPLES_M)
        if hit.tag == "glass_side_rear":
            side = _panel(mpv.spec.envelope, hit.point_m)
            if side is not None:
                if side in indices:
                    raise ValueError("multiple reflections on one side plane")
                indices[side] = len(delays) - 1
    lags, gaps = np.full((2, 2), np.nan)
    for side, i in indices.items():
        lags[side] = delays[i]
        gaps[side] = min(abs(t - delays[i]) for j, t in enumerate(delays) if j != i)
    return clear, lags, gaps


def _second_gap(shell: CabinShell, source: np.ndarray, mic: np.ndarray, lag: float) -> float:
    """Distance to the nearest visible two-bounce specular arrival in samples."""
    direct = np.linalg.norm(source - mic)
    gap = np.inf
    for a, b in trace_pairs(shell.mesh, shell.tags, source, mic):
        length = (
            np.linalg.norm(source - a.point_m)
            + np.linalg.norm(np.subtract(a.point_m, b.point_m))
            + np.linalg.norm(mic - b.point_m)
        )
        gap = min(gap, abs((length - direct) * SAMPLES_M - lag))
    return gap


def _peaks(level: np.ndarray, height: float) -> np.ndarray:
    peaks = np.zeros(level.shape, dtype=bool)
    for idx in np.ndindex(level.shape[:-1]):
        found, _ = find_peaks(level[idx], height=height, prominence=0.05, distance=2)
        peaks[idx][found] = True
    return peaks


def _controls(
    peaks: np.ndarray, anchor: np.ndarray, lags: np.ndarray, tolerance: int = 2
) -> np.ndarray:
    """Move only the excess delays across yaw, keeping the recordings and clocks fixed."""
    hits = []
    for k in range(lags.shape[1]):
        center = anchor + np.roll(lags, k, axis=1)
        if not np.all((center > tolerance) & (center < peaks.shape[-1] - 1 - tolerance)):
            raise ValueError("incomplete peak search window")
        near = np.abs(np.arange(peaks.shape[-1]) - center[..., None]) <= tolerance
        hits.append((peaks & near).any(axis=-1))
    return np.stack(hits)


def _direct_control(onset: np.ndarray, flight: np.ndarray) -> str:
    """Compare relative onsets after removing one clock offset per sweep and shift."""
    medians = []
    for k in range(ANGLES):
        shifted = np.roll(flight.reshape(-1, ANGLES, flight.shape[1]), k, axis=1)
        delta = onset - shifted.reshape(onset.shape)
        medians.append(np.median(abs(delta - np.median(delta, axis=1, keepdims=True))))
    return (
        f"Median absolute direct timing error ({onset.size} channels, samples): "
        f"{medians[0]:.3f}, shifted {min(medians[1:]):.3f}–{max(medians[1:]):.3f}."
    )


def _score(hits: np.ndarray) -> str:
    count = hits.sum(axis=(1, 2))
    return f"{count[0]} | {count[1:].min()}–{count[1:].max()}"


def compare(responses: Iterable[MeasuredResponse]) -> str:
    mouths = ordered_mouths(responses)
    mpv = seated_mpv(Air(c0=C0))
    nominal = _translation(mpv.spec, mouths)
    sources = np.stack([r.source_m for r in mouths])
    mics = mouths[0].microphones_m
    samples = np.stack([r.rirs for r in mouths])
    flight = np.linalg.norm(sources[:, None] - mics, axis=-1) / C0
    common = measured_arrivals(samples, flight) * SAMPLE_RATE_HZ
    level = abs(samples)
    peak = level.max(axis=-1, keepdims=True)
    onset = (level >= 0.1 * peak).argmax(axis=-1)
    level = level / peak

    shifts = nominal - np.array([[0, 0, d] for d in reversed(DROPS_M)])
    clear = np.empty((len(shifts), len(mouths), len(mics)), dtype=bool)
    delays = np.empty((*clear.shape, 2))
    gaps = np.empty_like(delays)
    points = []
    for h, shift in enumerate(shifts):
        src, rec = verify_points(mpv.shell, mpv.spec, sources + shift, mics + shift, C0)
        points.append((src, rec))
        for i, j in np.ndindex(flight.shape):
            clear[h, i, j], delays[h, i, j], gaps[h, i, j] = _paths(mpv, src[i], rec[j])

    # Require the same seat, channel and side at every height and every yaw.
    visible = clear.reshape(len(shifts), -1, ANGLES, len(mics)).all(axis=(0, 2))
    stable = np.isfinite(delays).reshape(len(shifts), -1, ANGLES, len(mics), 2).all(axis=(0, 2))
    stable &= visible[..., None]
    keep = stable & (gaps > GUARD).reshape(len(shifts), -1, ANGLES, len(mics), 2).all(axis=(0, 2))
    seats, channels, sides = np.where(keep)
    if not seats.size:
        raise ValueError("no complete side-window groups")
    # Gather all yaws of each retained group before computing second order.
    i = seats[:, None] * ANGLES + np.arange(ANGLES)
    j = channels[:, None]
    lags = delays[:, i, j, sides[:, None]]
    second = np.empty_like(lags)
    for h, (src, rec) in enumerate(points):
        for g, a in np.ndindex(i.shape):
            second[h, g, a] = _second_gap(mpv.shell, src[i[g, a]], rec[channels[g]], lags[h, g, a])

    summary = [
        _direct_control(onset, flight * SAMPLE_RATE_HZ),
        f"Clear seat/mic pairs: {visible.sum()}/{visible.size}. Stable paths (left/right): "
        f"{stable[..., 0].sum()}/{stable[..., 1].sum()}. After first-order screen: "
        f"{keep[..., 0].sum()}/{keep[..., 1].sum()} ({i.size} arrivals per placement).",
        f"Groups clear of second order throughout at ±12 / ±2 samples: "
        f"{(second > GUARD).all(axis=(0, 2)).sum()} / {(second > 2).all(axis=(0, 2)).sum()}.",
    ]
    tables = _tables(shifts, lags, second, level[i, j], onset[i, j], common[i, j])
    return "\n".join(summary) + "\n\n" + tables


def _tables(
    shifts: np.ndarray,
    lags: np.ndarray,
    second: np.ndarray,
    level: np.ndarray,
    onset: np.ndarray,
    common: np.ndarray,
) -> str:
    """Use the same group and yaw indices for all placements, peaks and clocks."""
    rows = [
        "| Mic 1 Z (m) | Within 12 | Within 2 | Min lag (ms) | Max lag (ms) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for shift, gap, lag in zip(shifts, second, lags, strict=True):
        ms = lag * 1000 / SAMPLE_RATE_HZ
        rows.append(
            f"| {shift[2]:.2f} | {(gap <= GUARD).sum()} | {(gap <= 2).sum()} | {ms.min():.3f} | {ms.max():.3f} |"
        )
    rows.extend(
        [
            "",
            "| Height | Z (m) | Onset | Shifted | Shared | Shifted | Changed |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for height in (0.10, 0.15):
        peaks = _peaks(level, height)
        for shift, lag in zip(shifts, lags, strict=True):
            local = _controls(peaks, onset, lag)
            shared = _controls(peaks, common, lag)
            changed = np.count_nonzero(local[0] != shared[0])
            rows.append(
                f"| {height:.2f} | {shift[2]:.2f} | {_score(local)} | {_score(shared)} | {changed} |"
            )
    return "\n".join(rows)
