"""Check geometric roof delays against measured peaks and mismatched yaw controls."""

from collections.abc import Iterable

import numpy as np
from compare_measured_early import AIR, CONFIGS, DROPS_M, _translation, mouth_groups
from scipy.signal import find_peaks

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, SAMPLE_RATE_HZ, MeasuredResponse
from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import CabinShell
from cabinrir.solvers._cavity import verify_points
from cabinrir.solvers._specular import trace

ANGLES = len(MOUTH_ANGLES_DEG)
FORWARD = MOUTH_ANGLES_DEG.index(0)
WINDOW = 50


def _ordered(responses: Iterable[MeasuredResponse]) -> list[MeasuredResponse]:
    ordered = []
    for group in mouth_groups(responses):
        by_angle = {r.mouth_angle_deg: r for r in group}
        ordered.extend(by_angle[a] for a in MOUTH_ANGLES_DEG)
    return ordered


def _windows(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the first absolute maximum as a timing proxy, retaining the onset offset."""
    level = np.abs(samples)
    peak = level.max(axis=1, keepdims=True)
    if not np.isfinite(peak).all() or (peak == 0).any():
        raise ValueError("expected finite non-silent microphone responses")
    start = level.argmax(axis=1)
    onset = (level >= 0.1 * peak).argmax(axis=1)
    if np.any(start + WINDOW > level.shape[1]):
        raise ValueError("incomplete peak window")
    segment = np.take_along_axis(level, start[:, None] + np.arange(WINDOW), axis=1)
    return segment / peak, start - onset


def _paths(
    shell: CabinShell, source: np.ndarray, mic: np.ndarray
) -> tuple[bool, float, bool, bool]:
    """Return visibility, earliest roof lag in samples, multiple roofs and a nearby reflection from another surface."""
    clear, hits = trace(shell.mesh, shell.tags, source, mic)
    direct = np.linalg.norm(source - mic)
    roofs, others = [], []
    for hit in hits:
        length = np.linalg.norm(source - hit.point_m) + np.linalg.norm(mic - hit.point_m)
        target = roofs if hit.tag == "headliner" else others
        target.append((length - direct) * SAMPLE_RATE_HZ / AIR.c0)
    first = min(roofs, default=np.nan)
    return clear, first, len(roofs) > 1, any(abs(t - first) <= 2 for t in others)


def _controls(peaks: np.ndarray, lags: np.ndarray, tolerance: int) -> tuple[int, int, int, int]:
    """Apply one cyclic shift to all seats. Axes are seat, angle and sample."""
    # find_peaks excludes the endpoints. Never count a truncated search as a miss.
    if not np.all((lags > tolerance) & (lags < peaks.shape[-1] - 1 - tolerance)):
        raise ValueError("predicted delay falls outside the peak search window")
    near = np.abs(np.arange(peaks.shape[-1]) - lags[..., None]) <= tolerance
    hits = np.stack([(peaks & np.roll(near, k, axis=1)).any(axis=2) for k in range(lags.shape[1])])
    totals = hits.sum(axis=(1, 2))
    same = (hits == hits[0]).all(axis=0).sum()
    return int(totals[0]), int(totals[1:].min()), int(totals[1:].max()), int(same)


def compare(responses: Iterable[MeasuredResponse]) -> str:
    """Check all three fixed placements without evaluating any material model."""
    mouths = _ordered(responses)
    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    nominal = _translation(spec, mouths)
    shell = build_cabin(spec, seats=True, occupants=False, c0=AIR.c0)
    sources = np.stack([r.source_m for r in mouths])
    mics = mouths[0].microphones_m
    distances = np.linalg.norm(sources[FORWARD::ANGLES, None] - mics, axis=2)
    nearest = distances.argmin(axis=1)  # First channel on a tie. Keep it for every yaw.
    channels = np.repeat(nearest, ANGLES)
    windows, offsets = _windows(
        np.stack([r.rirs[j] for r, j in zip(mouths, channels, strict=True)])
    )
    heights = []
    geometry = []
    for drop in DROPS_M:
        shift = nominal - [0, 0, drop]
        heights.append(f"{shift[2]:.2f}")
        src, rec = verify_points(shell, spec, sources + shift, mics + shift, AIR.c0)
        geometry.append([_paths(shell, s, rec[j]) for s, j in zip(src, channels, strict=True)])
    clear, lag, multiple, competing = np.asarray(geometry).transpose(2, 0, 1)
    # Keep whole seats across placements so every permutation tests the same sweeps.
    valid = (clear == 1) & np.isfinite(lag)
    keep = valid.all(axis=0).reshape(8, ANGLES).all(axis=1)
    if not keep.any():
        raise ValueError("no seat has visible direct and roof paths for every angle and placement")
    rows = [
        f"0° direct time and excess roof delay (ms) at mic 1 heights {', '.join(heights)} m",
        "Seat | Mic | Direct | Roof delays | Eligible",
    ]
    for i, j in enumerate(nearest):
        times = lag[:, i * ANGLES + FORWARD] * 1000 / SAMPLE_RATE_HZ
        delays = " / ".join(f"{t:.3f}" if np.isfinite(t) else "—" for t in times)
        direct = distances[i, j] * 1000 / AIR.c0
        rows.append(f"{i + 1} | {j + 1} | {direct:.3f} | {delays} | {'yes' if keep[i] else 'no'}")
    rows.append(
        f"Across {len(mouths)} sweeps the maximum follows the −20 dB onset by "
        f"{offsets.min()}–{offsets.max()} samples."
    )
    rows.append(
        "Z (m) | Blocked direct | No roof | Multiple roof paths | Other surface within 2 samples"
    )
    for k, z in enumerate(heights):
        counts = (clear[k] == 0, np.isnan(lag[k]), multiple[k], competing[k])
        rows.append(z + "".join(f" | {np.count_nonzero(x)}" for x in counts))
    rows.append(
        f"Matching peaks in {keep.sum() * ANGLES} eligible sweeps. No reflection is identified."
    )
    rows.append("Z (m) | Threshold | Tolerance (samples) | Matches | Shifted range | Invariant")
    for threshold in (0.10, 0.15):
        peaks = np.zeros_like(windows, dtype=bool)
        for row, wave in zip(peaks, windows, strict=True):
            row[find_peaks(wave, height=threshold, prominence=0.05, distance=2)[0]] = True
        for tolerance in (1, 2):
            for z, delays in zip(heights, lag, strict=True):
                match, low, high, same = _controls(
                    peaks.reshape(8, ANGLES, WINDOW)[keep],
                    delays.reshape(8, ANGLES)[keep],
                    tolerance,
                )
                rows.append(
                    f"{z} | {threshold:.2f} | {tolerance} | {match} | {low}–{high} | {same}"
                )
    return "\n".join(rows)
