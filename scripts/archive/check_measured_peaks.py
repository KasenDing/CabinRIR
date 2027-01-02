"""Check recurrent spectral peaks in a verified In-Car McVAMPIRE V1.0 ZIP."""

import argparse
import sys
from collections.abc import Iterable
from math import ceil
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _field_prediction import spherical_field
from _mode_prediction import CROSS_HZ, SITES, WEIGHTS, _check, spectra
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, MeasuredResponse, iter_responses

Array = NDArray[np.float64]
LOW, HIGH = 40, 400
ANGLES = (-90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90)


def powers(rirs: Array, duration_ms: int = 85, fade_ms: int = 0) -> Array:
    """Give each path unit mean power over 40–400 Hz, keeping the original time origin."""
    x = np.asarray(rirs)
    if (
        x.shape[-1:] != (2040,)
        or not x.size
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected finite real records of 2040 samples")
    if type(duration_ms) is not int or not 0 < duration_ms <= 85:
        raise ValueError("duration_ms must be an integer from 1 to 85")
    if type(fade_ms) is not int or not 0 <= fade_ms < duration_ms:
        raise ValueError("fade_ms must be a nonnegative integer shorter than the record")
    n = SAMPLE_RATE_HZ // 1000
    segment = x[..., : duration_ms * n].astype(np.float64)
    if fade_ms:
        count = n * fade_ms
        segment[..., -count:] *= np.hanning(2 * count)[count:]
    # Zero padding samples the same finite-record spectrum at 1 Hz intervals.
    power = abs(np.fft.rfft(segment, n=SAMPLE_RATE_HZ)[..., LOW : HIGH + 1]) ** 2
    mean = power.mean(axis=-1, keepdims=True)
    if not np.all(np.isfinite(mean) & (mean > 0)):
        raise ValueError("each path needs finite positive in-band power")
    return power / mean


def peaks(power: Array, duration_ms: int = 85, prominence_db: float = 0.5) -> dict[int, float]:
    """Return interior maxima and their prominence on the integer-Hz grid."""
    p = np.asarray(power)
    if (
        p.shape != (HIGH - LOW + 1,)
        or p.dtype.kind not in "iuf"
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not p.any()
    ):
        raise ValueError("expected a nonzero power spectrum at 40–400 Hz")
    if type(duration_ms) is not int or not 0 < duration_ms <= 85:
        raise ValueError("duration_ms must be an integer from 1 to 85")
    if not np.isfinite(prominence_db) or prominence_db < 0:
        raise ValueError("prominence_db must be nonnegative and finite")
    distance = ceil(1000 / duration_ms)
    db = 10 * np.log10(np.maximum(p, np.finfo(float).tiny))
    indices, props = find_peaks(db, distance=distance, prominence=prominence_db)
    return {
        int(i + LOW): float(level)
        for i, level in zip(indices, props["prominences"], strict=True)
        if distance <= i <= HIGH - LOW - distance
    }


def site_powers(paths: Array) -> Array:
    """Collapse each nearby pair before pooling across the eight receiver sites."""
    if paths.shape != (14, HIGH - LOW + 1):
        raise ValueError("expected 14 microphone spectra in WAV order")
    return np.stack([paths[list(site)].mean(axis=0) for site in SITES])


def _ordered(records: Iterable[MeasuredResponse]) -> list[MeasuredResponse]:
    """Put built-ins first, then every signed yaw at each seat."""
    speakers = []
    mouths: dict[tuple[float, ...], dict[int, MeasuredResponse]] = {}
    for response in records:
        angle = response.mouth_angle_deg
        if angle is None:
            speakers.append(response)
        else:
            chair = mouths.setdefault(tuple(response.center_m), {})
            if angle in chair:
                raise ValueError("duplicate mouth angle at one position")
            chair[angle] = response
    if (
        len(speakers) != 6
        or len(mouths) != 8
        or any(row.keys() != set(ANGLES) for row in mouths.values())
    ):
        raise ValueError("expected six built-in sources and eleven angles at each of eight seats")
    return speakers + [row[a] for row in mouths.values() for a in ANGLES]


def groups(
    records: Iterable[MeasuredResponse], duration_ms: int, fade_ms: int
) -> tuple[Array, Array]:
    """Return source position × angle × receiver site × Hz within each family."""
    values = np.stack(
        [site_powers(powers(r.rirs, duration_ms, fade_ms)) for r in _ordered(records)]
    )
    return values[:6, None], values[6:].reshape(8, len(ANGLES), *values.shape[1:])


def pattern_scores(field: np.ndarray, omit: tuple[int, ...] = ()) -> tuple[float, float, float]:
    """Single-pattern shares and cross-family overlap, averaged over frequencies."""
    _check(field, (None, 14, None), "cfiu")
    if len(field) not in (6 + 8, 6 + 8 * len(ANGLES)) or (omit and omit not in SITES):
        raise ValueError("expected six built-ins, forward or all mouths and a whole site to omit")
    # Each source has its own unknown complex gain at each frequency. Retain
    # microphone phase differences and recompute norms after dropping a site.
    weights = WEIGHTS.copy()
    weights[list(omit)] = 0
    x = field.transpose(2, 0, 1) * weights
    norm = np.hypot.reduce(np.abs(x), axis=2, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("each retained source needs positive finite energy at every frequency")
    x /= norm
    speakers, mouths = x[:, :6], x[:, 6:]

    def share(family: np.ndarray) -> float:
        largest = np.linalg.svd(family, compute_uv=False)[:, 0]
        return float(np.mean(largest**2) / family.shape[1])

    overlap = np.abs(speakers.conj() @ mouths.transpose(0, 2, 1)) ** 2
    return share(speakers), share(mouths), float(overlap.mean())


def pattern_report(records: Iterable[MeasuredResponse]) -> str:
    """Compare measured complex fields and spherical spreading on the same array."""
    data = _ordered(records)
    sources = np.stack([r.source_m for r in data])
    direct = spherical_field(sources, data[0].microphones_m, CROSS_HZ)
    rirs = np.stack([r.rirs for r in data])
    fields = {ms: spectra(rirs, ms, CROSS_HZ) for ms in (85, 60)}
    forward = np.array([r.mouth_angle_deg in (None, 0) for r in data])
    rows = [
        "Best single-pattern share per family and mean squared overlap across families.",
        "Omit one site at a time. Δ is measured minus Direct overlap on the retained sites.",
        "",
        "| Hz | Mouth yaw | Field (ms) | Built-in | Mouth | Overlap | Omit site Δ |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for band in np.split(np.arange(len(CROSS_HZ)), 2):
        hz = f"{CROSS_HZ[band[0]]}–{CROSS_HZ[band[-1]]}"
        for yaw, keep in (("0°", forward), ("All", slice(None))):
            reference = direct[keep][..., band]
            a, b, c = pattern_scores(reference)
            rows.append(f"| {hz} | {yaw} | Direct | {a:.5f} | {b:.5f} | {c:.5f} | — |")
            baseline = np.array([pattern_scores(reference, site)[2] for site in SITES])
            for ms, field in fields.items():
                observed = field[keep][..., band]
                a, b, c = pattern_scores(observed)
                delta = np.array([pattern_scores(observed, site)[2] for site in SITES]) - baseline
                rows.append(
                    f"| {hz} | {yaw} | {ms} | {a:.5f} | {b:.5f} | {c:.5f} | "
                    f"{delta.min():+.5f} to {delta.max():+.5f} |"
                )
    return "\n".join(rows)


def match(reference: Iterable[int], observed: Iterable[int], tolerance: int) -> dict[int, int]:
    """Maximize the matched count, then minimize total absolute frequency deviation."""
    a, b = sorted(reference), sorted(observed)
    if not a or not b:
        return {}
    offsets = np.abs(np.subtract.outer(a, b))
    # One rejected pair costs more than every admissible difference combined.
    penalty = min(len(a), len(b)) * tolerance + 1
    rows, cols = linear_sum_assignment(np.where(offsets <= tolerance, offsets, penalty))
    return {a[i]: b[j] for i, j in zip(rows, cols, strict=True) if offsets[i, j] <= tolerance}


def _counts(reference: dict[int, float], spectra: Array) -> dict[int, str]:
    candidates = [peaks(p) for p in spectra]
    counts = []
    for tolerance in (6, 12):
        matches = [match(reference, row, tolerance) for row in candidates]
        counts.append({f: sum(f in m for m in matches) for f in reference})
    return {f: f"{counts[0][f]}, {counts[1][f]} of {len(spectra)}" for f in reference}


def _support(name: str, data: Array) -> list[str]:
    pooled = peaks(data.mean(axis=(0, 1, 2)))
    positions = _counts(pooled, data.mean(axis=(1, 2)))
    sites = _counts(pooled, data.mean(axis=(0, 1)))
    angles = _counts(pooled, data.mean(axis=(0, 2))) if data.shape[1] > 1 else {}
    return [
        f"| {name} | {hz} | {level:.2f} | {positions[hz]} | {sites[hz]} | {angles.get(hz, '—')} |"
        for hz, level in pooled.items()
    ]


def summarize(records: Iterable[MeasuredResponse]) -> str:
    """Report all pooled peaks, paired locations and support under two tolerances."""
    data = list(records)
    rows = [
        "| Record (ms) | End fade (ms) | Minimum (dB) | Built-in (Hz) | Mouth (Hz) | Forward (Hz) | Built-in / mouth matches (Hz) |",
        "| ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    full = groups(data, 85, 0)
    for duration, fade in ((85, 0), (85, 10), (60, 0), (60, 10)):
        speakers, mouths = full if (duration, fade) == (85, 0) else groups(data, duration, fade)
        for threshold in (0.5, 1.0):
            families = (speakers, mouths, mouths[:, [ANGLES.index(0)]])
            a, b, c = [peaks(p.mean(axis=(0, 1, 2)), duration, threshold) for p in families]
            matches = match(a, b, ceil(500 / duration))
            paired = ", ".join(f"{x}/{y}" for x, y in matches.items()) or "—"
            fields = [", ".join(map(str, group)) or "—" for group in (a, b, c)]
            rows.append(
                f"| {duration} | {fade} | {threshold:.1f} | "
                + " | ".join(fields)
                + f" | {paired} |"
            )
    rows.extend(
        [
            "",
            "| Source | Hz | Prominence (dB) | Positions | Receiver sites | Angles |",
            "| --- | ---: | ---: | --- | --- | --- |",
            *_support("Built-in", full[0]),
            *_support("Mouth", full[1]),
        ]
    )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument(
        "--patterns",
        action="store_true",
        help="compare microphone pressure patterns at the two peak bands",
    )
    args = parser.parse_args(argv)
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = pattern_report if args.patterns else summarize
            result = report(iter_responses(archive))
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Derived from {CREDIT}\n\n{result}")
    if not args.patterns:
        print("\nSupport counts use ±6 Hz, then ±12 Hz on full records at 0.5 dB prominence.")
    print("Recurring spectral peaks do not establish adjacent cavity modes.")


if __name__ == "__main__":
    main()
