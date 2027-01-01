"""Compare forward mouth sweeps with the MPV or check placement of measured points."""

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from check_measured_taps import resample_taps
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from numpy.typing import NDArray
from scipy.signal import fftconvolve
from trimesh.proximity import closest_point_naive

from cabinrir.calibration.mcvampire import (
    MOUTH_ANGLES_DEG,
    SAMPLE_RATE_HZ,
    MeasuredResponse,
    iter_responses,
)
from cabinrir.calibration.spatial import spatial_loss
from cabinrir.geometry import CabinSpec, load_cabin_spec, resolve_transducers
from cabinrir.geometry.clearance import inspect_points
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import CabinShell
from cabinrir.materials import Air, MaterialProfile, load_material_profile
from cabinrir.rendering import EarlyBandResponse, early_impulses
from cabinrir.rendering._early_signal import LATENCY_S, _bandpass
from cabinrir.solvers.early_frequencies import DESIGN_BAND_HZ
from cabinrir.solvers.pffdtd_adapter import C0, wave_clearance

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RATE = 16_000
AIR = Air(c0=343.0)
DROPS_M = (0.0, 0.03, 0.06)
Array = NDArray[np.float64]


def measured_arrivals(samples: Array, flight_s: Array) -> Array:
    """Align one common offset per sweep using native-rate −20 dB onsets."""
    amplitude = abs(samples)
    peak = amplitude.max(axis=-1, keepdims=True)
    if not np.isfinite(peak).all() or (peak == 0).any():
        raise ValueError("each sweep needs a finite non-silent response at every microphone")
    onset_s = np.argmax(amplitude >= 0.1 * peak, axis=-1) / SAMPLE_RATE_HZ
    return flight_s + np.median(onset_s - flight_s, axis=1, keepdims=True)


def window_masks(
    length: int, arrival_s: Array, split_ms: float, rate: int = RATE
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    # Compare sample indices to fractional arrivals. Each window excludes its right edge.
    t = np.arange(length) - rate * (arrival_s[..., None] + LATENCY_S)
    start, split, end = np.array([-0.5, split_ms, 10.0]) * rate / 1000
    if (t[..., 0] > start).any() or (t[..., -1] + 1 < end).any():
        raise ValueError("recording does not cover both windows")
    return (start <= t) & (t < split), (split <= t) & (t < end)


def _window_energies(
    samples: Array, arrival_s: Array, split_ms: float, rate: int
) -> tuple[Array, Array]:
    initial, later = window_masks(samples.shape[-1], arrival_s, split_ms, rate)
    power = samples**2
    first = np.sum(power, axis=-1, where=initial)
    second = np.sum(power, axis=-1, where=later)
    if not (np.isfinite(first + second) & (first > 0) & (second > 0)).all():
        raise ValueError("each window must contain finite positive energy")
    return first, second


def window_db(samples: Array, arrival_s: Array, split_ms: float, *, rate: int = RATE) -> Array:
    """Energy after the split relative to the initial window, for each selected pair."""
    first, second = _window_energies(samples, arrival_s, split_ms, rate)
    return 10 * np.log10(second / first)


def _common_direct(responses: Iterable[EarlyBandResponse]) -> NDArray[np.bool_]:
    common = np.logical_and.reduce([r.path_counts[..., 0] > 0 for r in responses])
    if not common.any():
        raise ValueError("no common direct paths")
    return common


def summarize(
    measured: Array,
    arrival_s: Array,
    flight_s: Array,
    runs: list[tuple[float, float, EarlyBandResponse]],
) -> str:
    """Keep the same pairs across all heights, split times and reflection orders."""
    common = _common_direct(r for _, _, r in runs)
    rows = [
        f"Common direct visibility for {common.sum()} of {common.size} pairs.",
        "",
        "| Mic 1 Z (m) | Minimum gap (mm) | Direct | One bounce | Two bounces |",
        "| --- | --- | --- | --- | --- |",
    ]
    for z, gap, response in runs:
        counts = response.path_counts.sum(axis=(0, 1))
        rows.append(f"| {z:.2f} | {1000 * gap:.2f} | {counts[0]} | {counts[1]} | {counts[2]} |")
    rows.extend(
        [
            "",
            "Median window levels and median paired differences in dB.",
            "",
            "| Split (ms) | Mic 1 Z (m) | Measured | Up to one | Δ1 | Up to two | Δ2 | Closer |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for split in (2.5, 2.0, 3.0):
        reference = window_db(measured[common], arrival_s[common], split)
        for z, _, response in runs:
            row = f"| {split:.1f} | {z:.2f} | {np.median(reference):+.2f} |"
            errors = []
            for order in (1, 2):
                samples = response.by_order[common][:, : order + 1].sum(axis=1)
                model = window_db(samples, flight_s[common], split)
                error = model - reference
                errors.append(np.abs(error))
                row += f" {np.median(model):+.2f} | {np.median(error):+.2f} |"
            rows.append(row + f" {np.count_nonzero(errors[1] < errors[0])} |")
    if runs[0][2].path_counts.shape[-1] == 4:
        rows.extend(["", _third_order(measured, arrival_s, flight_s, runs, common)])
    return "\n".join(rows)


def _spectra(samples: Array) -> Array:
    """Zero-pad full records to 200 ms, then keep 500 to 4000 Hz every 10 Hz."""
    size = RATE // 5
    if samples.shape[-1] > size:
        raise ValueError("record exceeds 200 ms")
    return np.fft.rfft(samples, n=size)[..., 100:801:2]


def _third_order(
    measured: Array,
    arrival_s: Array,
    flight_s: Array,
    runs: list[tuple[float, float, EarlyBandResponse]],
    common: Array,
) -> str:
    """Compare orders two and three on identical channels without fitting a gain or delay."""
    if (common.sum(axis=1) < 2).any():
        raise ValueError("need two common microphones per seat for the spatial comparison")
    rows = [
        "Positive improvement means a smaller absolute window error in dB. "
        "Flip reverses only the third-order pressure.",
        "",
        "| Z (m) | Split (ms) | Δ2 | Δ3 | Improvement | Closer | Flip improvement |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    seats = np.nonzero(common)[0]
    per_seat = []
    spatial = []
    reference = _spectra(measured)
    for z, _, response in runs:
        second = response.by_order[..., :3, :].sum(axis=2)
        extra = response.by_order[..., 3, :]
        third = second + extra
        for split in (2.5, 2.0, 3.0):
            target = window_db(measured[common], arrival_s[common], split)
            two, three, flip = (
                window_db(taps[common], flight_s[common], split) - target
                for taps in (second, third, second - extra)
            )
            gain = abs(two) - abs(three)
            rows.append(
                f"| {z:.2f} | {split:.1f} | {np.median(two):+.3f} | {np.median(three):+.3f} "
                f"| {np.median(gain):+.3f} | {np.count_nonzero(gain > 0)} "
                f"| {np.median(abs(two) - abs(flip)):+.3f} |"
            )
            if split == 2.5:
                medians = [np.median(gain[seats == i]) for i in range(len(common))]
                per_seat.append(f"- {z:.2f} m, " + ", ".join(f"{v:+.3f}" for v in medians))
        predictions = _spectra(second), _spectra(third)
        count = response.path_counts[..., 3].sum()
        for name, mask in (("Common", common), ("All", np.ones_like(common))):
            keep = mask[..., None]
            old, new = (spatial_loss(x * keep, reference * keep) for x in predictions)
            spatial.append(
                f"| {z:.2f} | {count} | {name} | {old.mean():.6f} | {new.mean():.6f} "
                f"| {np.count_nonzero(new < old)} |"
            )
    rows += [
        "",
        "Median improvement at 2.5 ms in seat order (dB)",
        "",
        *per_seat,
        "",
        "Full-record spatial loss, 500–4000 Hz. Triple counts cover all channels.",
        "",
        "| Z (m) | Triples | Mics | Order ≤2 | Order ≤3 | Seats improved |",
        "| ---: | ---: | --- | ---: | ---: | ---: |",
        *spatial,
    ]
    return "\n".join(rows)


@dataclass(frozen=True, eq=False)
class SeatedMPV:
    """Shared geometry, air and surface inputs for the early and wave calculations."""

    spec: CabinSpec
    shell: CabinShell
    profile: MaterialProfile
    air: Air


def seated_mpv(air: Air = AIR, *, materials: str = "illustrative_cabin.json") -> SeatedMPV:
    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    shell = build_cabin(spec, seats=True, occupants=False, c0=air.c0)
    profile = load_material_profile(CONFIGS / "materials" / materials)
    return SeatedMPV(spec, shell, profile, air)


@dataclass(frozen=True, eq=False)
class Experiment:
    """The same point layout and translations for all MPV comparisons."""

    sources: Array
    microphones: Array
    raw: Array
    lengths: Array
    runs: list[tuple[Array, float, EarlyBandResponse]]
    c0: float = AIR.c0


def _translation(spec: CabinSpec, mouths: list[MeasuredResponse]) -> Array:
    """Estimate one shared translation from the eight mouth centers and microphone 13."""
    forward = [r for r in mouths if r.mouth_angle_deg == 0]
    if len(forward) != 8:
        raise ValueError("expected eight forward-facing mouths in seat order")
    mics = mouths[0].microphones_m
    if mics.shape != (14, 3) or any(not np.array_equal(r.microphones_m, mics) for r in mouths):
        raise ValueError("expected the same 14 microphones in every sweep")
    seats = spec.interior
    overhead = resolve_transducers(spec).mic_array_layout
    if seats is None or seats.row_sizes != (2, 3, 3) or isinstance(overhead, str):
        raise ValueError("expected the three-row MPV and its overhead microphones")
    # Fit X with mouth centers. Use the offset acoustic points only for propagation.
    row_x = np.repeat([seats.row1_x, seats.row2_x, seats.row3_x], seats.row_sizes)
    dx = np.median(row_x - [r.center_m[0] for r in forward])
    dy = -mics[12, 1]  # Microphone 13 on the centerline.
    return np.array([dx, dy, overhead[0].position_m[2]])


def mouth_groups(responses: Iterable[MeasuredResponse]) -> list[list[MeasuredResponse]]:
    """Validate all eight seats, preserving the archive's seat and yaw order."""
    mouths = [r for r in responses if r.mouth_angle_deg is not None]
    count = len(MOUTH_ANGLES_DEG)
    if len(mouths) != 8 * count:
        raise ValueError("expected eight seats with all mouth angles")
    groups = []
    for i in range(8):
        group = mouths[i * count : (i + 1) * count]
        if {r.mouth_angle_deg for r in group} != set(MOUTH_ANGLES_DEG):
            raise ValueError("unexpected mouth angles at a seat")
        if any(not np.array_equal(r.center_m, group[0].center_m) for r in group):
            raise ValueError("mouth center changed within a seat")
        groups.append(group)
    return groups


def ordered_mouths(responses: Iterable[MeasuredResponse]) -> list[MeasuredResponse]:
    """Align acoustic points and waveforms by seat, then by signed mouth angle."""
    groups = mouth_groups(responses)
    mics = groups[0][0].microphones_m
    ordered = []
    for group in groups:
        if any(not np.array_equal(r.microphones_m, mics) for r in group):
            raise ValueError("microphone positions changed across mouth sweeps")
        by_angle = {r.mouth_angle_deg: r for r in group}
        ordered.extend(by_angle[a] for a in MOUTH_ANGLES_DEG)
    return ordered


def clearance(responses: Iterable[MeasuredResponse]) -> str:
    """Check all alternate mouth positions and the same array before voxelization."""
    groups = mouth_groups(responses)
    mouths = [r for group in groups for r in group]
    labels = [f"S{i}@{r.mouth_angle_deg:+d}°" for i, group in enumerate(groups, 1) for r in group]
    mics = mouths[0].microphones_m
    sources = np.stack([r.source_m for r in mouths])
    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    nominal = _translation(spec, mouths)
    shell = build_cabin(spec, seats=True, occupants=False, c0=C0)
    rows = [
        "| Mic 1 Z (m) | Grid | Mouth (mm) | Mic (mm) | 8 PPW | 10 PPW | 12 PPW |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for drop in DROPS_M:
        shift = nominal - [0, 0, drop]
        points = wave_clearance(
            shell, spec=spec, source_positions=sources + shift, receiver_positions=mics + shift
        )
        mouth_gap = min(p.gap_m for p in points if p.role == "source")
        mic_gap = min(p.gap_m for p in points if p.role == "receiver")
        for fcc, grid in ((False, "Cartesian"), (True, "FCC")):
            row = f"| {shift[2]:.2f} | {grid} | {mouth_gap * 1000:.2f} | {mic_gap * 1000:.2f} |"
            for ppw in (8, 10, 12):
                failed = [
                    labels[p.index] if p.role == "source" else f"M{p.index + 1}"
                    for p in points
                    if ppw not in p.supported_ppw(fcc=fcc)
                ]
                row += f" {', '.join(failed) or '—'} |"
            rows.append(row)
    return "\n".join(rows)


def speaker_gaps(responses: Iterable[MeasuredResponse]) -> str:
    """Inspect all built-in speakers and microphones under two shared translations."""
    records = [r for r in responses if r.mouth_angle_deg in (None, 0)]
    speakers, mouths = records[:6], records[6:]
    if [r.member for r in speakers] != [f"ir/ir_ls{i}.wav" for i in range(1, 7)] or any(
        r.mouth_angle_deg is not None for r in speakers
    ):
        raise ValueError("expected LS1 through LS6 in archive order")
    if [r.member for r in mouths] != [f"ir/ir_mouth_pos{i}_0.wav" for i in range(1, 9)]:
        raise ValueError("expected eight forward-facing mouths in seat order")
    spec = load_cabin_spec(CONFIGS / "vehicles/mpv_3row.json")
    nominal = _translation(spec, mouths)
    mics = mouths[0].microphones_m
    if any(not np.array_equal(r.microphones_m, mics) for r in speakers):
        raise ValueError("expected the same 14 microphones for every speaker")
    shell = build_cabin(spec, seats=True, occupants=False, c0=C0)
    points = np.vstack([np.stack([r.source_m for r in speakers]), mics])
    shifts = (nominal, nominal - [0, 0, 0.06])
    runs = [inspect_points(shell, spec=spec, positions=points + s, c0=C0) for s in shifts]
    labels = [f"LS{i}" for i in range(1, 7)] + [f"M{i}" for i in range(1, 15)]
    rows = [
        f"Assumed M1 placement at X {nominal[0]:+.3f} m and Y {nominal[1]:+.3f} m. "
        "Positive gaps lie in air.",
        "",
        f"| Point | Gap at M1 Z {shifts[0][2]:.2f} m (mm) | Nearest tag "
        f"| Gap at M1 Z {shifts[1][2]:.2f} m (mm) | Nearest tag |",
        "| --- | ---: | --- | ---: | --- |",
    ]
    for label, a, b in zip(labels, *runs, strict=True):
        rows.append(
            f"| {label} | {a.gap_m * 1000:+.2f} | {a.tag} | {b.gap_m * 1000:+.2f} | {b.tag} |"
        )
    return "\n".join(rows)


def experiment(
    responses: Iterable[MeasuredResponse],
    *,
    drops_m: tuple[float, ...] = DROPS_M,
    mpv: SeatedMPV | None = None,
    all_angles: bool = False,
    max_order: int = 2,
    design_band_hz: tuple[int, int] = DESIGN_BAND_HZ,
) -> Experiment:
    """Use the dataset's seat order and one shared translation for each trial."""
    mouths = (
        ordered_mouths(responses)
        if all_angles
        else [r for r in responses if r.mouth_angle_deg == 0]
    )
    if mpv is None:
        mpv = seated_mpv()
    spec, shell = mpv.spec, mpv.shell
    nominal = _translation(spec, mouths)
    mics = mouths[0].microphones_m
    sources = np.stack([r.source_m for r in mouths])
    runs = []
    for drop in drops_m:
        shift = nominal - [0, 0, drop]
        response = early_impulses(
            shell,
            spec=spec,
            profile=mpv.profile,
            source_positions=sources + shift,
            receiver_positions=mics + shift,
            sample_rate_hz=RATE,
            air=mpv.air,
            max_order=max_order,
            design_band_hz=design_band_hz,
        )
        _, gaps, _ = closest_point_naive(shell.mesh, np.vstack([sources, mics]) + shift)
        runs.append((shift, float(gaps.min()), response))
    env = spec.envelope
    lengths = np.array([env.cabin_length, env.cabin_width_shoulder, env.cabin_height])
    return Experiment(sources, mics, np.stack([r.rirs for r in mouths]), lengths, runs, mpv.air.c0)


def filtered_recordings(raw: Array, flight: Array) -> tuple[Array, Array]:
    arrival = measured_arrivals(raw, flight)
    converted = resample_taps(raw, RATE)
    measured = fftconvolve(converted, _bandpass(RATE)[None, None], axes=-1)
    return measured, arrival


def compare(responses: Iterable[MeasuredResponse], *, max_order: int = 2) -> str:
    data = experiment(responses, max_order=max_order)
    sources, mics, raw = data.sources, data.microphones, data.raw
    flight = np.linalg.norm(sources[:, None] - mics, axis=-1) / data.c0
    measured, arrival = filtered_recordings(raw, flight)

    dx, dy, _ = data.runs[0][0]
    runs = [(shift[2], gap, response) for shift, gap, response in data.runs]
    return (
        f"Assumed MPV placement with mic 1 at X {dx:.3f} m and Y {dy:.3f} m. "
        "Each Δ is model minus measurement.\n\n" + summarize(measured, arrival, flight, runs)
    )


def _pooled_levels(traces: Iterable[Array], arrival_s: Array, splits: tuple[float, ...]) -> Array:
    """Add energies across realizations before taking a ratio for each split and pair."""
    total = np.zeros((len(splits), 2, *arrival_s.shape))
    for samples in traces:
        for i, split in enumerate(splits):
            total[i] += _window_energies(samples, arrival_s, split, RATE)
    if not (np.isfinite(total) & (total > 0)).all():
        raise ValueError("pooled window energies must be finite and positive")
    return 10 * np.log10(total[:, 1] / total[:, 0])


def compare_rays(
    responses: Iterable[MeasuredResponse], *, seeds: list[int], pool: bool = False
) -> str:
    """Compare each ray trace with specular paths or one pool at the same ray count."""
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("provide distinct nonnegative ray seeds")
    if pool and len(seeds) < 2:
        raise ValueError("--pool-rays requires at least two distinct seeds")
    try:
        from cabinrir.solvers.pra_adapter import simulate_rir
    except ImportError as exc:
        raise ValueError(f'{exc}. Install with python -m pip install -e ".[solvers-cpu]"') from exc

    mpv = seated_mpv(materials="synthetic_jca.json")
    data = experiment(responses, mpv=mpv)
    common = _common_direct(r for _, _, r in data.runs)
    flight = np.linalg.norm(data.sources[:, None] - data.microphones, axis=-1) / data.c0
    measured, arrival = filtered_recordings(data.raw, flight)
    splits = (2.5, 2.0, 3.0)

    def levels(samples: Array, times: Array) -> Array:
        return np.stack([window_db(samples, times, split) for split in splits])

    # Align the full sweep before masking. Only the measured clock needs an offset.
    reference = levels(measured[common], arrival[common])
    taps = _bandpass(RATE)[None, :]
    # The front array has only 5.61 mm clearance at the highest placement.
    radius, rays = 0.005, 8192
    count = rays * len(seeds) if pool else rays
    mesh = mpv.shell.mesh

    def trace(shift: Array, seed: int, n_rays: int) -> Array:
        tensor = simulate_rir(
            mesh.vertices,
            mesh.faces,
            mpv.shell.tags,
            mpv.profile,
            data.sources + shift,
            data.microphones + shift,
            seed=seed,
            sample_rate_hz=RATE,
            c0=data.c0,
            n_rays=n_rays,
            receiver_radius_m=radius,
            source_normalization="green",
        )
        # The CPU adapter removes its latency. Apply the analysis FIR once per realization.
        return fftconvolve(tensor.rirs[common].astype(float), taps, axes=-1)

    baseline_label, run_label = ("Pool", "Single") if pool else ("Specular", "Ray")
    subject = "single traces" if pool else "rays"
    sampling = (
        f"one pool of {len(seeds)} × {rays} rays versus a single {count}-ray trace per seed"
        if pool
        else f"{rays} rays"
    )
    rows = [
        f"Common direct visibility for {common.sum()} of {common.size} pairs. "
        f"Synthetic JCA, {sampling} per source, radius {radius} m, seeds {seeds}.",
        "Δ is the median of model minus measurement in dB. Abs is the median absolute error. "
        f"Ranges span seeds. Closer counts pairs with smaller absolute error for {subject}.",
        "",
        f"| M1 Z (m) | Split (ms) | Measured | {baseline_label} Δ | {baseline_label} abs "
        f"| {run_label} Δ | {run_label} abs "
        "| Closer | Always closer | Always farther |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    changes = []
    improved = 0
    for shift, _, response in data.runs:
        if pool:
            traces = (trace(shift, seed, rays) for seed in seeds)
            prediction = _pooled_levels(traces, flight[common], splits)
        else:
            prediction = levels(response.samples[common], flight[common])
        errors = [levels(trace(shift, seed, count), flight[common]) - reference for seed in seeds]
        for split, target, base, ray in zip(
            splits, reference, prediction - reference, np.stack(errors, axis=1), strict=True
        ):
            signed = np.median(ray, axis=1)
            absolute = np.median(np.abs(ray), axis=1)
            baseline = np.median(np.abs(base))
            improved += np.count_nonzero(absolute < baseline)
            change = np.abs(ray) - np.abs(base)
            changes.append(change)
            closer = np.sum(change < 0, axis=1)
            rows.append(
                f"| {shift[2]:.2f} | {split:.1f} | {np.median(target):+.2f} "
                f"| {np.median(base):+.2f} | {baseline:.2f} "
                f"| {signed.min():+.2f} to {signed.max():+.2f} "
                f"| {absolute.min():.2f} to {absolute.max():.2f} "
                f"| {closer.min()} to {closer.max()} | {np.all(change < 0, axis=0).sum()} "
                f"| {np.all(change > 0, axis=0).sum()} |"
            )
    combined = np.concatenate(changes)
    rows.extend(
        [
            "",
            f"{subject.capitalize()} reduce median absolute error in {improved} of "
            f"{len(combined)} comparisons. "
            f"Across all heights, splits and seeds, {subject} are always closer for "
            f"{np.all(combined < 0, axis=0).sum()} of {common.sum()} pairs and always farther "
            f"for {np.all(combined > 0, axis=0).sum()}.",
        ]
    )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--clearance",
        action="store_true",
        help="check all 88 mouth positions and 14 mics without rendering",
    )
    modes.add_argument(
        "--speaker-gaps",
        action="store_true",
        help="report signed gaps for all six built-in speakers and 14 mics without rendering",
    )
    modes.add_argument(
        "--side-arrivals",
        action="store_true",
        help="check side-window delays against competing paths and measured mouth sweeps",
    )
    modes.add_argument(
        "--blocked-arrivals",
        action="store_true",
        help="compare released onsets with the earliest specular arrival on blocked paths",
    )
    modes.add_argument(
        "--yaw-occlusion",
        action="store_true",
        help="compare measured onset changes across adjacent angles where visibility changes",
    )
    modes.add_argument(
        "--scattering-limit",
        action="store_true",
        help="bound early window ratios when only scalar scattering changes",
    )
    modes.add_argument(
        "--compare-trim",
        action="store_true",
        help="compare two fixed trim profiles with measured microphone responses",
    )
    modes.add_argument(
        "--cpu-rays",
        type=int,
        nargs="+",
        action="extend",
        metavar="SEED",
        help="compare CPU rays with up to two specular reflections for each ray seed "
        "(solvers-cpu extra, put the archive path first)",
    )
    modes.add_argument(
        "--pool-rays",
        type=int,
        nargs="+",
        action="extend",
        metavar="SEED",
        help="pool window energies from 8192 rays per seed and compare each seed at the full "
        "ray count (at least two distinct seeds, solvers-cpu extra, put the archive path first)",
    )
    modes.add_argument(
        "--third-order",
        action="store_true",
        help="add a third reflection and compare window errors and spatial loss",
    )
    args = parser.parse_args(argv)
    if args.cpu_rays or args.pool_rays:
        command = partial(
            compare_rays, seeds=args.cpu_rays or args.pool_rays, pool=bool(args.pool_rays)
        )
        description = "Forward mouths. Translated points, resampled and filtered recordings."
    elif args.compare_trim:
        from _trim_arrivals import compare as command

        description = "Fixed fabric MPV. Released microphone signs and native measurement clock."
    elif args.scattering_limit:
        from _scattering_arrivals import compare as command

        description = "Fixed MPV impedance and placements. Independent reflected path attenuation."
    elif args.blocked_arrivals:
        from _blocked_arrivals import compare as command

        description = "Released 24 kHz forward responses without additional filtering and simulated path times."
    elif args.yaw_occlusion:
        from _blocked_arrivals import compare_yaw as command

        description = "Released 24 kHz mouth sweeps. Modeled visibility changes in a seated MPV."
    elif args.side_arrivals:
        from _side_arrivals import compare as command

        description = "Side-window timing, measured peak counts and cyclic yaw controls at 24 kHz."
    elif args.speaker_gaps:
        command = speaker_gaps
        description = "Translated positions. Signed gaps to the seated MPV air boundary."
    elif args.clearance:
        command = clearance
        description = "Translated positions. Minimum wall gaps and channels failing the grid check."
    else:
        command = partial(compare, max_order=3 if args.third_order else 2)
        description = "Translated positions and resampled, filtered impulse responses."
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = command(iter_responses(archive))
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print(description, end="\n\n")
    print(report)


if __name__ == "__main__":
    main()
