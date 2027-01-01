"""Compare forward and turning mouth measurements with CPU rays in the same seated MPV."""

from collections.abc import Callable, Iterable
from functools import partial

import compare_measured_early as early
import numpy as np
from compare_measured_early import RATE, Array, SeatedMPV
from numpy.typing import NDArray
from scipy.signal import fftconvolve

from cabinrir.calibration.mcvampire import MeasuredResponse
from cabinrir.rendering._early_signal import _bandpass
from cabinrir.solvers.rir_tensor import RIRTensor
from cabinrir.solvers.visibility import direct_visibility

RAYS = 8192
# The front array has only 5.61 mm clearance at the highest placement.
RADIUS_M = 0.005


def _pooled_levels(traces: Iterable[Array], arrival_s: Array, splits: tuple[float, ...]) -> Array:
    """Add energies across realizations before taking a ratio for each split and pair."""
    total = np.zeros((len(splits), 2, *arrival_s.shape))
    for samples in traces:
        for i, split in enumerate(splits):
            total[i] += early._window_energies(samples, arrival_s, split, RATE)
    if not (np.isfinite(total) & (total > 0)).all():
        raise ValueError("pooled window energies must be finite and positive")
    return 10 * np.log10(total[:, 1] / total[:, 0])


def _setup(seeds: list[int], *, pool: bool = False) -> tuple[SeatedMPV, Callable[..., RIRTensor]]:
    """Use one seated geometry and the same CPU settings for all ray controls."""
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("provide distinct nonnegative ray seeds")
    if pool and len(seeds) < 2:
        raise ValueError("--pool-rays requires at least two distinct seeds")
    try:
        from cabinrir.solvers.pra_adapter import simulate_rir
    except ImportError as exc:
        raise ValueError(f'{exc}. Install with python -m pip install -e ".[solvers-cpu]"') from exc

    mpv = early.seated_mpv(materials="synthetic_jca.json")
    mesh = mpv.shell.mesh
    simulate = partial(
        simulate_rir,
        mesh.vertices,
        mesh.faces,
        mpv.shell.tags,
        mpv.profile,
        sample_rate_hz=RATE,
        c0=mpv.air.c0,
        n_rays=RAYS,
        receiver_radius_m=RADIUS_M,
        source_normalization="green",
    )
    return mpv, simulate


def compare_rays(
    responses: Iterable[MeasuredResponse], *, seeds: list[int], pool: bool = False
) -> str:
    """Compare each ray trace with specular paths or one pool at the same ray count."""
    mpv, simulate = _setup(seeds, pool=pool)
    data = early.experiment(responses, mpv=mpv)
    common = early._common_direct(r for _, _, r in data.runs)
    flight = np.linalg.norm(data.sources[:, None] - data.microphones, axis=-1) / data.c0
    measured, arrival = early.filtered_recordings(data.raw, flight)
    splits = (2.5, 2.0, 3.0)

    def levels(samples: Array, times: Array) -> Array:
        return np.stack([early.window_db(samples, times, split) for split in splits])

    # Align the full sweep before masking. Only the measured clock needs an offset.
    reference = levels(measured[common], arrival[common])
    taps = _bandpass(RATE)[None, :]
    count = RAYS * len(seeds) if pool else RAYS

    def trace(shift: Array, seed: int, n_rays: int) -> Array:
        tensor = simulate(data.sources + shift, data.microphones + shift, seed=seed, n_rays=n_rays)
        # The CPU adapter removes its latency. Apply the analysis FIR once per realization.
        return fftconvolve(tensor.rirs[common].astype(float), taps, axes=-1)

    baseline_label, run_label = ("Pool", "Single") if pool else ("Specular", "Ray")
    subject = "single traces" if pool else "rays"
    sampling = (
        f"one pool of {len(seeds)} × {RAYS} rays versus a single {count}-ray trace per seed"
        if pool
        else f"{RAYS} rays"
    )
    rows = [
        f"Common direct visibility for {common.sum()} of {common.size} pairs. "
        f"Synthetic JCA, {sampling} per source, radius {RADIUS_M} m, seeds {seeds}.",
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
            traces = (trace(shift, seed, RAYS) for seed in seeds)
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


def _spatial_levels(samples: Array, arrival_s: Array, common: NDArray[np.bool_]) -> Array:
    """Center the initial levels within each seat before flattening the common pairs."""
    initial, _ = early.window_masks(samples.shape[-1], arrival_s, 2.5)
    energy = np.sum(samples**2, axis=-1, where=initial)
    if not (np.isfinite(energy[common]) & (energy[common] > 0)).all():
        raise ValueError("each common initial window must have finite positive energy")
    db = np.zeros_like(energy)
    db[common] = 10 * np.log10(energy[common])
    return (db - db.mean(axis=1, where=common, keepdims=True))[common]


def _effects(
    plus_plus: Array, plus_minus: Array, minus_plus: Array, minus_minus: Array
) -> tuple[Array, Array, Array]:
    """First sign is point, second is axis. Average each contrast over the other factor."""
    motion = ((plus_plus - minus_plus) + (plus_minus - minus_minus)) / 2
    rotation = ((plus_plus - plus_minus) + (minus_plus - minus_minus)) / 2
    return motion, rotation, plus_plus - minus_minus


def compare_turns(responses: Iterable[MeasuredResponse], *, seeds: list[int]) -> str:
    """Cross the two acoustic points and axes of the ±90° mouth sweeps."""
    mpv, simulate = _setup(seeds)
    mouths = early.ordered_mouths(responses)
    nominal = early._translation(mpv.spec, mouths)
    shifts = [nominal - [0, 0, drop] for drop in early.DROPS_M]
    mics = mouths[0].microphones_m
    endpoints = [[r for r in mouths if r.mouth_angle_deg == angle] for angle in (90, -90)]
    sources = np.array([[r.source_m for r in group] for group in endpoints])
    flight = np.linalg.norm(sources[:, :, None] - mics, axis=-1) / mpv.air.c0
    common = np.ones(flight.shape[1:], dtype=bool)
    for shift in shifts:
        view = direct_visibility(
            mpv.shell,
            spec=mpv.spec,
            source_positions=sources.reshape(-1, 3) + shift,
            receiver_positions=mics + shift,
            source_radii_m=np.zeros(2 * len(common)),
            receiver_radii_m=np.zeros(len(mics)),
            c0=mpv.air.c0,
        )
        common &= view.visible.reshape(flight.shape).all(axis=0)
    if (common.sum(axis=1) < 2).any():
        raise ValueError("each seat needs at least two common microphones")

    # Estimate the clock from all 14 channels before applying the visibility mask.
    recorded = []
    for group, times in zip(endpoints, flight, strict=True):
        samples, arrival = early.filtered_recordings(np.stack([r.rirs for r in group]), times)
        recorded.append(_spatial_levels(samples, arrival, common))
    target = recorded[0] - recorded[1]
    rows = [
        f"Common direct visibility for {common.sum()} of {common.size} pairs. "
        f"Microphones per seat {common.sum(axis=1).tolist()}.",
        f"Synthetic JCA, {RAYS} rays per source, radius {RADIUS_M} m. "
        "Median absolute error in centered +90° minus −90° initial levels (dB). "
        "Closer and farther compare the combined cardioid change to moving omni.",
        "",
        "| M1 Z (m) | Seed | Zero | Omni | Motion | Rotation | Combined | Closer | Farther |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    taps = _bandpass(RATE)[None, None]

    def levels(point: int, yaw: float | None) -> Array:
        # Positive measurement angles point left (−Y). Cabin yaw starts at +X.
        count = len(sources[point])
        tensor = simulate(
            sources[point] + shift,
            mics + shift,
            seed=seed,
            source_orientations_deg=None if yaw is None else [(0, 0, yaw)] * count,
            source_alpha=None if yaw is None else [0.5] * count,
        )
        filtered = fftconvolve(tensor.rirs.astype(float), taps, axes=-1)
        return _spatial_levels(filtered, flight[point], common)

    for shift in shifts:
        for seed in seeds:
            omni = levels(0, None) - levels(1, None)
            motion, rotation, joint = _effects(
                levels(0, -90), levels(0, 90), levels(1, -90), levels(1, 90)
            )
            changes = np.stack([np.zeros_like(omni), omni, motion, rotation, joint])
            errors = np.abs(changes - target)
            medians = " | ".join(f"{value:.2f}" for value in np.median(errors, axis=1))
            delta = errors[4] - errors[1]
            rows.append(
                f"| {shift[2]:.2f} | {seed} | {medians} "
                f"| {(delta < 0).sum()} | {(delta > 0).sum()} |"
            )
    return "\n".join(rows)
