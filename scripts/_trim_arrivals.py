"""Compare fixed trim profiles with the same measured array and visible direct sound."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
from check_measured_peaks import SITES
from compare_beamforming import FREQUENCIES, Complex, spectrum
from compare_measured_early import CONFIGS, experiment, seated_mpv
from numpy.typing import NDArray

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, MeasuredResponse
from cabinrir.calibration.spatial import spatial_loss
from cabinrir.materials import load_material_profile
from cabinrir.rendering import EarlyBandResponse
from cabinrir.solvers.early_frequencies import passband_hz

DESIGN = (1500, 4000)
LOW, HIGH = passband_hz(DESIGN)
BAND = (FREQUENCIES >= LOW) & (FREQUENCIES <= HIGH)


def _scores(
    measured: Complex, direct: Complex, original: Complex, trim: Complex, mask: NDArray[np.bool_]
) -> str:
    """Remove an entire microphone site from both predictions and the target before scoring."""
    keep = mask[..., None]
    baseline, old, new = (spatial_loss(x * keep, measured * keep) for x in (direct, original, trim))
    changes = []
    for site in SITES:
        rest = mask.copy()
        rest[:, site] = False
        if (rest.sum(axis=1) < 2).any():
            raise ValueError("need two microphones per seat after removing a site")
        subset = rest[..., None]
        a, b = (spatial_loss(x * subset, measured * subset) for x in (original, trim))
        changes.append((b - a).mean())
    direct_wins = np.count_nonzero(np.minimum(old, new) - baseline > 1e-10)
    return (
        f"{baseline.mean():.6f} | {old.mean():.6f} | {new.mean():.6f} | "
        f"{np.count_nonzero(old - new > 1e-10)} | {min(changes):+.6f} | "
        f"{max(changes):+.6f} | {direct_wins}"
    )


def summarize(
    measured: Complex, runs: list[tuple[float, EarlyBandResponse, EarlyBandResponse]]
) -> str:
    """Use the same direct visibility intersection across both profiles and all heights."""
    common = np.logical_and.reduce([a.path_counts[..., 0] > 0 for _, a, _ in runs])
    rows = [
        f"Mean spatial loss at {LOW}–{HIGH} Hz. Lower is better. "
        f"Common direct visibility for {common.sum()} of {common.size} pairs.",
        "Count a seat as improved when Trim beats Illustrative and as a direct win when "
        "Direct beats both. Δ is trim minus illustrative "
        "after dropping one microphone site at a time.",
        "",
        "| Z (m) | Mics | Order | Direct | Illustrative | Trim | Improved | Min Δ | Max Δ | Direct wins |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for z, a, b in runs:
        if not np.array_equal(a.path_counts, b.path_counts) or not np.array_equal(
            a.by_order[..., 0, :], b.by_order[..., 0, :]
        ):
            raise ValueError("expected identical path counts and direct sound for both profiles")
        direct = spectrum(a.by_order[..., 0, :], a.sample_rate_hz)[..., BAND]
        for order in (2, 3):
            original, trim = (
                spectrum(r.by_order[..., : order + 1, :].sum(axis=2), r.sample_rate_hz)[..., BAND]
                for r in (a, b)
            )
            for label, mask in (("Common", common), ("All", np.ones_like(common))):
                scores = _scores(measured, direct, original, trim, mask)
                rows.append(f"| {z:.2f} | {label} | {order} | {scores} |")
    return "\n".join(rows)


def compare(responses: Iterable[MeasuredResponse]) -> str:
    mouths = [r for r in responses if r.mouth_angle_deg == 0]
    mpv = seated_mpv()
    profile = load_material_profile(CONFIGS / "materials/trim_comparison.json")
    original, trim = (
        experiment(mouths, mpv=scene, max_order=3, design_band_hz=DESIGN)
        for scene in (mpv, replace(mpv, profile=profile))
    )
    measured = spectrum(original.raw, SAMPLE_RATE_HZ)[..., BAND]
    runs = []
    for (shift, _, a), (other, _, b) in zip(original.runs, trim.runs, strict=True):
        if not np.array_equal(shift, other):
            raise ValueError("expected matching MPV placements")
        runs.append((shift[2], a, b))
    return summarize(measured, runs)
