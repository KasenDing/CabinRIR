"""Compare material profiles with the same measured array and visible direct sound."""

import json
from collections.abc import Iterable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from check_measured_peaks import SITES
from compare_beamforming import FREQUENCIES, Complex, spectrum
from numpy.typing import NDArray

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, MeasuredResponse
from cabinrir.calibration.spatial import polarity_losses, spatial_loss
from cabinrir.materials import MaterialProfile, load_material_profile
from cabinrir.rendering import EarlyBandResponse
from cabinrir.solvers.early_frequencies import passband_hz

from .early import CONFIGS, experiment, seated_mpv

DESIGN = (1500, 4000)
LOW, HIGH = passband_hz(DESIGN)
BAND = (FREQUENCIES >= LOW) & (FREQUENCIES <= HIGH)
Run = tuple[float, EarlyBandResponse, EarlyBandResponse]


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


def _polarity_report(
    measured: Complex, common: NDArray[np.bool_], fields: list[tuple[float, str, Complex]]
) -> str:
    """Train once on visible direct sound, then freeze signs across all comparisons."""
    if measured.shape[:2] != (8, 14):
        raise ValueError("expected eight seats and fourteen microphones in archive order")
    # A global reversal cancels. Keep M1 positive and number the bits M2 through M14.
    signs = np.ones((2**13, 14))
    signs[:, 1:] = 1 - 2 * ((np.arange(len(signs))[:, None] >> np.arange(13)) & 1)
    m13 = 1 << 11
    height, _, direct = fields[0]
    keep = common[::2, :, None]
    training = polarity_losses(direct[::2] * keep, measured[::2] * keep, signs=signs).mean(axis=1)
    ties = np.flatnonzero(training <= training.min() + 1e-12)
    frozen = ties[0]
    flipped = ", ".join(f"M{i + 1}" for i in np.flatnonzero(signs[frozen] < 0)) or "none"
    rows = [
        f"Relative polarities with M1 fixed. Direct at {height:.2f} m, Common, seats 1, 3, 5, 7. "
        f"Reverse {flipped}. Training loss {training[frozen]:.6f} "
        f"({len(ties)} within 1e-12 of best).",
        "Mean spatial loss on seats 2, 4, 6, 8. M13 reverses only M13. Frozen uses the training "
        "choice. Minimum searches all 8192 assignments on these evaluation seats together "
        "for each row and is an in-sample bound.",
        "",
        "| Z (m) | Mics | Model | Released | M13 | Frozen | Minimum |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for z, model, pressure in fields:
        for label, mask in (("Common", common), ("All", np.ones_like(common))):
            keep = mask[1::2, :, None]
            losses = polarity_losses(
                pressure[1::2] * keep, measured[1::2] * keep, signs=signs
            ).mean(axis=1)
            rows.append(
                f"| {z:.2f} | {label} | {model} | {losses[0]:.6f} | {losses[m13]:.6f} | "
                f"{losses[frozen]:.6f} | {losses.min():.6f} |"
            )
    return "\n".join(rows)


def summarize(
    measured: Complex,
    runs: list[Run],
    *,
    labels: tuple[str, str] = ("Illustrative", "Trim"),
    polarity: bool = False,
) -> str:
    """Use the same direct visibility intersection across both profiles and all heights."""
    reference, candidate = labels
    common = np.logical_and.reduce([a.path_counts[..., 0] > 0 for _, a, _ in runs])
    rows = [
        f"Mean spatial loss at {LOW}–{HIGH} Hz. Lower is better. "
        f"Common direct visibility for {common.sum()} of {common.size} pairs.",
        f"Count a seat as improved when {candidate} beats {reference} and as a direct win when "
        f"Direct beats both. Δ is {candidate.lower()} minus {reference.lower()} "
        "after dropping one microphone site at a time.",
        "",
        f"| Z (m) | Mics | Order | Direct | {reference} | {candidate} | Improved | Min Δ | Max Δ | Direct wins |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    fields = []
    for z, a, b in runs:
        if not np.array_equal(a.path_counts, b.path_counts) or not np.array_equal(
            a.by_order[..., 0, :], b.by_order[..., 0, :]
        ):
            raise ValueError("expected identical path counts and direct sound for both profiles")
        direct = spectrum(a.by_order[..., 0, :], a.sample_rate_hz)[..., BAND]
        if polarity:
            fields.append((z, "Direct", direct))
        for order in (2, 3):
            original, trim = (
                spectrum(r.by_order[..., : order + 1, :].sum(axis=2), r.sample_rate_hz)[..., BAND]
                for r in (a, b)
            )
            if polarity:
                fields.append((z, f"{reference} ≤{order}", original))
                fields.append((z, f"{candidate} ≤{order}", trim))
            for label, mask in (("Common", common), ("All", np.ones_like(common))):
                scores = _scores(measured, direct, original, trim, mask)
                rows.append(f"| {z:.2f} | {label} | {order} | {scores} |")
    if polarity:
        rows.extend(["", _polarity_report(measured, common, fields)])
    return "\n".join(rows)


def _coverage(reference: MaterialProfile, candidate: MaterialProfile, runs: list[Run]) -> str:
    """Count each affected pair once per tag, irrespective of path gain or bounce count."""
    rows = []
    for tag, a in sorted(reference.surfaces.items()):
        b = candidate.surfaces[tag]
        changed = [key for key in ("model", "scattering") if getattr(a, key) != getattr(b, key)]
        if not changed:
            continue
        for z, first, second in runs:
            counts = first.surface_path_counts[tag]
            if not np.array_equal(counts, second.surface_path_counts[tag]):
                raise ValueError(f"expected identical reflection counts on {tag}")
            pairs = [np.any(counts[..., 1 : n + 1], axis=-1).sum() for n in (2, 3)]
            rows.append(f"| {tag} | {', '.join(changed)} | {z:.2f} | {pairs[0]} | {pairs[1]} |")
    if not rows:
        return "No changes to surface models or scattering."
    return "\n".join(
        [
            "Pairs with reflections on changed surfaces. No occupants or leather seats.",
            "| Surface | Changed | Z (m) | Through order 2 | Through order 3 |",
            "| --- | --- | ---: | ---: | ---: |",
            *rows,
        ]
    )


def compare(
    responses: Iterable[MeasuredResponse],
    *,
    paths: tuple[Path, Path] | None = None,
    polarity: bool = False,
) -> str:
    labels = ("Reference", "Candidate") if paths else ("Illustrative", "Trim")
    files = paths or (
        CONFIGS / "materials/illustrative_cabin.json",
        CONFIGS / "materials/trim_comparison.json",
    )
    profiles = []
    inputs = []
    for label, path in zip(labels, files, strict=True):
        try:
            profile = load_material_profile(path)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{label} {path}: {exc}") from exc
        profiles.append(profile)
        if paths:
            data = json.dumps(profile.to_dict(), sort_keys=True, separators=(",", ":"))
            inputs.append(f"{label} | {path} | Profile SHA-256 {sha256(data.encode()).hexdigest()}")

    mouths = [r for r in responses if r.mouth_angle_deg == 0]
    mpv = seated_mpv(materials=profiles[0])
    experiments = []
    for label, profile in zip(labels, profiles, strict=True):
        try:
            scene = replace(mpv, profile=profile)
            experiments.append(experiment(mouths, mpv=scene, max_order=3, design_band_hz=DESIGN))
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
    original, trim = experiments
    measured = spectrum(original.raw, SAMPLE_RATE_HZ)[..., BAND]
    runs = []
    for (shift, _, a), (other, _, b) in zip(original.runs, trim.runs, strict=True):
        if not np.array_equal(shift, other):
            raise ValueError("expected matching MPV placements")
        runs.append((shift[2], a, b))
    scores = summarize(measured, runs, labels=labels, polarity=polarity)
    if paths is None:
        return scores
    return "\n".join(inputs) + "\n\n" + _coverage(*profiles, runs) + "\n\n" + scores
