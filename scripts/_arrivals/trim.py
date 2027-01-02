"""Compare material profiles with the same measured array and visible direct sound."""

import json
from collections.abc import Iterable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from _steering.weights import Complex, spectrum_10hz
from archive.check_measured_peaks import SITES
from numpy.typing import NDArray

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, MeasuredResponse
from cabinrir.calibration.spatial import polarity_losses, spatial_loss
from cabinrir.materials import MaterialProfile, load_material_profile
from cabinrir.rendering import EarlyBandResponse
from cabinrir.solvers.early_frequencies import passband_hz

from .early import CONFIGS, experiment, seated_mpv

DESIGN = (1500, 4000)
Run = tuple[float, EarlyBandResponse, EarlyBandResponse]


def _bins(design_band_hz: tuple[int, int]) -> NDArray[np.int64]:
    """Select only 10 Hz bins inside the early passband, including its edges."""
    low, high = passband_hz(design_band_hz)
    bins = np.arange((low + 9) // 10, high // 10 + 1, dtype=np.int64)
    if not bins.size:
        raise ValueError(f"no 10 Hz bins in the {low}–{high} Hz passband")
    return bins


def _scores(
    measured: Complex,
    direct: Complex,
    original: Complex,
    trim: Complex,
    mask: NDArray[np.bool_],
    reduced: dict[str, tuple[Complex, Complex]],
) -> tuple[str, dict[str, str]]:
    """Keep the same microphones and direct control when omitting a material."""
    keep = mask[..., None]
    target = measured * keep
    baseline, old, new = (spatial_loss(x * keep, target) for x in (direct, original, trim))

    def direct_wins(a: NDArray[np.float64], b: NDArray[np.float64]) -> int:
        return int(np.count_nonzero(np.minimum(a, b) - baseline > 1e-10))

    deltas = {}
    for tag, pair in reduced.items():
        x, y = (spatial_loss(r * keep, target) for r in pair)
        deltas[tag] = f"{(x - old).mean():+.6f} | {(y - new).mean():+.6f} | {direct_wins(x, y)}"

    changes = []
    for site in SITES:
        rest = mask.copy()
        rest[:, site] = False
        if (rest.sum(axis=1) < 2).any():
            raise ValueError("need two microphones per seat after removing a site")
        subset = rest[..., None]
        a, b = (spatial_loss(x * subset, measured * subset) for x in (original, trim))
        changes.append((b - a).mean())
    summary = (
        f"{baseline.mean():.6f} | {old.mean():.6f} | {new.mean():.6f} | "
        f"{np.count_nonzero(old - new > 1e-10)} | {min(changes):+.6f} | "
        f"{max(changes):+.6f} | {direct_wins(old, new)}"
    )
    return summary, deltas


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
    design_band_hz: tuple[int, int] = DESIGN,
    polarity: bool = False,
) -> str:
    """Use the same direct visibility intersection across both profiles and all heights."""
    reference, candidate = labels
    bins = _bins(design_band_hz)
    if any(r.design_band_hz != design_band_hz for _, a, b in runs for r in (a, b)):
        raise ValueError("expected the same design band on both profiles at every placement")
    span = f"{bins[0] * 10}–{bins[-1] * 10}" if bins.size > 1 else str(bins[0] * 10)
    common = np.logical_and.reduce([a.path_counts[..., 0] > 0 for _, a, _ in runs])
    rows = [
        f"Mean spatial loss at {span} Hz. Lower is better. "
        f"Common direct visibility for {common.sum()} of {common.size} pairs.",
        f"Count a seat as improved when {candidate} beats {reference} and as a direct win when "
        f"Direct beats both. Δ is {candidate.lower()} minus {reference.lower()} "
        "after dropping one microphone site at a time.",
        "",
        f"| Z (m) | Mics | Order | Direct | {reference} | {candidate} | Improved | Min Δ | Max Δ | Direct wins |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def predicted(response: EarlyBandResponse, order: int, omit: str | None = None) -> Complex:
        weights = response.by_order[..., : order + 1, :]
        if omit is not None:
            weights = weights - response.surface_by_order[omit][..., : order + 1, :]
        return spectrum_10hz(weights.sum(axis=2), response.sample_rate_hz)[..., bins]

    tags = runs[0][1].surface_by_order.keys()
    if any(r.surface_by_order.keys() != tags for _, a, b in runs for r in (a, b)):
        raise ValueError("expected matching pressure tags for all profiles and placements")
    omissions = []
    fields = []
    for z, a, b in runs:
        if not np.array_equal(a.path_counts, b.path_counts) or not np.array_equal(
            a.by_order[..., 0, :], b.by_order[..., 0, :]
        ):
            raise ValueError("expected identical path counts and direct sound for both profiles")
        direct = predicted(a, 0)
        if polarity:
            fields.append((z, "Direct", direct))
        for order in (2, 3):
            original, trim = predicted(a, order), predicted(b, order)
            if polarity:
                fields.append((z, f"{reference} ≤{order}", original))
                fields.append((z, f"{candidate} ≤{order}", trim))
            reduced = {tag: (predicted(a, order, tag), predicted(b, order, tag)) for tag in tags}
            for label, mask in (("Common", common), ("All", np.ones_like(common))):
                scores, deltas = _scores(measured, direct, original, trim, mask, reduced)
                row = f"{z:.2f} | {label} | {order}"
                rows.append(f"| {row} | {scores} |")
                for tag, delta in deltas.items():
                    omissions.append(f"| {tag} | {row} | {delta} |")
    if omissions:
        rows.extend(
            [
                "",
                "Omit one material at a time with released signs. Δ is mean loss without its "
                "paths minus full loss. Negative values favor omission. Direct wins count seats "
                "where Direct beats both reduced predictions.",
                "",
                f"| Omitted | Z (m) | Mics | Order | Δ {reference} | Δ {candidate} | Direct wins |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
                *omissions,
            ]
        )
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
    omit_surfaces: tuple[str, ...] = (),
    design_band_hz: tuple[int, int] = DESIGN,
    polarity: bool = False,
) -> str:
    bins = _bins(design_band_hz)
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
            experiments.append(
                experiment(
                    mouths,
                    mpv=scene,
                    max_order=3,
                    design_band_hz=design_band_hz,
                    surface_pressure_tags=omit_surfaces,
                )
            )
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
    original, trim = experiments
    measured = spectrum_10hz(original.raw, SAMPLE_RATE_HZ)[..., bins]
    runs = []
    for (shift, _, a), (other, _, b) in zip(original.runs, trim.runs, strict=True):
        if not np.array_equal(shift, other):
            raise ValueError("expected matching MPV placements")
        runs.append((shift[2], a, b))
    scores = summarize(
        measured, runs, labels=labels, polarity=polarity, design_band_hz=design_band_hz
    )
    if design_band_hz != DESIGN:
        low, high = design_band_hz
        unit = "bin" if bins.size == 1 else "bins"
        scores = (
            f"Design band {low}–{high} Hz. Scored {bins.size} {unit} at 10 Hz spacing.\n" + scores
        )
    if paths is None:
        return scores
    return "\n".join(inputs) + "\n\n" + _coverage(*profiles, runs) + "\n\n" + scores
