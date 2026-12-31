"""Predict held-out sites with a separate complex field for each mouth and frequency."""

import numpy as np
from _mode_prediction import FREQUENCIES_HZ, SAMPLES, SITES, WEIGHTS, _check, _weighted, spectra

from cabinrir.solvers._pffdtd_cpu import C0


def site_errors(model: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Fit a complex scalar on seven sites and score the omitted site, once per fold."""
    shape = (8, 14, len(FREQUENCIES_HZ))
    _check(model, shape, "cfiu")
    _check(observed, shape, "cfiu")
    x = WEIGHTS[None, :, None] * model
    y, norms = _weighted(observed)
    prediction = np.empty(shape, dtype=complex)
    for site in SITES:
        train = np.setdiff1d(np.arange(14), site)
        a = x[:, train]
        energy = (abs(a) ** 2).sum(axis=1)
        if not np.all(np.isfinite(energy) & (energy > 0)):
            raise ValueError("each retained field needs positive energy at every frequency")
        gain = (a.conj() * y[:, train]).sum(axis=1) / energy
        prediction[:, site] = x[:, site] * gain[:, None]
    errors = np.linalg.norm(prediction - y, axis=(1, 2)) / norms
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite prediction error")
    return errors


def native_spectra(
    records: np.ndarray,
    dt: float,
    duration_ms: int,
    frequencies_hz: np.ndarray = FREQUENCIES_HZ,
) -> np.ndarray:
    """Apply the same rectangular window to wave responses on their own clock."""
    _check(records, (8, 14, None))
    _check(frequencies_hz, (None,))
    if type(duration_ms) is not int or duration_ms not in (85, 60):
        raise ValueError("expected a duration of 85 or 60 ms")
    if (
        not isinstance(dt, (float, np.floating))
        or np.any(frequencies_hz <= 0)
        or not 0 < dt < 0.5 / frequencies_hz.max()
    ):
        raise ValueError("expected a native clock covering the analysis band")
    # Exclude the stop tick even if its timestamp rounds down by one ulp.
    stop = np.nextafter(duration_ms / 1000, 0.0)
    if records.shape[-1] * dt < stop:
        raise ValueError("native response does not cover the window")
    t = dt * np.arange(records.shape[-1])
    n = np.searchsorted(t, stop)
    return records[..., :n] @ np.exp(-2j * np.pi * np.outer(t[:n], frequencies_hz))


def polarity_errors(model: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Reverse one measured channel at a time and refit every fold. Return mic × mouth."""
    _check(observed, (8, 14, len(FREQUENCIES_HZ)), "cfiu")
    signs = 1 - 2 * np.eye(14)
    return np.stack([site_errors(model, observed * sign[None, :, None]) for sign in signs])


def direct_field(points: np.ndarray, frequencies_hz: np.ndarray) -> np.ndarray:
    """Spherical spreading from the eight mouths to the fourteen microphones."""
    _check(points, (22, 3))
    return spherical_field(points[:8], points[8:], frequencies_hz)


def spherical_field(
    sources: np.ndarray, microphones: np.ndarray, frequencies_hz: np.ndarray
) -> np.ndarray:
    """Free-field point sources on the measured array, with distances in meters."""
    _check(sources, (None, 3))
    _check(microphones, (14, 3))
    _check(frequencies_hz, (None,))
    offset = sources.astype(float)[:, None] - microphones[None]
    distance = np.linalg.norm(offset, axis=-1)[..., None]
    if not np.all(np.isfinite(distance) & (distance > 0)):
        raise ValueError("expected positive source–microphone distances")
    return np.exp(-2j * np.pi * frequencies_hz * distance / C0) / distance


def report(
    points: np.ndarray,
    measured: np.ndarray,
    waves: dict[str, tuple[np.ndarray, float]],
    *,
    box: np.ndarray | None = None,
    polarity: bool = False,
) -> str:
    """Compare complex and magnitude-only predictors against the same complex measurements."""
    _check(measured, (8, 14, SAMPLES))
    direct = direct_field(points, FREQUENCIES_HZ)
    rows = [
        "Held-out site errors at 140–160 Hz. Magnitude-only models still predict complex pressure.",
        "",
        "| ms | Model | Mean | Below 1 | Below direct | "
        + " | ".join(f"S{i}" for i in range(1, 9))
        + " |",
        "| ---: | --- |" + " ---: |" * 11,
    ]
    controls = [
        "",
        "Single-channel polarity sensitivity. Keep the modeled fields fixed.",
        "M13 is a diagnostic sign reversal. Other min/max bound the 13 other reversal means.",
        "Without M13 drops that site from both fit and score. Compare models within each column.",
        "",
        "| ms | Model | Original | M13 | Without M13 | Other min | Other max | Below reversed Direct | "
        + " | ".join(f"S{i} (M13)" for i in range(1, 9))
        + " |",
        "| ---: | --- |" + " ---: |" * 14,
    ]
    for ms in (85, 60):
        y = spectra(measured, ms)
        reference = site_errors(direct, y)
        scores = [
            ("Uniform", site_errors(np.ones_like(direct), y)),
            ("Direct", reference),
            ("Direct magnitude only", site_errors(abs(direct), y)),
        ]
        fields = {name: native_spectra(x, dt, ms) for name, (x, dt) in waves.items()}
        if box is not None:
            fields["Box"] = box
        for name, field in fields.items():
            scores.append((name, site_errors(field, y)))
            scores.append((f"{name} magnitude only", site_errors(abs(field), y)))
        for label, error in scores:
            seats = " | ".join(f"{e:.5f}" for e in error)
            rows.append(
                f"| {ms} | {label} | {error.mean():.5f} | {(error < 1).sum()}/8 "
                f"| {(error < reference).sum()}/8 | {seats} |"
            )
        if polarity:
            original = dict(scores)
            models = {"Direct": direct, **fields}
            reversals = {name: polarity_errors(x, y) for name, x in models.items()}
            flipped_direct = reversals["Direct"][12]
            # M13 is a singleton. Zero weight on both sides also zeroes its held-out residual.
            keep = (np.arange(14) != 12)[None, :, None]
            for label, errors in reversals.items():
                m13 = errors[12]
                without = site_errors(models[label] * keep, y * keep)
                others = np.delete(errors, 12, axis=0).mean(axis=1)
                seats = " | ".join(f"{e:.5f}" for e in m13)
                controls.append(
                    f"| {ms} | {label} | {original[label].mean():.5f} | {m13.mean():.5f} "
                    f"| {without.mean():.5f} | {others.min():.5f} | {others.max():.5f} "
                    f"| {(m13 < flipped_direct).sum()}/8 | {seats} |"
                )
    if polarity:
        rows.extend(controls)
    return "\n".join(rows)
