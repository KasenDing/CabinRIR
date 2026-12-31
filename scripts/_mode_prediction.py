"""Predict complex pressure at a withheld microphone site from the seven others."""

import numpy as np

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ

SITES = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12,), (13,))
WEIGHTS = np.array([1 / np.sqrt(len(site)) for site in SITES for _ in site])
FREQUENCIES_HZ = np.arange(140, 161)
CROSS_HZ = np.r_[FREQUENCIES_HZ, 293:314]
SAMPLES = 2040


def _check(x: np.ndarray, shape: tuple[int | None, ...], kinds: str = "fiu") -> None:
    if (
        not isinstance(x, np.ndarray)
        or np.ma.isMaskedArray(x)
        or x.dtype.kind not in kinds
        or not x.size
        or x.ndim != len(shape)
        or any(n is not None and n != m for n, m in zip(shape, x.shape))
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"expected finite array of shape {shape} and dtype kind in {kinds}")


def spectra(
    records: np.ndarray, duration_ms: int, frequencies_hz: np.ndarray = FREQUENCIES_HZ
) -> np.ndarray:
    """Evaluate the rectangular window at the original clock and time origin."""
    _check(records, (None, 14, SAMPLES))
    _check(frequencies_hz, (None,))
    if np.any(frequencies_hz <= 0) or np.any(frequencies_hz >= SAMPLE_RATE_HZ / 2):
        raise ValueError("expected positive frequencies below Nyquist")
    if type(duration_ms) is not int or duration_ms not in (85, 60):
        raise ValueError("expected a duration of 85 or 60 ms")
    n = SAMPLE_RATE_HZ * duration_ms // 1000
    phase = np.outer(np.arange(n) / SAMPLE_RATE_HZ, frequencies_hz)
    return records[..., :n] @ np.exp(-2j * np.pi * phase)


def _weighted(spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _check(spectra, (None, 14, None), "cfiu")
    y = WEIGHTS[None, :, None] * spectra
    norms = np.linalg.norm(y, axis=(1, 2))
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("each sweep needs finite positive in-band energy")
    return y, norms


def learn_basis(training: np.ndarray) -> np.ndarray:
    """Learn three real spatial patterns using all sites of the other source family."""
    y, norms = _weighted(training)
    x = (y / norms[:, None, None]).transpose(1, 0, 2).reshape(14, -1)
    data = np.column_stack((x.real, x.imag))
    u, s, _ = np.linalg.svd(data, full_matrices=False)
    tol = s[0] * max(data.shape) * np.finfo(float).eps
    if len(s) < 3 or s[2] <= tol:
        raise ValueError("training spectra need rank at least three")
    if len(s) > 3 and s[2] - s[3] <= tol:
        raise ValueError("ambiguous training subspace at rank three")
    return u[:, :3] / WEIGHTS[:, None]


def site_errors(basis: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    """Fit each sweep and frequency separately. Pool all held-out sites per sweep."""
    _check(basis, (14, None))
    a = WEIGHTS[:, None] * basis
    y, norms = _weighted(spectra)
    prediction = np.empty_like(y)
    for site in SITES:
        held = list(site)
        train = np.setdiff1d(np.arange(14), held)
        rhs = y[:, train].transpose(1, 0, 2).reshape(len(train), -1)
        coefficients, _, rank, _ = np.linalg.lstsq(a[train], rhs, rcond=None)
        if rank != a.shape[1]:
            raise ValueError("rank-deficient basis after withholding a site")
        p = (a[held] @ coefficients).reshape(len(held), len(y), -1)
        prediction[:, held] = p.transpose(1, 0, 2)
    errors = np.linalg.norm(prediction - y, axis=(1, 2)) / norms
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite prediction error")
    return errors


def synthetic(hz: np.ndarray, sources: np.ndarray, receivers: np.ndarray) -> np.ndarray:
    """Combine three damped oscillator impulse derivatives with signed modal coupling."""
    _check(hz, (3,))
    _check(sources, (8, 3))
    _check(receivers, (14, 3))
    decay = np.log(1000) / np.array([0.120, 0.150, 0.180])  # Assumed T60 in seconds
    angular = 2 * np.pi * hz.astype(float)
    if not np.all(np.diff(np.r_[hz, SAMPLE_RATE_HZ / 2]) > 0) or np.any(angular <= decay):
        raise ValueError("expected increasing underdamped frequencies below Nyquist")
    omega = np.sqrt(angular**2 - decay**2)
    t = np.arange(SAMPLES) / SAMPLE_RATE_HZ
    phase = np.outer(omega, t)
    impulse = np.exp(-np.outer(decay, t)) * (
        np.cos(phase) - (decay / omega)[:, None] * np.sin(phase)
    )
    return np.einsum("sk,rk,kt->srt", sources, receivers, impulse)


def prediction_report(
    hz: np.ndarray,
    sources: np.ndarray,
    receivers: np.ndarray,
    mouths: np.ndarray,
    speakers: np.ndarray,
) -> str:
    """Compare both transfer directions between source families and two synthetic controls."""
    _check(mouths, (8, 14, SAMPLES))
    _check(speakers, (6, 14, SAMPLES))
    control = synthetic(hz, sources, receivers)
    rows = [
        "Leave one site out at 140–160 Hz. Predicting zero gives relative error 1.",
        "",
        "| Window (ms) | Target | Basis | Mean relative ℓ₂ | Errors < 1 |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    uniform = np.ones((14, 1))
    for ms in (85, 60):
        mouth, speaker, test = (spectra(x, ms) for x in (mouths, speakers, control))
        for target, y, label, basis in (
            ("Mouth 0°", mouth, "Uniform", uniform),
            ("Mouth 0°", mouth, "MPV 7–9", receivers),
            ("Mouth 0°", mouth, "Built-in", learn_basis(speaker)),
            ("Built-in", speaker, "Uniform", uniform),
            ("Built-in", speaker, "MPV 7–9", receivers),
            ("Built-in", speaker, "Mouth 0°", learn_basis(mouth)),
            ("Synthetic 7–9", test, "MPV 7–9", receivers),
            ("Synthetic 7–9", test, "MPV 7–8", receivers[:, :2]),
        ):
            e = site_errors(basis, y)
            rows.append(
                f"| {ms} | {target} | {label} | {e.mean():.6g} | {(e < 1).sum()}/{len(e)} |"
            )
    return "\n".join(rows)
