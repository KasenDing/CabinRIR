"""Compare four-path pressure ratios without estimating endpoint gains."""

from itertools import combinations, product

import numpy as np
from _field_prediction import direct_field, native_spectra
from _mode_prediction import FREQUENCIES_HZ, SAMPLES, _check
from check_measured_peaks import SITES

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ

CROSS_HZ = np.r_[FREQUENCIES_HZ, 293:314]
# Eight mouths and eight sites. Keep distinct microphones within a site together.
PAIRS = np.array(list(combinations(range(8), 2)))


def _products(field: np.ndarray, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vector of the two diagonal products, including the case of one zero."""
    s, t = PAIRS.T[:, :, None]
    a = field[s, i] * field[t, j]
    b = field[s, j] * field[t, i]
    scale = np.hypot(abs(a), abs(b))
    if np.any(scale == 0):
        raise ValueError("undefined cross ratio: both path products vanish")
    return a / scale, b / scale


def cross_errors(model: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Mean chordal distance per mouth pair and site pair, in combination order."""
    for field in (model, observed):
        _check(field, (8, 14, len(FREQUENCIES_HZ)), "cfiu")
    errors = np.empty((len(PAIRS), len(PAIRS)))
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
            x, y = (field.astype(np.complex128, copy=False) for field in (model, observed))
            for k, (left, right) in enumerate(combinations(SITES, 2)):
                i, j = np.array(list(product(left, right))).T
                a, b = _products(x, i, j)
                c, d = _products(y, i, j)
                # Compare [a:b] with [c:d] without dividing by an individual path.
                errors[:, k] = abs(a * d - b * c).mean(axis=(1, 2))
    except FloatingPointError as exc:
        raise ValueError("cross ratio outside numerical range") from exc
    return errors


def _range(delta: np.ndarray) -> str:
    """Omit all rows using one endpoint, in turn."""
    values = [delta[np.all(PAIRS != k, axis=1)].mean() for k in range(8)]
    return f"{min(values):+.5f} to {max(values):+.5f}"


def cross_report(
    points: np.ndarray,
    measured: np.ndarray,
    waves: dict[str, tuple[np.ndarray, float]],
    *,
    box: np.ndarray | None = None,
) -> str:
    """Compare both bands on the original clocks, without any polarity correction."""
    _check(measured, (8, 14, SAMPLES))
    direct = direct_field(points, CROSS_HZ)
    rows = [
        "Cross ratios. Lower is better. Cell counts compare 28 mouth pairs × 28 site pairs.",
        "Ranges give Direct minus model after omitting one mouth or one site at a time.",
        "",
        "| Hz | ms | Model | Mean | Cells below Direct | Omit mouth | Omit site |",
        "| --- | ---: | --- | ---: | ---: | --- | --- |",
    ]
    for ms in (85, 60):
        y = native_spectra(measured, 1 / SAMPLE_RATE_HZ, ms, CROSS_HZ)
        fields = {"Uniform": np.ones_like(direct), "Direct": direct}
        if box is not None:
            _check(box, direct.shape, "cfiu")
            fields["Box"] = box
        for name, (x, dt) in waves.items():
            fields[name] = native_spectra(x, dt, ms, CROSS_HZ)
        for band in np.split(np.arange(len(CROSS_HZ)), 2):
            hz = f"{CROSS_HZ[band[0]]}–{CROSS_HZ[band[-1]]}"
            scores = {name: cross_errors(x[..., band], y[..., band]) for name, x in fields.items()}
            for name, errors in scores.items():
                delta = scores["Direct"] - errors
                rows.append(
                    f"| {hz} | {ms} | {name} | {errors.mean():.5f} | "
                    f"{(delta > 0).sum()}/{delta.size} | {_range(delta)} | {_range(delta.T)} |"
                )
    return "\n".join(rows)
