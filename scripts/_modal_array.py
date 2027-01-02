"""Compare finite-record tones and spatial sampling of rigid MPV modes 7–9."""

from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from _mode_shapes import ModeFields
from archive.check_measured_peaks import SITES
from download_mcvampire import CREDIT, verify_archive

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, iter_responses


def _weighted(receivers: np.ndarray, omit: tuple[int, ...] = ()) -> np.ndarray:
    """Give each retained site equal total squared weight, preserving microphone signs."""
    return np.vstack(
        [
            receivers[list(site)] / np.sqrt((len(SITES) - len(omit)) * len(site))
            for i, site in enumerate(SITES, 1)
            if i not in omit
        ]
    )


def report(
    frequencies_hz: np.ndarray, sources: np.ndarray, receivers: np.ndarray, n_samples: int
) -> str:
    """Report temporal and spatial singular values for modes with unit cavity mean square."""
    for x, shape in ((frequencies_hz, (3,)), (sources, (8, 3)), (receivers, (14, 3))):
        if (
            not isinstance(x, np.ndarray)
            or np.ma.isMaskedArray(x)
            or x.shape != shape
            or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"expected finite real samples of shape {shape}")
    if not np.all(np.diff(np.r_[0.0, frequencies_hz, SAMPLE_RATE_HZ / 2]) > 0):
        raise ValueError("expected increasing positive frequencies below Nyquist")
    if type(n_samples) is not int or n_samples < 3:
        raise ValueError("expected at least three samples")

    sources = sources.astype(float, copy=False)
    time = np.arange(n_samples) / SAMPLE_RATE_HZ
    tones = np.exp(2j * np.pi * np.outer(time, frequencies_hz)) / np.sqrt(n_samples)
    array = _weighted(receivers)
    source_rms = np.linalg.norm(sources, axis=0) / np.sqrt(len(sources))
    receiver_rms = np.linalg.norm(array, axis=0)
    rows = [
        "| Mode | Hz | Source RMS | Receiver RMS | Weakest seat | Min abs source |",
        "| ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for k, f in enumerate(frequencies_hz):
        seat = np.argmin(abs(sources[:, k]))
        rows.append(
            f"| {7 + k} | {f:.5f} | {source_rms[k]:.5f} | {receiver_rms[k]:.5f} "
            f"| S{seat + 1} | {abs(sources[seat, k]):.5f} |"
        )

    rows += [
        "",
        f"{n_samples} samples at {SAMPLE_RATE_HZ} Hz. Each retained site has equal weight.",
        "",
        "| Modes | Tone σmin | Tone σmax | Array σmin | Array σmax | "
        "Worst sites removed | Remaining σmin | Without sites 1, 2 σmin |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for width in (2, 3):
        t = np.linalg.svd(tones[:, :width], compute_uv=False)
        r = np.linalg.svd(array[:, :width], compute_uv=False)
        remaining = {
            pair: np.linalg.svd(_weighted(receivers[:, :width], pair), compute_uv=False)[-1]
            for pair in combinations(range(1, len(SITES) + 1), 2)
        }
        minimum, worst = min((value, pair) for pair, value in remaining.items())
        rows.append(
            f"| 7–{6 + width} | {t[-1]:.5f} | {t[0]:.5f} | {r[-1]:.5f} | {r[0]:.5f} "
            f"| {worst[0]}, {worst[1]} | {minimum:.5f} | {remaining[1, 2]:.5f} |"
        )
    return "\n".join(rows)


def load_layout(archive: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Use the eight measured forward point sources, in seat order, relative to M1."""
    verify_archive(archive)
    with ZipFile(archive) as data:
        records = [r for r in iter_responses(data) if r.mouth_angle_deg in (None, 0)]
    mouths = [r for r in records if r.mouth_angle_deg == 0]
    speakers = [r for r in records if r.mouth_angle_deg is None]
    mics = mouths[0].microphones_m
    points = np.vstack([*(r.source_m for r in mouths), mics])
    return (
        points,
        np.stack([r.rirs for r in mouths]),
        np.stack([r.rirs for r in speakers]),
        f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}",
    )


def sampling_report(
    ppw: int,
    modes: ModeFields,
    hz: np.ndarray,
    points: np.ndarray,
    n_samples: int,
    *,
    measurements: tuple[np.ndarray, np.ndarray] | None = None,
) -> str:
    """Show missing stencils at every height. Score only the complete 1.21 m layout."""
    labels = [f"S{i + 1}" for i in range(8)] + [f"M{i + 1}" for i in range(14)]
    if points.shape != (len(labels), 3):
        raise ValueError("expected eight sources followed by fourteen microphones")
    rows = [f"### Seated MPV at {ppw} PPW", ""]
    for z in (1.27, 1.24, 1.21):
        # Same rigid translations as the measured early-window experiment.
        values = modes.sample(points + [0.635, -0.420, z])
        missing = [labels[i] for i in np.flatnonzero(~np.isfinite(values).all(axis=1))]
        rows.append(f"- M1 at {z:.2f} m, unsupported points {', '.join(missing) or 'none'}")
        if z == 1.21 and not missing:
            rows.extend(["", report(hz, values[:8], values[8:], n_samples)])
            if measurements is not None:
                from _mode_prediction import prediction_report

                rows.extend(["", prediction_report(hz, values[:8], values[8:], *measurements)])
    return "\n".join(rows)
