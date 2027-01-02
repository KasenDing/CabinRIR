"""Compare signed microphone responses without a propagation model or timing correction."""

import argparse
import sys
from hashlib import md5
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from scipy.io import wavfile

from cabinrir._arrays import finite_numbers
from cabinrir.calibration.mcvampire import (
    DRIVING_SPEEDS_KPH,
    MOUTH_ANGLES_DEG,
    SAMPLE_RATE_HZ,
    iter_responses,
    read_driving_noise,
)


def _unit(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("expected positive finite channel and reference energy")
    return x / norms


def onset_cosines(records: np.ndarray, threshold: float, length: int) -> np.ndarray:
    """Compare each signed onset to the sum of the other thirteen unit snippets."""
    x = finite_numbers(records, "sweeps")
    if x.ndim != 3 or not x.size or x.shape[1] != 14:
        raise ValueError("expected sweeps × 14 microphones × samples")
    if threshold not in (0.1, 0.2) or type(length) is not int or length not in (6, 12, 24):
        raise ValueError("expected a 10% or 20% onset and 6, 12 or 24 samples")
    magnitude = np.abs(x)
    start = np.argmax(magnitude >= threshold * magnitude.max(axis=-1, keepdims=True), axis=-1)
    if np.any(start + length > x.shape[-1]):
        raise ValueError("incomplete onset snippet")
    snippets = _unit(np.take_along_axis(x, start[..., None] + np.arange(length), axis=-1))
    other = _unit(snippets.sum(axis=1, keepdims=True) - snippets)
    return np.sum(snippets * other, axis=-1)


def noise_cosines(samples: np.ndarray) -> np.ndarray:
    """Median real spectral inner product with the other channels, 20–39 Hz."""
    x = finite_numbers(samples, "noise")
    if x.ndim != 2 or x.shape[0] != 14 or not x.size or x.shape[1] % SAMPLE_RATE_HZ:
        raise ValueError("expected 14 channels with complete seconds of noise")
    blocks = x.reshape(14, -1, SAMPLE_RATE_HZ)
    spectra = np.fft.rfft(blocks * np.hanning(SAMPLE_RATE_HZ))
    vectors = _unit(spectra[..., 20:40].reshape(14, -1))
    scores = (vectors @ vectors.conj().T).real
    return np.median(scores[~np.eye(14, dtype=bool)].reshape(14, 13), axis=1)


def anechoic(path: Path) -> np.ndarray:
    """Read only the 88 HATS sweeps from the optional companion release."""
    # Published size and transfer checksum at https://zenodo.org/api/records/12818781/files
    if path.stat().st_size != 13_141_201:
        raise ValueError("unexpected Anechoic McVAMPIRE V1.0 ZIP size")
    data = path.read_bytes()
    if md5(data, usedforsecurity=False).hexdigest() != "96ce5ab7b254c2d4fd01406db1dcf58c":
        raise ValueError("unexpected Anechoic McVAMPIRE V1.0 checksum")
    records = []
    with ZipFile(BytesIO(data)) as archive:
        for seat in range(1, 9):
            for angle in MOUTH_ANGLES_DEG:
                member = f"ir/ir_hats_pos{seat}_{angle}.wav"
                rate, pcm = wavfile.read(BytesIO(archive.read(member)))
                if rate != SAMPLE_RATE_HZ or pcm.shape != (600, 14) or pcm.dtype != np.int32:
                    raise ValueError(f"unexpected HATS recording format for {member}")
                records.append(pcm.T)
    return np.stack(records)


def report(archive: ZipFile, companion: Path | None = None) -> str:
    """Keep forward targets separate from the two other source groups and noise."""
    records = list(iter_responses(archive))
    groups = {
        "Turned": np.stack([r.rirs for r in records if r.mouth_angle_deg not in (0, None)]),
        "Built-in": np.stack([r.rirs for r in records if r.mouth_angle_deg is None]),
        "Forward": np.stack([r.rirs for r in records if r.mouth_angle_deg == 0]),
    }
    rows = [f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}"]
    if companion is not None:
        groups["Anechoic HATS"] = anechoic(companion)
        rows.append(
            "Anechoic McVAMPIRE V1.0 by Kaspar Müller and Tobias Wolff (Cerence GmbH), "
            "Zenodo (2024), https://doi.org/10.5281/zenodo.12818781, CC BY 4.0"
        )
    rows += [
        "https://creativecommons.org/licenses/by/4.0/",
        "Negative onset counts and median cosines per microphone. No channel changes.",
        "",
        "| Group | Onset | Samples | M13 negative | Other max | M13 median | Other min |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, sweeps in groups.items():
        for threshold in (0.1, 0.2):
            for length in (6, 12, 24):
                scores = onset_cosines(sweeps, threshold, length)
                other = np.delete(scores, 12, axis=1)
                rows.append(
                    f"| {label} | {threshold:.0%} | {length} | {(scores[:, 12] < 0).sum()}"
                    f"/{len(scores)} | {(other < 0).sum(axis=0).max()}/{len(scores)} "
                    f"| {np.median(scores[:, 12]):+.5f} | {np.median(other, axis=0).min():+.5f} |"
                )
    rows += [
        "",
        "Median pairwise noise cosine at 20–39 Hz.",
        "",
        "| km/h | M13 | Other min | Other negative |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for speed in DRIVING_SPEEDS_KPH:
        values = noise_cosines(read_driving_noise(archive, speed))
        other = np.delete(values, 12)
        rows.append(
            f"| {speed} | {values[12]:+.5f} | {other.min():+.5f} | {(other < 0).sum()}/13 |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument("--anechoic", type=Path, metavar="ZIP", help="optional Anechoic V1.0 ZIP")
    args = parser.parse_args()
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            print(report(archive, args.anechoic))
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
