"""Check LS5 and LS6 transfer functions after converting McVAMPIRE impulse weights."""

import argparse
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from download_mcvampire import ARCHIVE, CREDIT, verify_archive
from numpy.typing import ArrayLike, NDArray
from scipy.signal import resample_poly

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, iter_responses
from cabinrir.solvers._arrays import finite_numbers


def resample_taps(rirs: ArrayLike, rate: int) -> NDArray[np.float64]:
    """Convert 85 ms of 24 kHz FIR weights along the last axis, keeping sample zero."""
    if type(rate) is not int or rate not in (16_000, 48_000):
        raise ValueError("output rate must be 16000 or 48000 Hz")
    raw = finite_numbers(rirs, "measured taps")
    if not raw.size or raw.shape[-1:] != (2040,):
        raise ValueError("expected 2040 measured taps per path")
    # FIR weights include the sampling interval. Replace dt_in with dt_out.
    with np.errstate(over="ignore", invalid="ignore"):
        result = resample_poly(raw, rate, SAMPLE_RATE_HZ, axis=-1) * (SAMPLE_RATE_HZ / rate)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite resampled taps")
    return result


def _band(taps: NDArray[np.float64], rate: int) -> NDArray[np.complex128]:
    # Zero-pad to 100 ms for common 10 Hz bins from 400 through 6000 Hz.
    return np.fft.rfft(taps, n=rate // 10)[..., 40:601]


def compare(archive: ZipFile) -> str:
    """Compare digital transfer functions on all 28 paths before band filtering."""
    speakers = [
        r for r in iter_responses(archive) if r.member in ("ir/ir_ls5.wav", "ir/ir_ls6.wav")
    ]
    if [r.member for r in speakers] != ["ir/ir_ls5.wav", "ir/ir_ls6.wav"]:
        raise ValueError("expected LS5 and LS6 in order")
    raw = np.stack([r.rirs for r in speakers])
    reference = _band(raw, SAMPLE_RATE_HZ)
    norm = np.linalg.norm(reference, axis=-1)
    if norm.shape != (2, 14) or not np.all(norm > 0):
        raise ValueError("expected 28 non-silent LS5 and LS6 paths")
    rows = [
        "| Rate (Hz) | Median audio change (dB) | Median tap change (dB) | Max relative L2 | Path |",
        "| ---: | ---: | ---: | ---: | --- |",
    ]
    for rate in (16_000, 48_000):
        audio = _band(resample_poly(raw, rate, SAMPLE_RATE_HZ, axis=-1), rate)
        taps = _band(resample_taps(raw, rate), rate)
        changes = [
            np.median(20 * np.log10(np.linalg.norm(y, axis=-1) / norm)) for y in (audio, taps)
        ]
        errors = np.linalg.norm(taps - reference, axis=-1) / norm
        s, m = np.unravel_index(errors.argmax(), errors.shape)
        rows.append(
            f"| {rate} | {changes[0]:+.6f} | {changes[1]:+.6f} | {errors[s, m]:.8f} | LS{s + 5}/M{m + 1} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    args = parser.parse_args(argv)
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = compare(archive)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print("Resampled 28 measured paths and compared complex transfer over 400–6000 Hz.\n")
    print(report)


if __name__ == "__main__":
    main()
