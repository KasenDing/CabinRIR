"""Measure how each group of first reflections affects known-position MPV steering."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
from _steering.weights import (
    FREQUENCIES,
    Complex,
    Real,
    gains_db,
    improvements,
    spectrum,
    unit_weights,
)
from download_mcvampire import ARCHIVE, CREDIT, verify_archive

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, SAMPLE_RATE_HZ, iter_responses

TURNED = np.asarray(MOUTH_ANGLES_DEG) != 0
FORWARD = MOUTH_ANGLES_DEG.index(0)


def turned_weights(steering: Complex) -> Complex:
    selected = steering[:, TURNED]
    return unit_weights(selected.reshape(-1, *selected.shape[2:])).reshape(selected.shape)


def powers(steering: Complex, measured: Complex) -> tuple[Real, Real]:
    """Score each turned target once, then its beam on each forward interferer."""
    if (
        measured.shape != steering.shape
        or measured.ndim != 4
        or len(measured) < 2
        or measured.shape[1] != len(TURNED)
        or not measured.size
        or not np.isfinite(steering).all()
        or not np.isfinite(measured).all()
    ):
        raise ValueError("expected matching finite [seat, yaw, microphone, frequency] arrays")
    weights = turned_weights(steering)
    signal = gains_db(weights, measured[:, TURNED])
    target, other = np.where(~np.eye(len(steering), dtype=bool))
    noise = gains_db(weights[target], measured[other, FORWARD, None])
    return signal, noise


def changes(candidate: Complex, reference: Complex, measured: Complex) -> tuple[Real, Real, Real]:
    """Subtract dB gains within the same task. Preserve ordered seat pairs."""
    a, b = powers(candidate, measured)
    x, y = powers(reference, measured)
    signal = a - x
    interference = b - y
    return signal, interference, np.repeat(signal, len(signal) - 1, axis=0) - interference


def fields(archive: ZipFile) -> tuple[Complex, dict[str, Complex], Complex]:
    """Accumulate point pressures by the tag of the single reflection, in path order."""
    from _arrivals.early import _translation, ordered_mouths, seated_mpv

    from cabinrir.geometry import DeviceSpec
    from cabinrir.materials import Air
    from cabinrir.rendering import DirectPath
    from cabinrir.rendering.early import _evaluate_pair
    from cabinrir.solvers._cavity import verify_points
    from cabinrir.solvers.pffdtd_adapter import C0

    mpv = seated_mpv(Air(c0=C0))
    mouths = ordered_mouths(iter_responses(archive))
    shift = _translation(mpv.spec, mouths) - [0, 0, 0.06]
    sources, microphones = verify_points(
        mpv.shell,
        mpv.spec,
        np.stack([r.source_m for r in mouths]) + shift,
        mouths[0].microphones_m + shift,
        C0,
    )
    measured = spectrum(np.stack([r.rirs for r in mouths]), SAMPLE_RATE_HZ)
    direct = np.zeros_like(measured)
    by_tag: dict[str, Complex] = {}
    f = FREQUENCIES.astype(float)

    def devices(points: Real) -> list[DeviceSpec]:
        return [DeviceSpec(position_m=tuple(x.tolist()), orientation_deg=(0, 0, 0)) for x in points]

    receivers = devices(microphones)
    for i, s in enumerate(devices(sources)):
        for j, m in enumerate(receivers):
            pair = DirectPath(s, m, c0=C0)
            response = _evaluate_pair(mpv.shell, pair, mpv.profile, mpv.air, 1, f)
            for path in response.paths:
                if path.reflection is None:
                    direct[i, j] += path.transfer
                else:
                    tag = path.reflection.tag
                    if tag not in by_tag:
                        by_tag[tag] = np.zeros_like(direct)
                    by_tag[tag][i, j] += path.transfer

    def shaped(x: Complex) -> Complex:
        return x.reshape(-1, len(TURNED), *x.shape[1:])

    return shaped(direct), {tag: shaped(x) for tag, x in by_tag.items()}, shaped(measured)


def compare(direct: Complex, by_tag: dict[str, Complex], measured: Complex) -> str:
    """Keep the same direct visibility and all other pressure contributions."""
    if not by_tag or any(x.shape != direct.shape for x in by_tag.values()):
        raise ValueError("expected one full pressure array per surface group")
    full = sum(by_tag.values(), direct)
    rows = [
        "| Omitted | Exposed | Target dB | Up | Interferer dB | Down | ΔSIR dB |"
        " Better | Worse | Matched target dB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["All reflections", *sorted(by_tag)]:
        removed = by_tag.get(name)
        keep = direct if removed is None else full - removed
        exposed = np.any((full != keep)[:, TURNED], axis=(-2, -1)).sum()
        target, noise, sir = changes(keep, full, measured)
        # When the full steering vector is itself the observation, Cauchy–Schwarz
        # gives the maximum target output at the unmodified unit-norm weights.
        aligned = gains_db(turned_weights(keep), full[:, TURNED]) - 10 * np.log10(full.shape[2])
        if np.max(aligned) > 1e-10:
            raise ValueError("omission improved a perfectly matched target")
        rows.append(
            f"| {name} | {exposed} | {np.median(target):+.3f} | {improvements(target)} "
            f"| {np.median(noise):+.3f} | {improvements(-noise)} | {np.median(sir):+.3f} "
            f"| {improvements(sir)} | {improvements(-sir)} | {np.median(aligned):+.3f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    args = parser.parse_args()
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = compare(*fields(archive))
    except (OSError, BadZipFile, ValueError) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    print("Translated points and scored first reflections on measured mouth sweeps.\n")
    print(report)


if __name__ == "__main__":
    main()
