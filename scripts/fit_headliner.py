"""Fit one effective Miki layer on odd MPV seats and evaluate the even seats."""

import argparse
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from compare_beamforming import FREQUENCIES, Complex, Real, spectrum
from compare_measured_early import DROPS_M, SeatedMPV, _translation, seated_mpv
from download_mcvampire import ARCHIVE, CREDIT, verify_archive

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ, MeasuredResponse, iter_responses
from cabinrir.calibration.spatial import fit_candidate, spatial_loss
from cabinrir.geometry import DeviceSpec
from cabinrir.materials import MikiModel
from cabinrir.rendering import early_response
from cabinrir.rendering.direct import _transfer

BAND = FREQUENCIES >= 800
HZ = FREQUENCIES[BAND]
# Original first for exact ties. The other thicknesses are sensitivity trials only.
THICKNESS_M = np.r_[0.01427, np.arange(13, 26) / 1000]
TRAIN = np.arange(0, 8, 2)
TEST = TRAIN + 1


def _point(xyz: Real) -> DeviceSpec:
    return DeviceSpec(position_m=tuple(xyz.tolist()), orientation_deg=(0, 0, 0))


def transfers(mpv: SeatedMPV, sources: Real, mics: Real) -> tuple[Complex, Complex]:
    """Return [trial, seat, mic, frequency] pressures and visible direct sound alone."""
    roof = mpv.profile.surfaces["headliner"]
    if roof.model != MikiModel(14989, THICKNESS_M[0]):
        raise ValueError("expected the original 14.27 mm Miki headliner")
    layers = [
        replace(roof, model=replace(roof.model, thickness=float(h)), model_source="trial")
        for h in THICKNESS_M
    ]
    direct = np.zeros((len(sources), len(mics), len(HZ)), dtype=complex)
    trials = np.zeros((len(layers), *direct.shape), dtype=complex)
    for i, source in enumerate(sources):
        for j, mic in enumerate(mics):
            response = early_response(
                mpv.shell,
                spec=mpv.spec,
                profile=mpv.profile,
                source=_point(source),
                receiver=_point(mic),
                frequencies_hz=HZ,
                air=mpv.air,
                max_order=2,
            )
            for path in response.paths:
                if not path.reflections:
                    direct[i, j] = path.transfer
                if all(hit.tag != "headliner" for hit in path.reflections):
                    trials[:, i, j] += path.transfer
                    continue
                # Reuse the traced geometry. Rebuild from free propagation so that
                # a zero reflection in the original profile never becomes a divisor.
                pressure = _transfer(HZ, path.distance_m, path.delay_s, 1, 1)
                for hit in path.reflections:
                    materials = (
                        layers if hit.tag == "headliner" else [mpv.profile.surfaces[hit.tag]]
                    )
                    pressure = pressure * np.stack(
                        [
                            material.specular_gain(
                                HZ, incidence_cosine=hit.incidence_cosine, air=mpv.air
                            )
                            for material in materials
                        ]
                    )
                trials[:, i, j] += pressure
    return trials, direct


def summarize(z: float, losses: Real, direct: Real) -> str:
    """Report the fixed split and a training-only leave-one-seat-out check."""
    selected = fit_candidate(losses, training_seats=TRAIN)
    train = losses[:, TRAIN].mean(axis=1)
    folds = [fit_candidate(losses, training_seats=TRAIN[TRAIN != seat]) for seat in TRAIN]
    mm = 1000 * THICKNESS_M
    bound = "upper" if mm[selected] == mm.max() else "lower" if mm[selected] == mm.min() else "no"
    baseline, fitted = losses[0, TEST], losses[selected, TEST]

    def changes(reference: Real) -> str:
        delta = fitted - reference
        return f"{delta.mean():+.6f} (" + ", ".join(f"{d:+.6f}" for d in delta) + ")"

    return "\n".join(
        [
            f"Mic 1 Z {z:.2f} m, selected {mm[selected]:.2f} mm, {bound} bound, "
            f"candidates at minimum {np.count_nonzero(train == train.min())}",
            "Training losses by increasing thickness in mm",
            " ".join(f"{mm[k]:.2f}={train[k]:.6f}" for k in np.argsort(mm)),
            f"Training range {np.ptp(train):.6f}, omitting seats 1, 3, 5, 7 in turn (mm) "
            + ", ".join(f"{mm[k]:.2f}" for k in folds),
            f"Test original {baseline.mean():.6f}, selected {fitted.mean():.6f}, "
            f"direct {direct[TEST].mean():.6f}",
            "Selected minus original " + changes(baseline),
            "Selected minus direct " + changes(direct[TEST]),
        ]
    )


def compare(responses: Iterable[MeasuredResponse]) -> str:
    mouths = [r for r in responses if r.mouth_angle_deg == 0]
    mpv = seated_mpv()
    nominal = _translation(mpv.spec, mouths)
    sources = np.stack([r.source_m for r in mouths])
    measured = spectrum(np.stack([r.rirs for r in mouths]), SAMPLE_RATE_HZ)[..., BAND]
    reports = []
    for drop in DROPS_M:
        shift = nominal - [0, 0, drop]
        trials, direct = transfers(mpv, sources + shift, mouths[0].microphones_m + shift)
        losses = np.stack([spatial_loss(trial, measured) for trial in trials])
        reports.append(summarize(shift[2], losses, spatial_loss(direct, measured)))
    return "\n\n".join(reports)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("data/mcvampire") / ARCHIVE)
    parser.add_argument(
        "--arrivals",
        action="store_true",
        help="check predicted roof delays against measured peaks without fitting a layer",
    )
    args = parser.parse_args(argv)
    if args.arrivals:
        from _roof_arrivals import compare as analyze
    else:
        analyze = compare
    try:
        verify_archive(args.archive)
        with ZipFile(args.archive) as archive:
            report = analyze(iter_responses(archive))
    except (OSError, BadZipFile, ValueError) as exc:
        parser.error(str(exc))
    print(f"Derived from In-Car McVAMPIRE V1.0 by {CREDIT}")
    print("https://creativecommons.org/licenses/by/4.0/")
    if args.arrivals:
        print("Compared peak times with first-order paths at 11 mouth angles per seat.\n")
    else:
        print("Translated points and compared 0° sweeps with forward omnidirectional paths.")
        print(
            "Mean spatial loss at 800–4000 Hz, lower is better. Test changes by seat (2, 4, 6, 8)."
        )
        print("Effective layer trials only. Installed thickness is unknown.\n")
    print(report)


if __name__ == "__main__":
    main()
