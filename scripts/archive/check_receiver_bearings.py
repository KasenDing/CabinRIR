"""Hold out KEMAR bearings from the original Gardner and Martin measurements."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile, ZipFile

import h5py
import numpy as np
from scipy.io import wavfile

from cabinrir._arrays import finite_numbers
from cabinrir.rendering import SofaDirectivity, SofaPhaseCenter

MIT_SHA256 = "3fb533f7af95a6c07944f31a2a1d9dca0c77ab525a44865fc508009efb692ef6"
SOFA_SHA256 = "e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf"
# MIT Media Lab Technical Report 280, Table 1, elevations -40 through +90 degrees.
RINGS = (56, 60, 72, 72, 72, 72, 72, 60, 56, 45, 36, 24, 12, 1)
ELEVATION = np.repeat(np.arange(-40, 91, 10), RINGS)
AZIMUTH = np.concatenate([np.arange(n) * (360 / n) for n in RINGS])
HELD = np.isin(ELEVATION, [-30, -10, 10, 30, 50, 70])
RATE = 44_100
FLOOR = 1e-3  # -60 dB numerical guard, not an estimate of measurement noise.


def _verified(path: Path, expected: str) -> BytesIO:
    with path.open("rb") as stream:
        data = stream.read(2**21)  # Both pinned inputs are smaller than 2 MiB.
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected SHA-256 for {path}")
    return BytesIO(data)


def _impulse(archive: ZipFile, elevation: int, azimuth: float, ear: str) -> np.ndarray:
    name = f"elev{elevation}/{ear}{elevation}e{round(azimuth):03d}a.wav"
    rate, pcm = wavfile.read(BytesIO(archive.read(name)))
    if rate != RATE or pcm.dtype != np.int16 or pcm.shape != (512,):
        raise ValueError(f"expected 512 mono PCM16 samples at 44100 Hz in {name}")
    return pcm / 32768.0


def check_mirror(measured: np.ndarray, converted: np.ndarray) -> None:
    """MIT increases toward the right, SOFA toward the left. Both SOFA ears use MIT L."""
    if (
        measured.ndim != 3
        or measured.shape[0] != 2
        or converted.shape != measured.swapaxes(0, 1).shape
    ):
        raise ValueError("expected two ears in matching direction order")
    reverse = -np.arange(measured.shape[1])
    if not np.array_equal(converted[:, 0], measured[0, reverse]) or not np.array_equal(
        converted[:, 1], measured[0]
    ):
        raise ValueError("unexpected SOFA left-ear mirror or azimuth convention")
    if np.any(np.all(converted[:, 1] == measured[1, reverse], axis=-1)):
        raise ValueError("expected distinct measured and mirrored right ears")


def measurements(archive: Path, sofa: Path, *, elevations: bool = False) -> np.ndarray:
    """Check all 710 positions. Keep both original ears in MIT order."""
    original = _verified(archive, MIT_SHA256)
    normal = _verified(sofa, SOFA_SHA256)
    with ZipFile(original) as wavs, h5py.File(normal) as file:
        ir = file["Data.IR"]
        pos = file["SourcePosition"]
        if (
            file.attrs["SOFAConventions"] != b"SimpleFreeFieldHRIR"
            or ir.shape != (710, 2, 512)
            or any(list(dim.values()) != [file[axis]] for dim, axis in zip(ir.dims, "MRN"))
            or pos.attrs["Type"] != b"spherical"
            or pos.attrs["Units"] != b"degree, degree, metre"
            or not np.array_equal(file["ListenerView"], [[1, 0, 0]])
            or not np.array_equal(file["ListenerUp"], [[0, 0, 1]])
            or not np.array_equal(file["ReceiverPosition"][:, :, 0], [[0, 0.09, 0], [0, -0.09, 0]])
            or not np.array_equal(file["Data.SamplingRate"], [RATE])
            or not np.array_equal(file["Data.Delay"], [[0, 0]])
        ):
            raise ValueError("unexpected KEMAR axes or clock")
        start = 0
        rings = []
        for elevation, n in zip(range(-40, 91, 10), RINGS, strict=True):
            ring = slice(start, start + n)
            azimuths = AZIMUTH[ring]
            expected = np.array([[a, elevation, 1.4] for a in azimuths])
            if not np.allclose(pos[ring], expected, atol=1e-10, rtol=0):
                raise ValueError("unexpected source bearings or radius")
            measured = np.array(
                [[_impulse(wavs, elevation, a, ear) for a in azimuths] for ear in "LR"]
            )
            check_mirror(measured, ir[ring])
            if elevations or elevation == 0:
                rings.append(measured)
            start += n
    return np.concatenate(rings, axis=1)


def gains(impulses: np.ndarray, *, elevations: bool = False) -> np.ndarray:
    """Retain the complete original time origin and normalize each ear to its own 0°."""
    taps = finite_numbers(impulses, "impulses")
    count, step = (len(ELEVATION), 10) if elevations else (72, 1)
    if taps.shape != (2, count, 512):
        raise ValueError(f"expected two ears and {count} responses of 512 samples")
    band = np.fft.rfft(taps, n=RATE // step)[..., 400 // step : 6000 // step + 1]
    index = np.flatnonzero(ELEVATION == 0)[0] if elevations else 0
    front = band[:, index : index + 1]
    if np.any(abs(front) <= FLOOR * abs(front).max(axis=-1, keepdims=True)):
        raise ValueError("on-axis response too small to normalize")
    return band / front


def predictions(training: np.ndarray) -> dict[str, np.ndarray]:
    """Predict 5°, 15°, …, 355° using only 0°, 10°, …, 350° in MIT order."""
    if training.ndim != 2 or training.shape[0] != 36:
        raise ValueError("expected 36 training directions")
    following = np.roll(training, -1, axis=0)
    return {"Mean": (training + following) / 2, "−5°": training, "+5°": following}


def _directions() -> np.ndarray:
    # MIT positive azimuth is listener-right, opposite to SOFA's local +Y.
    a, e = np.deg2rad(-AZIMUTH), np.deg2rad(ELEVATION)
    return np.column_stack((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)))


def elevation_predictions(training: np.ndarray) -> dict[str, np.ndarray]:
    """Compare complex interpolation with the nearest measured direction on the sphere."""
    f = np.arange(400.0, 6001, 10)
    xyz = _directions()
    known, query = xyz[~HELD], xyz[HELD]
    pattern = SofaDirectivity("receiver", f, known, training, max_angle_deg=16.0)
    linear = np.stack([pattern.gain(point, f) for point in query])
    # The first tied row has the lowest elevation, then smallest MIT azimuth.
    dots = query @ known.T
    nearest = np.argmax(dots >= dots.max(axis=1, keepdims=True) - 1e-12, axis=1)
    return {"Linear": linear, "Nearest": training[nearest]}


def phase_center_predictions(
    training: np.ndarray, ear: str, *, elevations: bool
) -> dict[str, np.ndarray]:
    """Use the nominal ear position from the SOFA geometry, then reverse its sign."""
    xyz = _directions()
    if elevations:
        known, query = xyz[~HELD], xyz[HELD]
        f = np.arange(400.0, 6001, 10)
    else:
        ring = xyz[ELEVATION == 0]
        known, query = ring[::2], ring[1::2]
        f = np.arange(400.0, 6001)
    # The original right pinna differs from the mirrored one. The 90 mm
    # displacement is a geometric assumption for both, independent of test gains.
    y = {"L": 0.09, "R": -0.09}[ear]
    result = {}
    for label, offset in (("Aligned", y), ("Reversed", -y)):
        pattern = SofaDirectivity(
            "receiver",
            f,
            known,
            training,
            max_angle_deg=16.0,
            phase_center=SofaPhaseCenter((0, offset, 0)),
        )
        result[label] = np.stack([pattern.gain(point, f) for point in query])
    return result


class Errors(NamedTuple):
    relative: np.ndarray
    level_db: np.ndarray
    phase_deg: np.ndarray


def errors(prediction: np.ndarray, truth: np.ndarray) -> Errors:
    """One complex L2 error per bearing, absolute dB and wrapped phase errors per bin."""
    if prediction.shape != truth.shape or truth.ndim != 2 or not truth.size:
        raise ValueError("expected matching nonempty spectra")
    norm = np.linalg.norm(truth, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)) or not np.isfinite(prediction).all():
        raise ValueError("expected finite spectra and non-silent test directions")
    relative = np.linalg.norm(prediction - truth, axis=1) / norm
    p, t = abs(prediction), abs(truth)
    level = 20 * abs(np.log10(np.maximum(p, FLOOR) / np.maximum(t, FLOOR)))
    valid = (p > FLOOR) & (t > FLOOR)
    phase = abs(np.angle(prediction[valid] / truth[valid], deg=True))
    return Errors(relative, level, phase)


def report(impulses: np.ndarray, *, elevations: bool = False, phase_center: bool = False) -> str:
    if elevations:
        held = HELD
        locations = [f"{e}°, {a:g}°" for e, a in zip(ELEVATION[held], AZIMUTH[held], strict=True)]
        label = "Worst MIT elevation, azimuth"
        predict = elevation_predictions
    else:
        held = np.arange(72) % 2 == 1
        locations = [f"{a}°" for a in range(5, 360, 10)]
        label = "Worst MIT angle"
        predict = predictions
    rows = [
        f"| Ear | Estimate | Median rel. L₂ | Max rel. L₂ | {label} "
        "| Abs dB P50/P95 | Abs ° P50/P95 | Phase omitted |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def quantiles(values: np.ndarray) -> str:
        if not values.size:
            return "—"
        median, high = np.percentile(values, [50, 95])
        return f"{median:.4f}/{high:.4f}"

    for ear, ratios in zip("LR", gains(impulses, elevations=elevations), strict=True):
        truth = ratios[held]
        training = ratios[~held]
        estimates = predict(training)
        if phase_center:
            estimates.update(phase_center_predictions(training, ear, elevations=elevations))
        for name, estimate in estimates.items():
            relative, level, phase = errors(estimate, truth)
            rows.append(
                f"| {ear} | {name} | {np.median(relative):.6f} | {relative.max():.6f} "
                f"| {locations[relative.argmax()]} | {quantiles(level)} | {quantiles(phase)} "
                f"| {level.size - phase.size}/{level.size} |"
            )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="MIT KEMAR full.zip")
    parser.add_argument("sofa", type=Path, help="mit_kemar_normal_pinna.sofa")
    parser.add_argument(
        "--phase-center",
        action="store_true",
        help="Also align at the nominal ear positions and check the opposite sign",
    )
    parser.add_argument(
        "--elevations",
        action="store_true",
        help="Hold out six whole rings and score at 10 Hz steps",
    )
    args = parser.parse_args(argv)
    try:
        taps = measurements(args.archive, args.sofa, elevations=args.elevations)
        table = report(taps, elevations=args.elevations, phase_center=args.phase_center)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print("MIT KEMAR, Bill Gardner and Keith Martin (1994, 1995). MIT Media Lab.")
    print("Normal pinna SOFA conversion by Piotr Majdak and Michael Mihocic, ARI.")
    print("Verified 710 SOFA directions against the left ear and its mirror.")
    if args.elevations:
        print(
            "Scored both original ears at 333 bearings on six withheld rings, 400–6000 Hz by 10 Hz.\n"
        )
    else:
        print(
            "Scored the two original ears at 36 withheld MIT azimuths each, 400–6000 Hz by 1 Hz.\n"
        )
    print(table)


if __name__ == "__main__":
    main()
