"""Read a verified In-Car McVAMPIRE V1.0 ZIP without extracting any files."""

from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat, wavfile

SAMPLE_RATE_HZ = 24_000
_ANGLES = (90, 60, 45, 30, 15, 0, -15, -30, -45, -60, -90)
_AXES = np.array([-1.0, -1.0, 1.0])
_Array = NDArray[np.float64]


@dataclass(frozen=True)
class MeasuredResponse:
    """One source condition in cabin axes, relative to microphone 1, without floor registration."""

    member: str
    center_m: _Array
    direction: _Array
    microphones_m: _Array
    mouth_angle_deg: int | None  # author's convention, 0 forward and positive toward the left
    rirs: _Array  # microphone, time

    @property
    def source_m(self) -> _Array:
        """Approximate acoustic reference point from Section 2 of the dataset notes."""
        if self.mouth_angle_deg is None:
            return self.center_m
        return self.center_m + 0.07 * self.direction


def _xyz(value: object) -> _Array:
    vector = np.asarray(value)
    if vector.shape != (3,) or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all():
        raise ValueError("expected a finite XYZ vector")
    return vector * _AXES


def _sources(geometry: dict) -> Iterator[tuple[str, _Array, _Array, int | None]]:
    for index, speaker in enumerate(geometry["ls"], start=1):
        direction = _xyz(speaker["orientation_XYZ"])
        if not np.isclose(np.linalg.norm(direction), 1):
            raise ValueError("expected a unit loudspeaker direction")
        yield f"ir/ir_ls{index}.wav", _xyz(speaker["pos"]), direction, None
    for index, mouth in enumerate(geometry["mouth"], start=1):
        center = _xyz(mouth["centerpos"])
        angles = mouth["orientations_AzEl"]
        directions = mouth["orientations_XYZ"]
        if (
            angles.shape != (11, 2)
            or directions.shape != (11, 3)
            or set(angles[:, 0]) != set(_ANGLES)
            or np.any(angles[:, 1] != 0)
        ):
            raise ValueError(f"unexpected mouth angles at position {index}")
        for (angle, _), xyz in zip(angles, directions):
            direction = _xyz(xyz)
            radians = np.deg2rad(float(angle))
            if not np.allclose(direction, [-np.cos(radians), -np.sin(radians), 0], atol=1e-8):
                raise ValueError(f"mouth direction disagrees with angle at position {index}")
            yield f"ir/ir_mouth_pos{index}_{int(angle)}.wav", center, direction, int(angle)


def iter_responses(archive: ZipFile) -> Iterator[MeasuredResponse]:
    """Yield all 94 responses in geometry order from a locally verified V1.0 archive.

    Call the downloader's verify_archive before opening the ZIP. Coordinates are
    relative and cannot be used as absolute cabin positions without registration.
    No noise tracks are read and the 24 kHz clock is preserved.
    """
    names = archive.namelist()
    if names.count("geometry.mat") != 1:
        raise ValueError("expected one geometry.mat")
    geometry = loadmat(BytesIO(archive.read("geometry.mat")), simplify_cells=True)
    for key, count in (("ls", 6), ("mic", 14), ("mouth", 8)):
        if len(geometry.get(key, [])) != count:
            raise ValueError(f"expected {count} entries for {key}")
    microphones = np.stack([_xyz(m["pos"]) for m in geometry["mic"]])
    origin = microphones[0].copy()
    microphones -= origin
    microphones.setflags(write=False)
    sources = list(_sources(geometry))
    expected = sorted(row[0] for row in sources)
    if sorted(n for n in names if n.startswith("ir/") and n.endswith(".wav")) != expected:
        raise ValueError("expected exactly one WAV per loudspeaker and mouth position and angle")
    for member, center, direction, angle in sources:
        rate, pcm = wavfile.read(BytesIO(archive.read(member)))
        if rate != SAMPLE_RATE_HZ or pcm.shape != (2040, 14) or pcm.dtype.kind != "i":
            raise ValueError(
                f"{member} must contain 2040 frames of 14-channel signed PCM at 24000 Hz"
            )
        # SciPy left-justifies PCM, including 24-bit samples in int32.
        rirs = pcm.T.astype(np.float64) / -int(np.iinfo(pcm.dtype).min)
        yield MeasuredResponse(member, center - origin, direction, microphones, angle, rirs)
