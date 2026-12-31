"""Read the pinned Free Spoken Digit Dataset locally without extracting any files."""

import wave
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

COMMIT = "d6938f9bf1545aa66d8489fc9f1385a7abd64282"
CREDIT = (
    "Jakobovski and contributors, Free Spoken Digit Dataset v1.0.10 (2020), "
    f"https://github.com/Jakobovski/free-spoken-digit-dataset/tree/{COMMIT}, "
    "CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/"
)
# Observed archive from https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/<commit>
SIZE = 16_624_960
SHA256 = "0d768862a67744adaa5aa2dc5ca04520dde6e64d6f124eccec882ad739ae655f"
SPEAKERS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")
SAMPLE_RATE_HZ = 8000
REPETITIONS = 50


def _digit(archive: ZipFile, member: str) -> NDArray[np.float64]:
    try:
        with wave.open(BytesIO(archive.read(member)), "rb") as wav:
            channels, width, rate, count, codec, _ = wav.getparams()
            if (channels, width, rate, codec) != (1, 2, SAMPLE_RATE_HZ, "NONE"):
                raise ValueError(f"{member} must be mono 16-bit PCM at 8000 Hz")
            data = wav.readframes(count)
    except (EOFError, wave.Error) as exc:
        raise ValueError(f"invalid WAV in {member}") from exc
    if len(data) != 2 * count or not any(data):
        raise ValueError(f"truncated or silent recording in {member}")
    return np.divide(np.frombuffer(data, dtype="<i2"), 32768, dtype=np.float64)


def read_digits(path: Path) -> NDArray[np.object_]:
    """Return complete PCM-scaled recordings indexed by speaker, digit and repetition."""
    with path.open("rb") as source:
        raw = source.read(SIZE + 1)
    if len(raw) != SIZE:
        raise ValueError(f"wrong size for {path}. Expected {SIZE} bytes")
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}")

    result = np.empty((len(SPEAKERS), 10, REPETITIONS), dtype=object)
    root = f"free-spoken-digit-dataset-{COMMIT}/recordings/"
    with ZipFile(BytesIO(raw)) as archive:
        names = [name for name in archive.namelist() if name.endswith(".wav")]
        if len(names) != result.size or len(set(names)) != result.size:
            raise ValueError(f"expected {result.size} distinct WAV files in {path}")
        for i, digit, index in np.ndindex(result.shape):
            member = f"{root}{digit}_{SPEAKERS[i]}_{index}.wav"
            try:
                result[i, digit, index] = _digit(archive, member)
            except KeyError as exc:
                raise ValueError(f"missing {member}") from exc
    return result
