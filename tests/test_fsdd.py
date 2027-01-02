"""Check the digit reader with tiny, synthetic recordings in a local ZIP."""

import wave
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import ModuleType
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

pytest.importorskip("numpy")
import numpy as np

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def fsdd(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _fsdd

    monkeypatch.setattr(_fsdd, "SPEAKERS", ("alice", "bob"))
    monkeypatch.setattr(_fsdd, "REPETITIONS", 2)
    return _fsdd


def _wav(value: int, fault: str) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(2 if fault == "stereo" else 1)
        out.setsampwidth(1 if fault == "width" else 2)
        out.setframerate(16000 if fault == "rate" else 8000)
        pcm = np.array([-32768, 32767, value, 0] + [1] * value, dtype="<i2")
        out.writeframes(bytes(pcm.nbytes) if fault == "silent" else pcm.tobytes())
    return buf.getvalue()[:-2] if fault == "short" else buf.getvalue()


@pytest.fixture
def archive(
    tmp_path: Path,
    fsdd: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Path:
    path = tmp_path / "digits.zip"
    fault = getattr(request, "param", "")
    root = f"free-spoken-digit-dataset-{fsdd.COMMIT}/recordings/"
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for i, speaker in ((1, "bob"), (0, "alice")):
            for digit in reversed(range(10)):
                for index in (1, 0):
                    value = 100 * i + 10 * digit + index
                    name = f"{digit}_{speaker}_{index}.wav"
                    if value == 0 and fault == "rename":
                        name = "0_alice_10.wav"
                    data = _wav(value, fault if value == 0 else "")
                    z.writestr(root + name, data)
                    if value == 0 and fault == "duplicate":
                        with pytest.warns(UserWarning, match="Duplicate name"):
                            z.writestr(root + name, data)
    monkeypatch.setattr(fsdd, "SIZE", path.stat().st_size)
    monkeypatch.setattr(fsdd, "SHA256", sha256(path.read_bytes()).hexdigest())
    return path


def test_complete_digits_follow_labels_not_zip_order(fsdd: ModuleType, archive: Path) -> None:
    digits = fsdd.read_digits(archive)
    assert digits.shape == (2, 10, 2) and digits.dtype == object
    for (speaker, digit, index), clip in np.ndenumerate(digits):
        value = 100 * speaker + 10 * digit + index
        assert clip.dtype == np.float64 and clip.shape == (4 + value,)
        np.testing.assert_array_equal(clip[:4], [-1, 32767 / 32768, value / 32768, 0])
        np.testing.assert_array_equal(clip[4:], 1 / 32768)
    assert list(archive.parent.iterdir()) == [archive]


def test_verify_before_opening_zip(fsdd: ModuleType, archive: Path) -> None:
    archive.write_bytes(bytes(fsdd.SIZE))
    with pytest.raises(ValueError, match="SHA-256"):
        fsdd.read_digits(archive)
    archive.write_bytes(b"")
    with pytest.raises(ValueError, match="size"):
        fsdd.read_digits(archive)


@pytest.mark.parametrize(
    "archive", ["rename", "duplicate", "rate", "stereo", "width", "silent", "short"], indirect=True
)
def test_invalid_recordings(fsdd: ModuleType, archive: Path) -> None:
    with pytest.raises(ValueError):
        fsdd.read_digits(archive)
