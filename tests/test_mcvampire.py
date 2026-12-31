"""Offline checks with invented coordinates and PCM samples only."""

import wave
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np
from scipy.io import savemat, wavfile

from cabinrir.calibration import mcvampire
from cabinrir.calibration.mcvampire import iter_responses, read_driving_noise

ANGLES = (90, 60, 45, 30, 15, 0, -15, -30, -45, -60, -90)
MEMBERS = [f"ir/ir_ls{i}.wav" for i in range(1, 7)] + [
    f"ir/ir_mouth_pos{i}_{a}.wav" for i in range(1, 9) for a in ANGLES
]


def _geometry(fault: str) -> bytes:
    mic = np.empty((14, 1), dtype=[("pos", object)])
    ls = np.empty((6, 1), dtype=[("pos", object), ("orientation_XYZ", object)])
    fields = ("centerpos", "orientations_XYZ", "orientations_AzEl")
    mouth = np.empty((8, 1), dtype=[(name, object) for name in fields])
    for i in range(14):
        mic[i, 0] = ([0.25 - i / 10, 0.25 + i / 100, 1.0],)
    if fault == "nonfinite position":
        mic[3, 0] = ([0.1, np.nan, 1.0],)
    for i in range(6):
        ls[i, 0] = ([0.5 - i / 10, -0.25, 0.0], [0, 1, 0])
    for i in range(8):
        # Vary row order by seat, independently of the archive member order.
        angles = np.roll(ANGLES, i + 1)
        if i == 7 and fault == "duplicate angle":
            angles[0] = angles[1]
        radians = np.deg2rad(angles)
        xyz = np.column_stack((np.cos(radians), np.sin(radians), np.zeros_like(angles)))
        if i == 7 and fault == "mismatched direction":
            xyz[[0, 1]] = xyz[[1, 0]]
        azel = np.column_stack((angles, np.zeros_like(angles)))
        mouth[i, 0] = ([0.25 - i / 10, -0.25, 0.75], xyz, azel)
    mat = BytesIO()
    savemat(mat, {"mic": mic, "ls": ls, "mouth": mouth})
    return mat.getvalue()


def _archive(fault: str = "") -> ZipFile:
    buf = BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("geometry.mat", _geometry(fault))
        archive.writestr("driving_noise/0kph.wav", b"ignored")
        for index, member in reversed(list(enumerate(MEMBERS))):
            if index == 0 and fault == "missing member":
                continue
            pcm = np.zeros((2040, 14), dtype=np.int32)
            pcm[0] = np.arange(14) + index
            pcm[-1, :2] = -(2**31), 2**31 - 1
            if index == 0 and fault == "samples":
                pcm = pcm[:-1]
            if index == 0 and fault == "channels":
                pcm = pcm[:, :-1]
            if index == 0 and fault == "float WAV":
                pcm = pcm.astype(np.float32) / 2.0**31
            wav = BytesIO()
            wavfile.write(wav, 48000 if index == 0 and fault == "rate" else 24000, pcm)
            archive.writestr(member, wav.getvalue())
            if index == 0 and fault == "duplicate member":
                with pytest.warns(UserWarning, match="Duplicate name"):
                    archive.writestr(member, wav.getvalue())
    return ZipFile(buf)


def test_responses_follow_member_names_and_native_angles() -> None:
    with _archive() as archive:
        responses = list(iter_responses(archive))
    assert len(responses) == 94
    by_name = {r.member: r for r in responses}
    assert set(by_name) == set(MEMBERS)
    for index, member in enumerate(MEMBERS):
        r = by_name[member]
        assert r.rirs.shape == (14, 2040) and r.rirs.dtype == np.float64
        np.testing.assert_array_equal(r.rirs[:, 0], (np.arange(14) + index) / 2**31)
        np.testing.assert_array_equal(r.rirs[:2, -1], [-1, 1 - 2**-31])
        assert r.center_m.shape == r.source_m.shape == r.direction.shape == (3,)
        assert r.microphones_m.shape == (14, 3)
        np.testing.assert_array_equal(r.microphones_m[0], [0, 0, 0])
        np.testing.assert_allclose(r.microphones_m[-1], [1.3, -0.13, 0])

    ls = by_name["ir/ir_ls6.wav"]
    assert ls.mouth_angle_deg is None
    np.testing.assert_allclose(ls.center_m, [0.25, 0.5, -1])
    np.testing.assert_array_equal(ls.source_m, ls.center_m)
    np.testing.assert_array_equal(ls.direction, [0, -1, 0])

    for angle, direction in [(90, [0, -1, 0]), (0, [-1, 0, 0]), (-90, [0, 1, 0])]:
        mouth = by_name[f"ir/ir_mouth_pos8_{angle}.wav"]
        assert mouth.mouth_angle_deg == angle
        np.testing.assert_allclose(mouth.center_m, [0.7, 0.5, -0.25])
        np.testing.assert_allclose(mouth.direction, direction, atol=1e-12)
        np.testing.assert_allclose(mouth.source_m, mouth.center_m + 0.07 * np.array(direction))


@pytest.mark.parametrize(
    "fault",
    [
        "missing member",
        "duplicate member",
        "rate",
        "samples",
        "channels",
        "float WAV",
        "nonfinite position",
        "duplicate angle",
        "mismatched direction",
    ],
)
def test_inconsistent_archive(fault: str) -> None:
    with _archive(fault) as archive, pytest.raises(ValueError):
        list(iter_responses(archive))


def test_offline_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import measure_mcvampire as cli

    missing = tmp_path / "missing.zip"
    with pytest.raises(SystemExit) as error:
        cli.main([str(missing)])
    assert error.value.code == 2 and not missing.exists()

    # Two sources with synthetic pulses. Leave one mic silent to invalidate a sweep's timing.
    with _archive() as archive:
        records = iter_responses(archive)
        speaker = next(records)
        mouth = next(r for r in records if r.mouth_angle_deg == 0)
    for r in (speaker, mouth):
        r.rirs[:] = 0
        r.rirs[:, 100] = 1
    speaker.rirs[0] = 0
    table = cli.summarize([speaker, mouth])
    assert "Broadband T60 (ms) | — (0/14) | — (0/14)" in table
    assert "MSC at 1000 Hz | — (0/91) | — (0/91)" in table
    distances = np.linalg.norm(mouth.source_m - mouth.microphones_m, axis=1)
    error_ms = np.median(abs(distances - np.median(distances))) * 1000 / 343
    assert f"Acoustic reference timing error (ms) | {error_ms:.4f} (14/14) | — (0/14)" in table
    assert "Mouth center timing error (ms)" in table
    assert cli._cell([None, 1.0, 12.0, 3.0]) == "3.0000 (3/4)"

    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"wrong archive")
    with pytest.raises(SystemExit):
        cli.main([str(bad)])
    assert "wrong size" in capsys.readouterr().err


def test_position_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import measure_mcvampire as cli

    env = cli.load_cabin_spec(root / "configs/vehicles/mpv_3row.json").envelope
    with _archive() as archive:
        responses = list(iter_responses(archive))
    table = cli.position_spans(responses, env)
    # The signed 7 cm offset extends forward once and laterally in both directions.
    assert "Mouth | 88 | 0.7700 | 0.1400 | 0.0000" in table
    assert "Microphones | 14 | 1.3000 | 0.1300 | 0.0000" in table
    assert "All | 108 | 1.5500 | 0.7000 | 1.0000 | Z | +0.4200" in table

    shift = np.array([3.0, -7.5, 1.2])
    moved = [
        replace(r, center_m=r.center_m + shift, microphones_m=r.microphones_m + shift)
        for r in reversed(responses)
    ]
    assert cli.position_spans(moved, env) == table
    with pytest.raises(ValueError, match="share microphone"):
        cli.position_spans([responses[0], moved[0]], env)
    with pytest.raises(ValueError, match="expected"):
        cli.position_spans(responses[:6], env)

    # A box as high as the measured point set allows no vertical clearance.
    floor = replace(responses[0], center_m=np.array([-0.25, 0.5, -env.cabin_height]))
    assert "All | 108 | 1.5500 | 0.7000 | 1.4200 | Z | +0.0000" in cli.position_spans(
        [floor, *responses[1:]], env
    )

    # Each group fits separately in Y. Their union needs a larger box.
    shifted = [
        replace(r, center_m=r.center_m + [0, 1.5, 0]) if r.mouth_angle_deg is None else r
        for r in responses
    ]
    assert "All | 108 | 1.5500 | 2.1300 | 1.0000 | Y | -0.5300" in cli.position_spans(shifted, env)


def test_headrest_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import measure_mcvampire as cli

    spec = cli.load_cabin_spec(root / "configs/vehicles/mpv_3row.json")
    with _archive() as archive:
        records = [r for r in iter_responses(archive) if r.mouth_angle_deg in (None, 0)]
    # Outer centers differ by (0.18, 0.24, 0.40) m, giving a 0.50 m distance.
    # Use distinct directions to expose accidental use of the acoustic points.
    m13 = records[0].microphones_m[12]
    records[6] = replace(records[6], center_m=m13 + [0, -0.33, 0])
    records[7] = replace(records[7], center_m=m13 + [0, 0.33, 0])
    records[8] = replace(
        records[8], center_m=m13 + [0, -0.1, 0], direction=np.array([0.0, -1.0, 0.0])
    )
    records[9] = replace(records[9], center_m=m13 + [0, 0.02, 0])
    records[10] = replace(records[10], center_m=m13 + [0.18, 0.14, 0.4])
    table = cli.position_spans(records, spec.envelope, spec.interior)
    assert "| 1 | +65.0, -65.0 | 660.000 | 610.000 | 0.000 |" in table
    assert "| 2 | +340.0, +20.0, -300.0 | 500.000 | 700.000 | 100.000 |" in table
    widths = (0.18, 0.18, 0.16, 0.19, 0.24, 0.18, 0.18, 0.18)
    custom = replace(spec.interior, headrest_width=widths)
    table = cli.position_spans(records, spec.envelope, custom)
    assert "| 2 | +340.0, +20.0, -300.0 | 500.000 | 680.000 | 90.000 |" in table

    def move(points: np.ndarray) -> np.ndarray:
        return points[..., [2, 0, 1]] + [0.5, -1.5, 0.75]

    moved = [
        replace(r, center_m=move(r.center_m), microphones_m=move(r.microphones_m)) for r in records
    ]
    rotated = cli.position_spans(moved, spec.envelope, spec.interior)
    assert "| 2 | +440.0, +0.0, -260.0 | 500.000 | 700.000 | 100.000 |" in rotated
    with pytest.raises(ValueError, match="seat order"):
        cli.position_spans(reversed(records), spec.envelope, spec.interior)


def test_spans_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import measure_mcvampire as cli

    path = tmp_path / "synthetic.zip"
    with _archive() as archive:
        path.write_bytes(archive.fp.getvalue())
    args = [str(path), "--spans", str(root / "configs/vehicles/mpv_3row.json")]
    with pytest.raises(SystemExit):
        cli.main(args)
    assert "wrong size" in capsys.readouterr().err
    monkeypatch.setattr(cli, "verify_archive", lambda p: None)
    cli.main(args)
    report = capsys.readouterr().out
    assert cli.CREDIT in report and "All | 108" in report and "T60" not in report
    assert "M13 at Y = 0" in report
    cli.main([*args[:-1], str(root / "configs/vehicles/sedan.json")])
    assert "M13 at Y = 0" not in capsys.readouterr().out


def _noise_wav(samples: np.ndarray, rate: int = 24000, width: int = 3) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(samples.shape[1])
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(
            b"".join(int(x).to_bytes(width, "little", signed=True) for x in samples.flat)
        )
    return buf.getvalue()


def test_driving_noise_channel_order_and_full_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    assert mcvampire.DRIVING_SPEEDS_KPH == (0, *range(30, 151, 10))
    assert mcvampire._NOISE_FRAMES == 720000
    monkeypatch.setattr(mcvampire, "_NOISE_FRAMES", 2)
    with ZipFile(BytesIO(), "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("driving_noise/90kph.wav", b"unrelated")
        second = -np.arange(14)
        second[:2] = -(2**23), 2**23 - 1
        for speed in (0, 30, 150):
            samples = np.stack([np.arange(14) + speed, second])
            archive.writestr(f"driving_noise/{speed}kph.wav", _noise_wav(samples))
        for speed in (30, 150, 0):
            noise = read_driving_noise(archive, speed)
            assert noise.shape == (14, 2) and noise.dtype == np.float64
            np.testing.assert_array_equal(noise[:, 0], (np.arange(14) + speed) / 2**23)
            np.testing.assert_array_equal(noise[:, 1], second / 2**23)


def test_invalid_speed_or_member() -> None:
    member = "driving_noise/0kph.wav"
    with ZipFile(BytesIO(), "w") as archive:
        archive.writestr("other/" + member, b"")
        for speed in (False, 30.0, "30", 20, 160):
            with pytest.raises(ValueError, match="speed_kph"):
                read_driving_noise(archive, speed)
        with pytest.raises(ValueError, match="exactly one"):
            read_driving_noise(archive, 0)
        archive.writestr(member, b"")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr(member, b"")
        with pytest.raises(ValueError, match="exactly one"):
            read_driving_noise(archive, 0)


def test_wrong_noise_format(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcvampire, "_NOISE_FRAMES", 2)
    samples = np.zeros((2, 14), dtype=int)
    wav = _noise_wav(samples)
    for invalid in (
        _noise_wav(samples, rate=48000),
        _noise_wav(samples, width=4),
        _noise_wav(samples[:, :-1]),
        _noise_wav(samples[:1]),
        wav[:34] + (20).to_bytes(2, "little") + wav[36:],  # 20 bits in a 3-byte container
        wav[:-1],
    ):
        with ZipFile(BytesIO(), "w") as archive:
            archive.writestr("driving_noise/40kph.wav", invalid)
            with pytest.raises(ValueError, match="24-bit PCM"):
                read_driving_noise(archive, 40)
