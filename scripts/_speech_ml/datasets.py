"""Verified public dataset loaders for sim-to-real speech ML benchmarks.

All loaders strictly enforce public-corpus provenance, disjoint speaker splits,
and alignment quality filtering. No audio data are ever stored in Git.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

from cabinrir.calibration.mcvampire import SAMPLE_RATE_HZ as MCVAMPIRE_RATE_HZ
from cabinrir.calibration.mcvampire import (
    MeasuredResponse,
    iter_responses,
    read_driving_noise,
)

Real = NDArray[np.float64]

PUBLIC_NOISE_PREFIXES: tuple[str, ...] = ("dns1_", "musan_", "noisex92_")
PUBLIC_SPEECH_PREFIXES: tuple[str, ...] = ("aishell3_", "dns1_", "librispeech_")


@dataclass(frozen=True)
class SpeechUtterance:
    """One public speech utterance with verified speaker ID and transcript."""

    utt_id: str
    speaker_id: str
    audio_path: Path
    transcript: str


@dataclass(frozen=True)
class RealAECPair:
    """One verified time-aligned real microphone + far-end reference recording."""

    pair_id: str
    subset: str
    mic_path: Path
    ref_path: Path
    delay_sec: float
    residual_sec: float


@dataclass(frozen=True)
class McVampireEvalAssets:
    """Resampled 16 kHz In-Car McVAMPIRE measured RIRs, 3D geometry, and driving noise."""

    sample_rate_hz: int
    speaker_rirs: dict[str, Real]  # e.g. "LS5": [14, L]
    mouth_rirs: dict[int, Real]  # seat 1..8 forward 0 deg: [14, L]
    driving_noise: dict[int, Real]  # speed_kph -> [14, N]
    microphones_m: Real | None = None  # [14, 3] relative to M1
    mouth_positions_m: dict[int, Real] | None = None  # seat 1..8 -> [3]


def read_audio_segment_16k(
    path: Path,
    *,
    start_seconds: float = 0.0,
    duration_seconds: float | None = None,
    target_rate: int = 16000,
) -> Real:
    """Read a time slice of a WAV or FLAC file via ``seek()`` without loading full files."""
    if start_seconds < 0.0:
        raise ValueError("start_seconds must be nonnegative")
    if duration_seconds is not None and duration_seconds <= 0.0:
        raise ValueError("duration_seconds must be positive when provided")
    try:
        import soundfile as sf

        with sf.SoundFile(str(path)) as handle:
            rate = int(handle.samplerate)
            start_frame = min(int(round(start_seconds * rate)), len(handle))
            handle.seek(start_frame)
            frames = int(round(duration_seconds * rate)) if duration_seconds is not None else -1
            data = handle.read(frames=frames, dtype="float64", always_2d=True)
    except ImportError:
        from scipy.io import wavfile

        rate, raw = wavfile.read(str(path))
        start_frame = int(round(start_seconds * rate))
        if duration_seconds is not None:
            end_frame = start_frame + int(round(duration_seconds * rate))
            raw = raw[start_frame:end_frame]
        else:
            raw = raw[start_frame:]
        if raw.dtype.kind in "iu":
            scale = float(np.iinfo(raw.dtype).max + 1)
            data = raw.astype(np.float64) / scale
        else:
            data = raw.astype(np.float64)
        if data.ndim == 1:
            data = data[:, None]
    if data.size == 0:
        return np.zeros(0, dtype=np.float64)
    mono = data.mean(axis=1)
    if rate != target_rate:
        mono = resample_poly(mono, target_rate, rate)
    return np.ascontiguousarray(mono, dtype=np.float64)


def read_audio_mono_16k(
    path: Path, *, target_rate: int = 16000, max_seconds: float | None = None
) -> Real:
    """Read a WAV or FLAC file as float64 mono at ``target_rate`` Hz."""
    return read_audio_segment_16k(
        path, start_seconds=0.0, duration_seconds=max_seconds, target_rate=target_rate
    )


def read_audio_multich_16k(path: Path, *, target_rate: int = 16000) -> Real:
    """Read a multi-channel WAV or FLAC file as float64 ``[channels, samples]``."""
    try:
        import soundfile as sf

        data, rate = sf.read(str(path), dtype="float64", always_2d=True)
    except ImportError:
        from scipy.io import wavfile

        rate, raw = wavfile.read(str(path))
        if raw.dtype.kind in "iu":
            scale = float(np.iinfo(raw.dtype).max + 1)
            data = raw.astype(np.float64) / scale
        else:
            data = raw.astype(np.float64)
        if data.ndim == 1:
            data = data[:, None]
    tracks = data.T  # [C, N]
    if rate != target_rate:
        tracks = resample_poly(tracks, target_rate, rate, axis=-1)
    return np.ascontiguousarray(tracks, dtype=np.float64)


def load_librispeech_splits(
    root: Path,
    *,
    train_speakers: int = 24,
    val_speakers: int = 8,
    test_speakers: int = 8,
    max_utts_per_speaker: int | None = None,
) -> dict[str, list[SpeechUtterance]]:
    """Load LibriSpeech utterances into strictly disjoint train/val/test speaker splits."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"LibriSpeech split directory not found: {root}")

    speaker_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    total_needed = train_speakers + val_speakers + test_speakers
    if len(speaker_dirs) < total_needed:
        raise ValueError(
            f"expected at least {total_needed} speaker directories in {root}, found {len(speaker_dirs)}"
        )

    def _collect(dirs: Sequence[Path]) -> list[SpeechUtterance]:
        items: list[SpeechUtterance] = []
        for spk_dir in dirs:
            spk_id = spk_dir.name
            spk_items: list[SpeechUtterance] = []
            for trans_file in sorted(spk_dir.rglob("*.trans.txt")):
                chapter_dir = trans_file.parent
                for line in trans_file.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    utt_id, _, text = line.partition(" ")
                    audio = chapter_dir / f"{utt_id}.flac"
                    if not audio.is_file():
                        audio = chapter_dir / f"{utt_id}.wav"
                    if audio.is_file() and text.strip():
                        spk_items.append(
                            SpeechUtterance(
                                utt_id=utt_id,
                                speaker_id=spk_id,
                                audio_path=audio,
                                transcript=text.strip(),
                            )
                        )
            spk_items.sort(key=lambda u: u.utt_id)
            if max_utts_per_speaker is not None:
                spk_items = spk_items[:max_utts_per_speaker]
            items.extend(spk_items)
        return items

    train_dirs = speaker_dirs[:train_speakers]
    val_dirs = speaker_dirs[train_speakers : train_speakers + val_speakers]
    test_dirs = speaker_dirs[train_speakers + val_speakers : total_needed]
    splits = {
        "train": _collect(train_dirs),
        "val": _collect(val_dirs),
        "test": _collect(test_dirs),
    }
    # Assert strict speaker disjointness.
    train_s = {u.speaker_id for u in splits["train"]}
    val_s = {u.speaker_id for u in splits["val"]}
    test_s = {u.speaker_id for u in splits["test"]}
    if (train_s & val_s) or (train_s & test_s) or (val_s & test_s):
        raise ValueError("speaker overlap detected across LibriSpeech splits")
    return splits


def load_aec_challenge_real_pairs(
    farend_dir: Path,
    *,
    allowed_substrings: Sequence[str] = (
        "blind_test_set/interspeech2021",
        "test_set/interspeech2021",
        "blind_test_set/clean",
        "blind_test_set/noisy",
    ),
    max_items: int = 120,
    max_residual_sec: float = 0.015,
) -> list[RealAECPair]:
    """Load verified time-aligned public Microsoft AEC-Challenge real mic/ref pairs."""
    farend_dir = Path(farend_dir)
    details = farend_dir / "details.jsonl"
    mic_dir = farend_dir / "mic"
    ref_dir = farend_dir / "ref"
    if not details.is_file():
        raise FileNotFoundError(f"details.jsonl not found in {farend_dir}")

    pairs: list[RealAECPair] = []
    with details.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("abnormal"):
                continue
            residual = abs(float(row.get("residual_sec", 1.0)))
            if residual > max_residual_sec:
                continue
            mic_in = str(row.get("mic_in", ""))
            matched = next((sub for sub in allowed_substrings if sub in mic_in), None)
            if matched is None:
                continue
            mic_name = Path(str(row["mic_out"])).name
            ref_name = Path(str(row["ref_out"])).name
            mic_path = mic_dir / mic_name
            ref_path = ref_dir / ref_name
            if not (mic_path.is_file() and ref_path.is_file()):
                continue
            pairs.append(
                RealAECPair(
                    pair_id=f"{int(row['idx']):06d}_{Path(mic_in).stem}",
                    subset=matched,
                    mic_path=mic_path,
                    ref_path=ref_path,
                    delay_sec=float(row.get("delay_sec", 0.0)),
                    residual_sec=residual,
                )
            )
            if len(pairs) >= max_items:
                break
    return pairs


def load_public_noise_paths(
    noise_dir: Path,
    *,
    allowed_prefixes: Sequence[str] = PUBLIC_NOISE_PREFIXES,
    max_files: int = 500,
) -> list[Path]:
    """Collect public noise WAV/FLAC paths strictly matching ``allowed_prefixes``."""
    import os

    noise_dir = Path(noise_dir)
    if not noise_dir.is_dir():
        raise FileNotFoundError(f"noise directory not found: {noise_dir}")
    prefixes = tuple(allowed_prefixes)
    names = [
        entry.name
        for entry in os.scandir(noise_dir)
        if entry.is_file()
        and entry.name.lower().endswith((".wav", ".flac"))
        and entry.name.startswith(prefixes)
    ]
    names.sort()
    return [noise_dir / name for name in names[:max_files]]


def load_aishell1_splits(
    root: Path,
    *,
    train_speakers: int = 60,
    val_speakers: int = 15,
    max_utts_per_speaker: int = 8,
) -> dict[str, list[Path]]:
    """Load public AISHELL-1 Mandarin audio paths with strictly disjoint train/val speakers."""
    root = Path(root)
    candidate = root / "data_aishell" / "wav" / "train"
    wav_root = candidate if candidate.is_dir() else root
    if not wav_root.is_dir():
        raise FileNotFoundError(f"AISHELL-1 directory not found: {root}")

    speaker_dirs = sorted(p for p in wav_root.iterdir() if p.is_dir())
    needed = train_speakers + val_speakers
    if len(speaker_dirs) < needed:
        raise ValueError(
            f"expected at least {needed} speaker directories in {wav_root}, found {len(speaker_dirs)}"
        )

    def _collect(dirs: Sequence[Path]) -> list[Path]:
        paths: list[Path] = []
        for spk_dir in dirs:
            wavs = sorted(
                p
                for p in spk_dir.iterdir()
                if p.is_file() and p.suffix.lower() in (".wav", ".flac")
            )
            paths.extend(wavs[:max_utts_per_speaker])
        return paths

    return {
        "train": _collect(speaker_dirs[:train_speakers]),
        "val": _collect(speaker_dirs[train_speakers:needed]),
    }


def load_public_prefixed_audio_paths(
    audio_dir: Path,
    *,
    allowed_prefixes: Sequence[str] = PUBLIC_SPEECH_PREFIXES,
    max_files: int = 500,
) -> list[Path]:
    """Collect public WAV/FLAC paths strictly matching ``allowed_prefixes``."""
    return load_public_noise_paths(
        audio_dir, allowed_prefixes=allowed_prefixes, max_files=max_files
    )


def load_mcvampire_driving_noise(
    archive_path: Path,
    *,
    speeds_kph: Sequence[int] = (30, 40, 60, 70, 80, 90, 110, 120, 140, 150),
    target_rate: int = 16000,
) -> dict[int, Real]:
    """Load selected synchronized 14-mic In-Car McVAMPIRE driving noise tracks at 16 kHz."""
    from download_mcvampire import verify_archive

    archive_path = Path(archive_path)
    verify_archive(archive_path)
    driving_noise: dict[int, Real] = {}
    with ZipFile(archive_path) as zf:
        for speed in speeds_kph:
            raw_noise = read_driving_noise(zf, speed_kph=int(speed))
            driving_noise[int(speed)] = np.ascontiguousarray(
                resample_poly(raw_noise, target_rate, MCVAMPIRE_RATE_HZ, axis=-1),
                dtype=np.float64,
            )
    return driving_noise


def _resample_fir_taps(rirs: Real, src_rate: int, dst_rate: int) -> Real:
    """Convert discrete FIR impulse weights preserving DC digital transfer gain."""
    converted = resample_poly(rirs, dst_rate, src_rate, axis=-1)
    return np.ascontiguousarray(converted * (src_rate / dst_rate), dtype=np.float64)


def load_mcvampire_eval_assets(
    archive_path: Path,
    *,
    speeds_kph: Sequence[int] = (50, 100, 130),
    target_rate: int = 16000,
) -> McVampireEvalAssets:
    """Load verified In-Car McVAMPIRE V1.0 measured RIRs and real driving noise at 16 kHz."""
    from download_mcvampire import verify_archive

    archive_path = Path(archive_path)
    verify_archive(archive_path)

    speaker_rirs: dict[str, Real] = {}
    mouth_rirs: dict[int, Real] = {}
    mouth_positions_m: dict[int, Real] = {}
    microphones_m: Real | None = None
    driving_noise: dict[int, Real] = {}

    with ZipFile(archive_path) as zf:
        responses: list[MeasuredResponse] = list(iter_responses(zf))
        if responses:
            microphones_m = np.ascontiguousarray(responses[0].microphones_m, dtype=np.float64)
        for resp in responses:
            if resp.mouth_angle_deg is None:
                # Built-in loudspeakers: ir/ir_ls1.wav .. ir/ir_ls6.wav
                stem = Path(resp.member).stem  # ir_ls5
                ls_num = stem.removeprefix("ir_ls")
                speaker_rirs[f"LS{ls_num}"] = _resample_fir_taps(
                    resp.rirs, MCVAMPIRE_RATE_HZ, target_rate
                )
            elif resp.mouth_angle_deg == 0:
                stem = Path(resp.member).stem  # ir_mouth_pos1_0
                seat_idx = int(stem.removeprefix("ir_mouth_pos").split("_")[0])
                mouth_rirs[seat_idx] = _resample_fir_taps(resp.rirs, MCVAMPIRE_RATE_HZ, target_rate)
                mouth_positions_m[seat_idx] = np.ascontiguousarray(resp.source_m, dtype=np.float64)
        for speed in speeds_kph:
            raw_noise = read_driving_noise(zf, speed_kph=int(speed))
            driving_noise[int(speed)] = np.ascontiguousarray(
                resample_poly(raw_noise, target_rate, MCVAMPIRE_RATE_HZ, axis=-1),
                dtype=np.float64,
            )

    return McVampireEvalAssets(
        sample_rate_hz=target_rate,
        speaker_rirs=speaker_rirs,
        mouth_rirs=mouth_rirs,
        driving_noise=driving_noise,
        microphones_m=microphones_m,
        mouth_positions_m=mouth_positions_m,
    )
