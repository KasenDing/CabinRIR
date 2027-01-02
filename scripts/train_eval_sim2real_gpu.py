"""Train identical neural + adaptive AEC & beamforming models and evaluate on real in-car data.

Trains identically configured model families on matched multi-vehicle synthetic
corpora (Shoebox ISM vs. Pure CPU GA vs. CabinRIR Hybrid) using disjoint public
LibriSpeech training speakers, then evaluates zero-shot on:
  1. Real In-Car McVAMPIRE AEC (Mercedes V-Class measured RIRs + real driving noise
     + held-out LibriSpeech speakers): ERLE, Seg-ERLE, SDR, SI-SDR, ΔSI-SDR, PESQ-WB.
  2. Real Recorded Hardware AEC (Microsoft AEC-Challenge aligned real mic/ref pairs):
     Real ERLE, Seg-ERLE, and semi-synthetic double-talk SDR, SI-SDR, PESQ-WB.
  3. Real In-Car McVAMPIRE 4-Mic Beamforming (M1-M4 overhead array + real driving
     noise + competing passenger + held-out LibriSpeech speakers): SIR, ΔSIR, ΔSNR,
     SI-SDR, PESQ-WB, and Whisper English WER.
  4. Optional Real Live In-Car Multi-Mic Recordings (AISHELL-5 Dev, real electric
     hybrid car): Whisper multilingual CER on real 4-channel in-car driving speech.

All checkpoints, metrics, and reports are written strictly outside Git.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from _speech_ml.corpus import CorpusManifest, GeneratorName
from _speech_ml.datasets import (
    McVampireEvalAssets,
    RealAECPair,
    SpeechUtterance,
    load_aec_challenge_real_pairs,
    load_aishell1_splits,
    load_librispeech_splits,
    load_mcvampire_driving_noise,
    load_mcvampire_eval_assets,
    load_public_noise_paths,
    load_public_prefixed_audio_paths,
    read_audio_mono_16k,
    read_audio_segment_16k,
)
from _speech_ml.metrics import (
    bss_sir_sdr,
    char_error_rate,
    erle_db,
    paired_summary,
    pesq_wb,
    sdr_db,
    segmental_erle_db,
    si_sdr_db,
    snr_db,
    word_error_rate,
)
from _speech_ml.models import (
    AdaptiveNLMSAEC,
    build_neural_aec_net,
    build_neural_mask_beamformer,
    build_target_conditioned_mvdr_net,
    estimate_gcc_phat_tdoa,
    geometric_mvdr_beamform,
    geometric_tdoa_seconds,
    rir_energy_prior,
    steered_delay_and_sum,
)
from _speech_ml.trainer import (
    AECTrainConfig,
    BFTrainConfig,
    train_neural_aec_model,
    train_neural_bf_model,
)
from numpy.typing import NDArray

from cabinrir.augmentation import (
    sample_nonlinear_playback,
    synthesize_aec_mixture,
    synthesize_beamforming_mixture,
)
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5

Real = NDArray[np.float64]


def _make_measured_rir_tensor(rirs: Real, rate: int, label: str) -> RIRTensor:
    """Wrap measured [S, R, L] impulse responses in RIRTensor for augmentation helpers."""
    s, r, _ = rirs.shape
    return RIRTensor(
        rirs=rirs.astype(np.float32),
        sample_rate_hz=rate,
        metadata={
            "cabin_spec": {"body_class": label},
            "material_spec": {"type": "measured_vehicle"},
            "seed": 0,
            "solver_version": "measured",
            "direction": "forward",
            "c0": 343.0,
            "crossover_hz": None,
            "source_positions": [[float(i), 0.0, 0.5] for i in range(s)],
            "receiver_positions": [[0.5, float(j), 1.2] for j in range(r)],
        },
    )


def _crop_exact(wave: Real, length: int) -> Real:
    if len(wave) >= length:
        return wave[:length].copy()
    return np.pad(wave, (0, length - len(wave)))


def _norm_rms(wave: Real, target: float = 0.08) -> Real:
    rms = float(np.sqrt(np.mean(wave**2)))
    return wave if rms < 1e-8 else wave * (target / rms)


def _eval_aec_models_on_mcvampire(
    assets: McVampireEvalAssets,
    test_utts: Sequence[SpeechUtterance],
    aec_processors: dict[str, Any],
    *,
    n_single: int = 32,
    n_double: int = 32,
    clip_samples: int = 48000,
    seed: int = 2027,
) -> dict[str, dict[str, list[float]]]:
    """Evaluate all AEC models on identical held-out McVAMPIRE + real driving noise test cases."""
    rng = np.random.default_rng(seed)
    rate = assets.sample_rate_hz
    waves = [
        _norm_rms(_crop_exact(read_audio_mono_16k(u.audio_path), clip_samples)) for u in test_utts
    ]
    ls_keys = ("LS5", "LS6")
    speeds = sorted(assets.driving_noise)
    front_mics = (0, 1, 2, 3)

    single_cases: list[tuple[Real, Real, Real]] = []  # (mic_mix, far_ref, echo_ref)
    for i in range(n_single):
        ls = ls_keys[i % len(ls_keys)]
        mic_idx = front_mics[i % len(front_mics)]
        spd = speeds[i % len(speeds)]
        far = waves[i % len(waves)][None, :]
        echo_t = _make_measured_rir_tensor(assets.speaker_rirs[ls][None, :, :], rate, "mcvampire")
        pb = sample_nonlinear_playback(1, seed=seed + i)
        mix = synthesize_aec_mixture(
            echo_t,
            far,
            sample_rate_hz=rate,
            seed=seed + 100 + i,
            playback=pb,
            noise=assets.driving_noise[spd],
            noise_sample_rate_hz=rate,
            snr_db=20.0,
        )
        single_cases.append((mix.mic_mix[mic_idx], mix.farend_ref[0], mix.echo_mic[mic_idx]))

    double_cases: list[tuple[Real, Real, Real]] = []  # (mic_mix, far_ref, nearend_ref)
    for i in range(n_double):
        ls = ls_keys[i % len(ls_keys)]
        seat = (i % 4) + 1  # seats 1..4 (front & row 2)
        mic_idx = front_mics[i % len(front_mics)]
        spd = speeds[i % len(speeds)]
        far = waves[(i * 2) % len(waves)][None, :]
        near = waves[(i * 2 + 1) % len(waves)][None, :]
        echo_t = _make_measured_rir_tensor(assets.speaker_rirs[ls][None, :, :], rate, "mcvampire")
        near_t = _make_measured_rir_tensor(assets.mouth_rirs[seat][None, :, :], rate, "mcvampire")
        pb = sample_nonlinear_playback(1, seed=seed + 500 + i)
        mix = synthesize_aec_mixture(
            echo_t,
            far,
            sample_rate_hz=rate,
            seed=seed + 600 + i,
            nearend_rir=near_t,
            nearend_dry=near,
            ser_db=float(rng.choice([-3.0, 0.0, 3.0])),
            playback=pb,
            noise=assets.driving_noise[spd],
            noise_sample_rate_hz=rate,
            snr_db=15.0,
        )
        double_cases.append((mix.mic_mix[mic_idx], mix.farend_ref[0], mix.nearend_mic[mic_idx]))

    out: dict[str, dict[str, list[float]]] = {}
    for name, fn in aec_processors.items():
        erles, seg_erles, sdrs, sisdrs, d_sisdrs, pesqs = [], [], [], [], [], []
        for mic, far, echo_ref in single_cases:
            est = np.asarray(fn(mic, far), dtype=np.float64)
            erles.append(erle_db(echo_ref, est))
            seg_erles.append(segmental_erle_db(echo_ref, est))
        for mic, far, near_ref in double_cases:
            est = np.asarray(fn(mic, far), dtype=np.float64)
            sdrs.append(sdr_db(near_ref, est))
            s_out = si_sdr_db(near_ref, est)
            s_in = si_sdr_db(near_ref, mic)
            sisdrs.append(s_out)
            d_sisdrs.append(s_out - s_in)
            try:
                pesqs.append(pesq_wb(near_ref, est, sample_rate_hz=rate))
            except Exception:
                pass
        out[name] = {
            "erle_db": erles,
            "seg_erle_db": seg_erles,
            "sdr_db": sdrs,
            "si_sdr_db": sisdrs,
            "delta_si_sdr_db": d_sisdrs,
            "pesq_wb": pesqs,
        }
    return out


def _eval_aec_models_on_real_aec_challenge(
    pairs: Sequence[RealAECPair],
    test_utts: Sequence[SpeechUtterance],
    aec_processors: dict[str, Any],
    *,
    max_single: int = 40,
    max_double: int = 40,
    clip_samples: int = 64000,
) -> dict[str, dict[str, list[float]]]:
    """Evaluate AEC models on verified time-aligned public Microsoft AEC-Challenge recordings."""
    rate = 16000
    real_clips: list[tuple[Real, Real]] = []
    for pair in pairs[: max(max_single, max_double)]:
        mic = read_audio_mono_16k(pair.mic_path, target_rate=rate)
        ref = read_audio_mono_16k(pair.ref_path, target_rate=rate)
        n = min(len(mic), len(ref), clip_samples)
        if n < 16000:
            continue
        mic, ref = mic[:n], ref[:n]
        if np.dot(mic, mic) < 1e-6 or np.dot(ref, ref) < 1e-6:
            continue
        real_clips.append((mic, ref))

    near_waves = [read_audio_mono_16k(u.audio_path, target_rate=rate) for u in test_utts]
    out: dict[str, dict[str, list[float]]] = {}
    for name, fn in aec_processors.items():
        erles, seg_erles, sdrs, sisdrs, d_sisdrs, pesqs = [], [], [], [], [], []
        for mic, ref in real_clips[:max_single]:
            est = np.asarray(fn(mic, ref), dtype=np.float64)
            erles.append(erle_db(mic, est))
            seg_erles.append(segmental_erle_db(mic, est))
        for i, (echo_real, ref) in enumerate(real_clips[:max_double]):
            n = len(echo_real)
            near = _crop_exact(near_waves[i % len(near_waves)], n)
            # Calibrate real hardware echo + held-out near-end speech to 0 dB SER.
            echo_rms = float(np.sqrt(np.mean(echo_real**2)))
            near_rms = float(np.sqrt(np.mean(near**2)))
            if near_rms < 1e-8:
                continue
            near = near * (echo_rms / near_rms)
            mix_dt = near + echo_real
            est = np.asarray(fn(mix_dt, ref), dtype=np.float64)
            sdrs.append(sdr_db(near, est))
            s_out = si_sdr_db(near, est)
            s_in = si_sdr_db(near, mix_dt)
            sisdrs.append(s_out)
            d_sisdrs.append(s_out - s_in)
            try:
                pesqs.append(pesq_wb(near, est, sample_rate_hz=rate))
            except Exception:
                pass
        out[name] = {
            "erle_db": erles,
            "seg_erle_db": seg_erles,
            "sdr_db": sdrs,
            "si_sdr_db": sisdrs,
            "delta_si_sdr_db": d_sisdrs,
            "pesq_wb": pesqs,
        }
    return out


def _eval_bf_models_on_mcvampire(
    assets: McVampireEvalAssets,
    test_utts: Sequence[SpeechUtterance],
    bf_processors: dict[str, Any],
    *,
    whisper_model: Any | None = None,
    n_cases: int = 32,
    seed: int = 3030,
) -> dict[str, dict[str, Any]]:
    """Evaluate 4-mic beamformers on real McVAMPIRE M1-M4 RIRs + real driving noise + WER."""
    rate = assets.sample_rate_hz
    speeds = sorted(assets.driving_noise)
    # 4 front overhead mics M1..M4
    m_idx = [0, 1, 2, 3]
    # Ordered seat pairs: driver (1) vs passenger (2) and row-2 (3, 4)
    seat_pairs = [(1, 2), (2, 1), (1, 3), (2, 4), (3, 1), (4, 2), (1, 4), (2, 3)]
    mic_pos = assets.microphones_m[m_idx] if assets.microphones_m is not None else None

    cases: list[tuple[Real, Real, Real, Real, Real, str]] = []
    for i in range(n_cases):
        tgt_utt = test_utts[i % len(test_utts)]
        itf_utt = test_utts[(i + len(test_utts) // 2) % len(test_utts)]
        tgt_w = _norm_rms(read_audio_mono_16k(tgt_utt.audio_path, target_rate=rate))
        n = min(len(tgt_w), 96000)  # up to 6 s full utterance for ASR WER
        tgt_w = tgt_w[:n]
        itf_w = _norm_rms(_crop_exact(read_audio_mono_16k(itf_utt.audio_path, target_rate=rate), n))

        t_seat, i_seat = seat_pairs[i % len(seat_pairs)]
        spd = speeds[i % len(speeds)]
        tgt_t = _make_measured_rir_tensor(
            assets.mouth_rirs[t_seat][None, m_idx, :], rate, "mcvampire"
        )
        itf_t = _make_measured_rir_tensor(
            assets.mouth_rirs[i_seat][None, m_idx, :], rate, "mcvampire"
        )
        nse = assets.driving_noise[spd][m_idx, :]

        if mic_pos is not None and assets.mouth_positions_m and t_seat in assets.mouth_positions_m:
            tdoa = geometric_tdoa_seconds(assets.mouth_positions_m[t_seat], mic_pos, ref_mic=0)
        else:
            tdoa = np.zeros(len(m_idx), dtype=np.float64)

        mix = synthesize_beamforming_mixture(
            tgt_t,
            tgt_w[None, :],
            sample_rate_hz=rate,
            seed=seed + i,
            interferer_rir=itf_t,
            interferer_dry=itf_w[None, :],
            sir_db=0.0,
            noise=nse,
            noise_sample_rate_hz=rate,
            snr_db=5.0,
        )
        cases.append(
            (
                mix.mic_mix,
                mix.target_mic,
                mix.interferer_mic,
                mix.noise_mic,
                tdoa,
                tgt_utt.transcript,
            )
        )

    results: dict[str, dict[str, Any]] = {}
    for name, fn in bf_processors.items():
        sirs, d_sirs, d_snrs, sisdrs, d_sisdrs, pesqs = [], [], [], [], [], []
        refs, hyps = [], []
        for mic_mix, tgt_mic, itf_mic, nse_mic, tdoa, transcript in cases:
            est = np.asarray(fn(mic_mix, tdoa, 0), dtype=np.float64)
            ref_tgt = tgt_mic[0]
            ref_itf = itf_mic[0]
            ref_nse = nse_mic[0]
            ref_mix = mic_mix[0]
            bss_out = bss_sir_sdr(ref_tgt, ref_itf, est)
            bss_in = bss_sir_sdr(ref_tgt, ref_itf, ref_mix)
            sirs.append(bss_out.sir_db)
            d_sirs.append(bss_out.sir_db - bss_in.sir_db)
            # Projection-based output SNR relative to reference noise component.
            t_proj = (
                float(np.dot(est, ref_tgt)) / (float(np.dot(ref_tgt, ref_tgt)) + 1e-12)
            ) * ref_tgt
            n_proj = (
                float(np.dot(est, ref_nse)) / (float(np.dot(ref_nse, ref_nse)) + 1e-12)
            ) * ref_nse
            snr_in = snr_db(ref_tgt, ref_nse)
            snr_out = (
                snr_db(t_proj, n_proj)
                if (np.dot(t_proj, t_proj) > 1e-12 and np.dot(n_proj, n_proj) > 1e-12)
                else snr_in
            )
            d_snrs.append(snr_out - snr_in)
            s_out = si_sdr_db(ref_tgt, est)
            s_in = si_sdr_db(ref_tgt, ref_mix)
            sisdrs.append(s_out)
            d_sisdrs.append(s_out - s_in)
            try:
                pesqs.append(pesq_wb(ref_tgt, est, sample_rate_hz=rate))
            except Exception:
                pass
            if whisper_model is not None:
                peak = float(np.max(np.abs(est)))
                audio_asr = (est / peak * 0.85 if peak > 1e-6 else est).astype(np.float32)
                dec = whisper_model.transcribe(audio_asr, language="en", fp16=True)
                refs.append(transcript)
                hyps.append(str(dec["text"]).strip())

        wer_val = word_error_rate(refs, hyps).rate if refs else None
        results[name] = {
            "sir_db": sirs,
            "delta_sir_db": d_sirs,
            "delta_snr_db": d_snrs,
            "si_sdr_db": sisdrs,
            "delta_si_sdr_db": d_sisdrs,
            "pesq_wb": pesqs,
            "wer": wer_val,
            "n_asr": len(refs),
        }
    return results


def _eval_aec_models_on_aishell5(
    aishell5_dir: Path,
    aec_processors: dict[str, Any],
    *,
    sessions: Sequence[str] | None = None,
    max_windows: int = 30,
    window_sec: float = 4.0,
    min_corr: float = 0.20,
) -> dict[str, dict[str, list[float]]] | None:
    """Evaluate AEC models on verified live in-car AISHELL-5 playback single-talk windows.

    Auto-discovers sessions containing ``DX01C01.wav``, ``DX05C01.wav``, ``DX06C01.wav``,
    and ``DX01C01.TextGrid`` (or uses ``sessions`` when given), selects ``window_sec``
    segments with zero active passenger speech, and verifies a causal ``+4..20 ms``
    acoustic/hardware lag with normalized correlation >= ``min_corr``.
    """
    import re

    if not aishell5_dir.is_dir():
        return None
    interval_re = re.compile(r'xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*"([^"]*)"')
    rate = 16000
    win = int(window_sec * rate)
    windows: list[tuple[Real, Real]] = []

    if sessions is None:
        session_dirs = sorted(p for p in aishell5_dir.iterdir() if p.is_dir())
    else:
        session_dirs = [aishell5_dir / sid for sid in sessions]
    eligible_dirs = [
        d
        for d in session_dirs
        if all(
            (d / name).is_file()
            for name in ("DX01C01.wav", "DX05C01.wav", "DX06C01.wav", "DX01C01.TextGrid")
        )
    ]
    if not eligible_dirs:
        return None

    for d in eligible_dirs:
        m_path, r5_path, r6_path, tg_path = (
            d / "DX01C01.wav",
            d / "DX05C01.wav",
            d / "DX06C01.wav",
            d / "DX01C01.TextGrid",
        )
        mic = read_audio_mono_16k(m_path, target_rate=rate)
        ref = 0.5 * (
            read_audio_mono_16k(r5_path, target_rate=rate)
            + read_audio_mono_16k(r6_path, target_rate=rate)
        )
        n = min(len(mic), len(ref))
        tg = tg_path.read_text(encoding="utf-8", errors="ignore")
        speech = [(float(a), float(b)) for a, b, txt in interval_re.findall(tg) if txt.strip()]

        found_session = 0
        for s0 in range(0, n - win, win):
            t0, t1 = s0 / rate, (s0 + win) / rate
            if any(not (b <= t0 or a >= t1) for a, b in speech):
                continue
            y = mic[s0 : s0 + win]
            x = ref[s0 : s0 + win]
            r_rms = float(np.sqrt(np.mean(x**2)))
            m_rms = float(np.sqrt(np.mean(y**2)))
            if r_rms < 5e-4 or m_rms < 1e-3:
                continue
            xc = x - np.mean(x)
            yc = y - np.mean(y)
            nfft = 1 << (win * 2 - 1).bit_length()
            cc = np.fft.irfft(np.fft.rfft(yc, nfft) * np.conj(np.fft.rfft(xc, nfft)), nfft)
            lag_lo, lag_hi = 64, 320
            seg = cc[lag_lo:lag_hi]
            corr = float(seg.max() / (np.linalg.norm(xc) * np.linalg.norm(yc) + 1e-12))
            if corr < min_corr:
                continue
            x_scaled = x * (m_rms / (r_rms + 1e-12))
            windows.append((y.copy(), x_scaled.copy()))
            found_session += 1
            if (
                found_session >= max_windows // max(len(eligible_dirs), 1) + 2
                or len(windows) >= max_windows
            ):
                break
        if len(windows) >= max_windows:
            break

    if not windows:
        return None

    out: dict[str, dict[str, list[float]]] = {}
    for name, fn in aec_processors.items():
        erles, seg_erles = [], []
        for y, x in windows:
            est = np.asarray(fn(y, x), dtype=np.float64)
            erles.append(erle_db(y, est))
            seg_erles.append(segmental_erle_db(y, est))
        out[name] = {"erle_db": erles, "seg_erle_db": seg_erles}
    return out


def _eval_bf_models_on_aishell5(
    aishell5_dir: Path,
    bf_processors: dict[str, Any],
    *,
    whisper_model: Any,
    max_utts: int = 48,
) -> dict[str, dict[str, Any]] | None:
    """Evaluate 4-mic beamformers on genuine live recorded AISHELL-5 in-car audio (CER)."""
    if not aishell5_dir.is_dir():
        return None
    import re

    interval_re = re.compile(r'xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*"([^"]*)"')
    segments: list[tuple[list[Path], float, float, str]] = []
    for session_dir in sorted(p for p in aishell5_dir.iterdir() if p.is_dir()):
        ch_files = [session_dir / f"DX0{i}C01.wav" for i in range(1, 5)]
        tg_path = session_dir / "DX01C01.TextGrid"
        if not (tg_path.is_file() and all(p.is_file() for p in ch_files)):
            continue
        content = tg_path.read_text(encoding="utf-8", errors="ignore")
        added = 0
        for xmin_s, xmax_s, txt in interval_re.findall(content):
            txt_clean = txt.strip()
            t0, t1 = float(xmin_s), float(xmax_s)
            if (
                not txt_clean
                or txt_clean.startswith("<")
                or len(txt_clean) < 4
                or (t1 - t0) < 1.5
                or (t1 - t0) > 8.0
            ):
                continue
            segments.append((ch_files, t0, t1, txt_clean))
            added += 1
            if added >= 4 or len(segments) >= max_utts:
                break
        if len(segments) >= max_utts:
            break

    if not segments:
        return None

    clips: list[tuple[Real, Real, int, str]] = []
    for ch_files, t0, t1, txt in segments:
        ch_arrs = [
            read_audio_segment_16k(p, start_seconds=t0, duration_seconds=t1 - t0, target_rate=16000)
            for p in ch_files
        ]
        min_l = min(len(a) for a in ch_arrs)
        if min_l < 16000:
            continue
        mic4 = np.stack([a[:min_l] for a in ch_arrs], axis=0)
        tdoa = estimate_gcc_phat_tdoa(mic4, sample_rate_hz=16000, ref_mic=0, max_tdoa_s=0.003)
        nearest_mic = int(np.argmin(tdoa))
        clips.append((mic4, tdoa, nearest_mic, txt))

    if not clips:
        return None

    out: dict[str, dict[str, Any]] = {}
    for name, fn in bf_processors.items():
        refs, hyps = [], []
        for mic4, tdoa, _nearest_mic, txt in clips:
            est = np.asarray(fn(mic4, tdoa, 0), dtype=np.float64)
            peak = float(np.max(np.abs(est)))
            audio_asr = (est / peak * 0.85 if peak > 1e-6 else est).astype(np.float32)
            dec = whisper_model.transcribe(audio_asr, language="zh", fp16=True)
            refs.append(txt)
            hyps.append(str(dec["text"]).strip())
        cer = char_error_rate(refs, hyps)
        out[name] = {
            "cer": cer.rate,
            "substitutions": cer.substitutions,
            "deletions": cer.deletions,
            "insertions": cer.insertions,
            "ref_chars": cer.reference_units,
            "n_utts": len(refs),
        }
    return out


def _med(vals: Sequence[float]) -> str:
    return f"{float(np.median(vals)):.3f}" if vals else "—"


def _paired_str(cand: Sequence[float], base: Sequence[float], *, seed: int = 0) -> str:
    if not cand or len(cand) != len(base):
        return "—"
    p = paired_summary(cand, base, seed=seed)
    return f"{p.median_delta:+.3f} [{p.ci95_low:+.3f}, {p.ci95_high:+.3f}] ({p.wins}/{p.n})"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--librispeech-dir", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path, required=True)
    parser.add_argument("--mcvampire-zip", type=Path, required=True)
    parser.add_argument("--aec-farend-dir", type=Path, required=True)
    parser.add_argument("--aishell5-dir", type=Path, default=None)
    parser.add_argument("--aishell5-eval-dir", type=Path, default=None)
    parser.add_argument("--aishell1-dir", type=Path, default=None)
    parser.add_argument("--aishell3-dir", type=Path, default=None)
    parser.add_argument(
        "--use-mcvampire-train-noise",
        action="store_true",
        help="Include disjoint McVAMPIRE speeds (30,40,60..150 km/h; excluding eval 50/100/130) in BF training",
    )
    parser.add_argument(
        "--blind-bf",
        action="store_true",
        help="Train unconditioned blind NeuralMaskBeamformer instead of TargetConditionedMVDRNet",
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--train-examples", type=int, default=1600)
    parser.add_argument("--val-examples", type=int, default=200)
    parser.add_argument("--whisper-en", type=str, default="base.en")
    parser.add_argument("--whisper-multi", type=str, default="small")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume-checkpoints",
        action="store_true",
        help="Reuse existing trained checkpoints in work-dir/checkpoints if present",
    )
    args = parser.parse_args(argv)

    import torch
    import whisper

    t_start = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    manifest = CorpusManifest.load(args.manifest)
    corpus_root = args.manifest.parent
    generators: tuple[GeneratorName, ...] = manifest.generators

    print(
        "[1/6] Loading public speech (English + optional Mandarin), noise, McVAMPIRE, and AEC-Challenge...",
        flush=True,
    )
    ls_splits = load_librispeech_splits(
        args.librispeech_dir, train_speakers=24, val_speakers=8, test_speakers=8
    )
    train_speech = [read_audio_mono_16k(u.audio_path) for u in ls_splits["train"][:350]]
    val_speech = [read_audio_mono_16k(u.audio_path) for u in ls_splits["val"][:90]]

    zh_train_count = 0
    zh_val_count = 0
    if args.aishell1_dir is not None and args.aishell1_dir.is_dir():
        a1 = load_aishell1_splits(
            args.aishell1_dir, train_speakers=60, val_speakers=15, max_utts_per_speaker=6
        )
        zh_tr = [read_audio_mono_16k(p) for p in a1["train"][:280]]
        zh_va = [read_audio_mono_16k(p) for p in a1["val"][:70]]
        train_speech.extend(zh_tr)
        val_speech.extend(zh_va)
        zh_train_count += len(zh_tr)
        zh_val_count += len(zh_va)
    if args.aishell3_dir is not None and args.aishell3_dir.is_dir():
        a3_paths = load_public_prefixed_audio_paths(
            args.aishell3_dir, allowed_prefixes=("aishell3_",), max_files=240
        )
        zh_tr3 = [read_audio_mono_16k(p) for p in a3_paths[:180]]
        zh_va3 = [read_audio_mono_16k(p) for p in a3_paths[180:220]]
        train_speech.extend(zh_tr3)
        val_speech.extend(zh_va3)
        zh_train_count += len(zh_tr3)
        zh_val_count += len(zh_va3)

    noise_paths = load_public_noise_paths(args.noise_dir, max_files=140)
    noise_waves = [
        w
        for p in noise_paths
        if (w := read_audio_mono_16k(p, max_seconds=12.0)).size >= 16000
        and float(np.sqrt(np.mean(w**2))) > 1e-4
    ][:100]
    mcvampire = load_mcvampire_eval_assets(args.mcvampire_zip, speeds_kph=(50, 100, 130))
    multich_train_noise: list[Real] | None = None
    if args.use_mcvampire_train_noise:
        # Strictly disjoint speeds from evaluation (50, 100, 130 km/h held out).
        train_noise_map = load_mcvampire_driving_noise(
            args.mcvampire_zip,
            speeds_kph=(30, 40, 60, 70, 80, 90, 110, 120, 140, 150),
            target_rate=16000,
        )
        multich_train_noise = [train_noise_map[s] for s in sorted(train_noise_map)]
    aec_real_pairs = load_aec_challenge_real_pairs(args.aec_farend_dir, max_items=60)
    print(
        f"Loaded train_utts={len(train_speech)} (zh={zh_train_count}), "
        f"val_utts={len(val_speech)} (zh={zh_val_count}), "
        f"test_utts={len(ls_splits['test'])}, public_noise={len(noise_waves)}, "
        f"mcv_train_speeds={len(multich_train_noise) if multich_train_noise else 0}, "
        f"aec_real_pairs={len(aec_real_pairs)}",
        flush=True,
    )

    aec_cfg = AECTrainConfig(
        n_train_examples=args.train_examples,
        n_val_examples=args.val_examples,
        epochs=args.epochs,
        seed=args.seed,
    )
    bf_cfg = BFTrainConfig(
        n_train_examples=args.train_examples,
        n_val_examples=args.val_examples,
        epochs=args.epochs,
        seed=args.seed,
        conditioned=not args.blind_bf,
    )
    dev = torch.device(args.device)

    print(
        f"[2/6] Training identical NeuralAECNet & AdaptiveNLMSAEC across {list(generators)}...",
        flush=True,
    )
    aec_processors: dict[str, Any] = {
        "unprocessed": lambda mic, _far: mic,
    }
    train_logs: dict[str, Any] = {"aec": {}, "bf": {}}
    for gen in generators:
        # Adaptive NLMS prior pooled from train split.
        train_echo_entries = [
            e
            for e in manifest.entries
            if e.split == "train" and e.generator == gen and e.task_role == "echo_speaker_to_mic"
        ]
        rirs_list = [load_hdf5(corpus_root / e.relative_path).rirs for e in train_echo_entries]
        taps_len = 512
        pooled = np.zeros(taps_len, dtype=np.float64)
        for r in rirs_list:
            flat = r.reshape(-1, r.shape[-1]).astype(np.float64)
            pk = np.max(np.abs(flat), axis=1, keepdims=True)
            take = min(taps_len, r.shape[-1])
            pooled[:take] += np.mean((flat[:, :take] / np.where(pk > 0, pk, 1.0)) ** 2, axis=0)
        weights = rir_energy_prior(np.sqrt(pooled / len(rirs_list))[None, :], taps_len)[0]
        nlms = AdaptiveNLMSAEC(filter_len=taps_len, tap_prior=weights)
        aec_processors[f"nlms:{gen}"] = lambda mic, far, m=nlms: m.process(mic, far).estimate

        ckpt = args.work_dir / "checkpoints" / f"neural_aec_{gen}.pt"
        if args.resume_checkpoints and ckpt.is_file():
            net = build_neural_aec_net(hidden_dim=aec_cfg.hidden_dim).to(dev)
            net.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
            net.eval()
            train_logs["aec"][gen] = "resumed"
            print(f"  NeuralAECNet[{gen}] loaded from {ckpt}", flush=True)
        else:
            net, log = train_neural_aec_model(
                manifest,
                corpus_root,
                gen,
                train_speech,
                val_speech,
                noise_waves,
                config=aec_cfg,
                device=args.device,
                checkpoint_path=ckpt,
            )
            train_logs["aec"][gen] = log["best_val_loss"]
            print(f"  NeuralAECNet[{gen}] best_val_loss={log['best_val_loss']:.4f}", flush=True)

        def _make_aec_fn(model: Any) -> Any:
            def _run(mic: Real, far: Real) -> Real:
                with torch.no_grad():
                    m_t = torch.from_numpy(mic.astype(np.float32))[None, :].to(dev)
                    f_t = torch.from_numpy(far.astype(np.float32))[None, :].to(dev)
                    return model(m_t, f_t)[0].cpu().numpy().astype(np.float64)

            return _run

        aec_processors[f"neural:{gen}"] = _make_aec_fn(net)

    bf_label = "target_mvdr" if bf_cfg.conditioned else "neural_mvdr"
    print(
        f"[3/6] Training identical 4-mic {bf_label} across {list(generators)}...",
        flush=True,
    )
    bf_processors: dict[str, Any] = {
        "unprocessed_ch0": lambda mic4, _tdoa, _ref: mic4[0],
        "delay_sum_naive": lambda mic4, _tdoa, _ref: mic4.mean(axis=0),
        "delay_sum_steered": lambda mic4, tdoa, _ref: steered_delay_and_sum(
            mic4, tdoa, sample_rate_hz=16000
        ),
        "geometric_mvdr": lambda mic4, tdoa, ref: geometric_mvdr_beamform(
            mic4, tdoa, sample_rate_hz=16000, ref_mic=ref
        ),
    }
    for gen in generators:
        ckpt = args.work_dir / "checkpoints" / f"{bf_label}_{gen}.pt"
        if args.resume_checkpoints and ckpt.is_file():
            if bf_cfg.conditioned:
                net = build_target_conditioned_mvdr_net(
                    n_mics=bf_cfg.n_mics,
                    hidden_dim=bf_cfg.hidden_dim,
                    sample_rate_hz=bf_cfg.sample_rate_hz,
                ).to(dev)
            else:
                net = build_neural_mask_beamformer(
                    n_mics=bf_cfg.n_mics, hidden_dim=bf_cfg.hidden_dim
                ).to(dev)
            net.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
            net.eval()
            train_logs["bf"][gen] = "resumed"
            print(f"  {bf_label}[{gen}] loaded from {ckpt}", flush=True)
        else:
            net, log = train_neural_bf_model(
                manifest,
                corpus_root,
                gen,
                train_speech,
                val_speech,
                noise_waves,
                config=bf_cfg,
                device=args.device,
                checkpoint_path=ckpt,
                multich_noise_waves=multich_train_noise,
            )
            train_logs["bf"][gen] = log["best_val_loss"]
            print(
                f"  {bf_label}[{gen}] best_val_loss={log['best_val_loss']:.4f}",
                flush=True,
            )

        def _make_bf_fn(model: Any, *, is_cond: bool) -> Any:
            def _run(mic4: Real, tdoa: Real, ref_mic: int) -> Real:
                with torch.no_grad():
                    x_t = torch.from_numpy(mic4.astype(np.float32))[None, :, :].to(dev)
                    if is_cond:
                        td_t = torch.from_numpy(tdoa.astype(np.float32))[None, :].to(dev)
                        return (
                            model(x_t, td_t, output_ref_mic=ref_mic)[0]
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                    return model(x_t)[0].cpu().numpy().astype(np.float64)

            return _run

        bf_processors[f"{bf_label}:{gen}"] = _make_bf_fn(net, is_cond=bf_cfg.conditioned)

    print(
        "[4/6] Evaluating AEC models on In-Car McVAMPIRE & real Microsoft AEC-Challenge...",
        flush=True,
    )
    aec_mcv = _eval_aec_models_on_mcvampire(mcvampire, ls_splits["test"], aec_processors)
    aec_real = _eval_aec_models_on_real_aec_challenge(
        aec_real_pairs, ls_splits["test"], aec_processors
    )

    print(
        "[5/6] Evaluating 4-mic Beamforming models on McVAMPIRE (+ Whisper English WER)...",
        flush=True,
    )
    w_en = whisper.load_model(args.whisper_en, device=args.device)
    bf_mcv = _eval_bf_models_on_mcvampire(
        mcvampire, ls_splits["test"], bf_processors, whisper_model=w_en
    )

    aec_aishell5 = None
    bf_aishell5 = None
    aec_aishell5_eval = None
    bf_aishell5_eval = None
    w_zh = None
    if args.aishell5_dir is not None and args.aishell5_dir.is_dir():
        print(
            "[6/6] Evaluating live AISHELL-5 Dev AEC & 4-Mic BF (Whisper Chinese CER)...",
            flush=True,
        )
        aec_aishell5 = _eval_aec_models_on_aishell5(args.aishell5_dir, aec_processors)
        w_zh = whisper.load_model(args.whisper_multi, device=args.device)
        bf_aishell5 = _eval_bf_models_on_aishell5(
            args.aishell5_dir, bf_processors, whisper_model=w_zh
        )
    if args.aishell5_eval_dir is not None and args.aishell5_eval_dir.is_dir():
        print(
            "[6b/6] Evaluating held-out AISHELL-5 Eval1 AEC & 4-Mic BF (Whisper Chinese CER)...",
            flush=True,
        )
        aec_aishell5_eval = _eval_aec_models_on_aishell5(args.aishell5_eval_dir, aec_processors)
        if w_zh is None:
            w_zh = whisper.load_model(args.whisper_multi, device=args.device)
        bf_aishell5_eval = _eval_bf_models_on_aishell5(
            args.aishell5_eval_dir, bf_processors, whisper_model=w_zh
        )
    if aec_aishell5 is None and aec_aishell5_eval is None:
        print(
            "[6/6] AISHELL-5 directory not supplied; skipping live AISHELL-5 evaluation.",
            flush=True,
        )

    # Format complete honest report.
    elapsed = time.time() - t_start
    base_gen = generators[0]
    lines = [
        "# CabinRIR Real In-Car Speech ML Sim-to-Real Benchmark Report",
        "",
        f"Elapsed wall-clock: {elapsed:.1f} s. Python {platform.python_version()}, PyTorch {torch.__version__}.",
        f"Training vehicles (disjoint from test): `{list(manifest.train_vehicles)}`. "
        f"Bilingual speech pool: train={len(train_speech)} (Mandarin={zh_train_count}), val={len(val_speech)} (Mandarin={zh_val_count}). "
        f"BF model: `{bf_label}`.",
        "",
        "## 1. Real In-Car McVAMPIRE AEC (Measured RIRs + Real Driving Noise 50/100/130 km/h + Held-Out Speakers)",
        "",
        "| Model | ERLE (dB) | ΔERLE vs Shoebox | Seg-ERLE (dB) | DT SDR (dB) | ΔDT-SDR vs Shoebox | ΔSI-SDR (dB) | PESQ (WB) | ΔPESQ vs Shoebox |",
        "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for name, m in aec_mcv.items():
        fam = name.split(":")[0]
        base_key = f"{fam}:{base_gen}"
        has_pair = ":" in name and name != base_key and base_key in aec_mcv
        d_erle = _paired_str(m["erle_db"], aec_mcv[base_key]["erle_db"]) if has_pair else "—"
        d_sdr = _paired_str(m["sdr_db"], aec_mcv[base_key]["sdr_db"]) if has_pair else "—"
        d_pesq = _paired_str(m["pesq_wb"], aec_mcv[base_key]["pesq_wb"]) if has_pair else "—"
        lines.append(
            f"| {name} | {_med(m['erle_db'])} | {d_erle} | {_med(m['seg_erle_db'])} | "
            f"{_med(m['sdr_db'])} | {d_sdr} | {_med(m['delta_si_sdr_db'])} | "
            f"{_med(m['pesq_wb'])} | {d_pesq} |"
        )

    lines.extend(
        [
            "",
            "## 2. Real Recorded Hardware AEC (Microsoft AEC-Challenge Aligned Real Mic/Ref Pairs)",
            "",
            "| Model | Real ERLE (dB) | ΔERLE vs Shoebox | Seg-ERLE (dB) | DT SDR (dB) | ΔDT-SDR vs Shoebox | DT ΔSI-SDR (dB) | DT PESQ (WB) | ΔPESQ vs Shoebox |",
            "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for name, m in aec_real.items():
        fam = name.split(":")[0]
        base_key = f"{fam}:{base_gen}"
        has_pair = ":" in name and name != base_key and base_key in aec_real
        d_erle = _paired_str(m["erle_db"], aec_real[base_key]["erle_db"]) if has_pair else "—"
        d_sdr = _paired_str(m["sdr_db"], aec_real[base_key]["sdr_db"]) if has_pair else "—"
        d_pesq = _paired_str(m["pesq_wb"], aec_real[base_key]["pesq_wb"]) if has_pair else "—"
        lines.append(
            f"| {name} | {_med(m['erle_db'])} | {d_erle} | {_med(m['seg_erle_db'])} | "
            f"{_med(m['sdr_db'])} | {d_sdr} | {_med(m['delta_si_sdr_db'])} | "
            f"{_med(m['pesq_wb'])} | {d_pesq} |"
        )

    lines.extend(
        [
            "",
            "## 3. Real In-Car McVAMPIRE 4-Mic Beamforming (M1-M4 + 0 dB SIR + 5 dB Driving Noise + Whisper WER)",
            "",
            "| Model | SIR (dB) | ΔSIR (dB) | Paired ΔSIR vs Shoebox | ΔSNR (dB) | ΔSI-SDR (dB) | PESQ (WB) | WER |",
            "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, m in bf_mcv.items():
        base_key = f"{bf_label}:{base_gen}"
        delta = (
            _paired_str(m["delta_sir_db"], bf_mcv[base_key]["delta_sir_db"])
            if (name.startswith(f"{bf_label}:") and name != base_key and base_key in bf_mcv)
            else "—"
        )
        wer_s = f"{m['wer']:.2%}" if m["wer"] is not None else "—"
        lines.append(
            f"| {name} | {_med(m['sir_db'])} | {_med(m['delta_sir_db'])} | {delta} | "
            f"{_med(m['delta_snr_db'])} | {_med(m['delta_si_sdr_db'])} | {_med(m['pesq_wb'])} | {wer_s} |"
        )

    def _append_aishell5_aec(title: str, res: dict[str, dict[str, list[float]]] | None) -> None:
        if not res:
            return
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Model | Live Car ERLE (dB) | ΔERLE vs Shoebox | Seg-ERLE (dB) | Windows |",
                "| --- | ---: | --- | ---: | ---: |",
            ]
        )
        for name, m in res.items():
            fam = name.split(":")[0]
            base_key = f"{fam}:{base_gen}"
            delta = (
                _paired_str(m["erle_db"], res[base_key]["erle_db"])
                if (":" in name and name != base_key and base_key in res)
                else "—"
            )
            lines.append(
                f"| {name} | {_med(m['erle_db'])} | {delta} | {_med(m['seg_erle_db'])} | {len(m['erle_db'])} |"
            )

    def _append_aishell5_bf(title: str, res: dict[str, dict[str, Any]] | None) -> None:
        if not res:
            return
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Model | CER | S / D / I | Ref Chars | Utterances |",
                "| --- | ---: | --- | ---: | ---: |",
            ]
        )
        for name, m in res.items():
            lines.append(
                f"| {name} | {m['cer']:.2%} | {m['substitutions']}/{m['deletions']}/{m['insertions']} | "
                f"{m['ref_chars']} | {m['n_utts']} |"
            )

    _append_aishell5_aec(
        "4. Real Live In-Car AEC (AISHELL-5 Dev, Verified Playback Single-Talk Windows)",
        aec_aishell5,
    )
    _append_aishell5_bf(
        "5. Real Live In-Car 4-Mic Recordings (AISHELL-5 Dev, Chinese CER)",
        bf_aishell5,
    )
    _append_aishell5_aec(
        "6. Real Live In-Car AEC (AISHELL-5 Held-Out Eval1, Verified Playback Single-Talk Windows)",
        aec_aishell5_eval,
    )
    _append_aishell5_bf(
        "7. Real Live In-Car 4-Mic Recordings (AISHELL-5 Held-Out Eval1, Chinese CER)",
        bf_aishell5_eval,
    )

    md_text = "\n".join(lines) + "\n"
    report_md = args.work_dir / "sim2real_report.md"
    report_json = args.work_dir / "sim2real_report.json"
    report_md.write_text(md_text, encoding="utf-8")
    payload = {
        "train_logs": train_logs,
        "aec_mcvampire": aec_mcv,
        "aec_real_challenge": aec_real,
        "aec_aishell5_dev": aec_aishell5,
        "aec_aishell5_eval1": aec_aishell5_eval,
        "bf_mcvampire": bf_mcv,
        "bf_aishell5_dev": bf_aishell5,
        "bf_aishell5_eval1": bf_aishell5_eval,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": elapsed,
    }
    report_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report_md} and {report_json}", flush=True)
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
