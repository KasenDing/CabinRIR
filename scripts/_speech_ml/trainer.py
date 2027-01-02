"""Deterministic PyTorch GPU training loops for Neural AEC and Neural Mask MVDR.

Every RIR generator (``shoebox_ism``, ``cpu_ga``, ``cabinrir_hybrid``) trains the
exact same model architecture on the exact same dry speech, noise bank,
nonlinearity draws, and random seed—isolating the sim-to-real impact of the
acoustic RIR generator alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cabinrir.augmentation import (
    sample_echo_path_perturbation,
    sample_nonlinear_playback,
    synthesize_aec_mixture,
    synthesize_beamforming_mixture,
)
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5

from .corpus import CorpusManifest, GeneratorName
from .models import (
    build_neural_aec_net,
    build_neural_mask_beamformer,
    build_target_conditioned_mvdr_net,
    geometric_tdoa_seconds,
)

Real = NDArray[np.float64]


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for GPU neural training; install torch in an evaluation environment"
        ) from exc
    return torch


def _crop_or_pad(
    wave: Real, length: int, rng: np.random.Generator, *, require_active: bool = False
) -> Real:
    if len(wave) >= length:
        for _ in range(8 if require_active else 1):
            start = int(rng.integers(0, len(wave) - length + 1))
            seg = wave[start : start + length]
            if not require_active or float(np.sqrt(np.mean(seg**2))) > 1e-5:
                return seg.copy()
        # Deterministic fallback to peak-centered non-silent window.
        peak_i = int(np.argmax(np.abs(wave)))
        start = max(0, min(peak_i - length // 2, len(wave) - length))
        return wave[start : start + length].copy()
    out = np.zeros(length, dtype=np.float64)
    offset = int(rng.integers(0, length - len(wave) + 1))
    out[offset : offset + len(wave)] = wave
    return out


def _normalize_rms(wave: Real, target_rms: float = 0.08) -> Real:
    rms = float(np.sqrt(np.mean(wave**2)))
    if rms < 1e-8:
        return wave
    return wave * (target_rms / rms)


def _slice_single_source(tensor: RIRTensor, src_idx: int) -> RIRTensor:
    meta = dict(tensor.metadata)
    meta["source_positions"] = [tensor.metadata["source_positions"][src_idx]]
    return RIRTensor(
        rirs=tensor.rirs[src_idx : src_idx + 1].copy(),
        sample_rate_hz=tensor.sample_rate_hz,
        metadata=meta,
    )


def _slice_mics(tensor: RIRTensor, mic_indices: Sequence[int]) -> RIRTensor:
    idx = list(mic_indices)
    meta = dict(tensor.metadata)
    meta["receiver_positions"] = [tensor.metadata["receiver_positions"][i] for i in idx]
    return RIRTensor(
        rirs=tensor.rirs[:, idx, :].copy(),
        sample_rate_hz=tensor.sample_rate_hz,
        metadata=meta,
    )


def _mr_complex_stft_loss(
    torch: Any,
    est: Any,
    target: Any,
    *,
    norm_ref: Any | None = None,
    complex_weight: float = 0.6,
) -> Any:
    """Multi-resolution complex + magnitude STFT loss enforcing phase, polarity, and spectrum."""
    ref_wave = target if norm_ref is None else norm_ref
    loss = est.new_tensor(0.0)
    for n_fft, hop in ((256, 64), (512, 160), (1024, 256)):
        win = torch.hann_window(n_fft, device=est.device)
        e_spec = torch.stft(est, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        t_spec = torch.stft(target, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        r_mag = torch.abs(
            torch.stft(ref_wave, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        )
        e_mag = torch.abs(e_spec)
        t_mag = torch.abs(t_spec)
        denom = torch.norm(r_mag, p="fro", dim=(-2, -1)) + 1e-3
        sc = torch.norm(t_mag - e_mag, p="fro", dim=(-2, -1)) / denom
        log_l1 = torch.mean(torch.abs(torch.log1p(t_mag) - torch.log1p(e_mag)), dim=(-2, -1))
        c_diff = torch.abs(e_spec.real - t_spec.real) + torch.abs(e_spec.imag - t_spec.imag)
        c_scale = torch.mean(r_mag, dim=(-2, -1), keepdim=True).clamp(min=1e-3)
        complex_l1 = torch.mean(c_diff / c_scale, dim=(-2, -1))
        loss = loss + torch.mean(sc + log_l1 + complex_weight * complex_l1)
    return loss / 3.0


def _direct_sdr_loss(
    torch: Any,
    est: Any,
    target: Any,
    mask: Any | None = None,
    *,
    max_sdr_db: float = 25.0,
) -> Any:
    """Negative bounded reference-aligned SDR loss (penalizes gain & polarity/phase errors)."""
    tgt_e = torch.sum(target**2, dim=-1) + 1e-7
    err_e = torch.sum((target - est) ** 2, dim=-1) + 1e-7
    sdr = (10.0 * torch.log10(tgt_e / err_e)).clamp(min=-15.0, max=max_sdr_db)
    if mask is not None:
        if mask.sum() < 0.5:
            return est.new_tensor(0.0)
        return -torch.sum(sdr * mask) / (torch.sum(mask) + 1e-6)
    return -torch.mean(sdr)


def _active_frame_l1_loss(
    torch: Any, est: Any, target: Any, mask: Any, *, frame_len: int = 320
) -> Any:
    """Frame-energy-weighted L1 loss protecting near-end active speech frames in double-talk."""
    if mask.sum() < 0.5:
        return est.new_tensor(0.0)
    b, n = target.shape
    n_frames = n // frame_len
    if n_frames == 0:
        return est.new_tensor(0.0)
    e_f = est[:, : n_frames * frame_len].reshape(b, n_frames, frame_len)
    t_f = target[:, : n_frames * frame_len].reshape(b, n_frames, frame_len)
    # Weight frames proportional to normalized target RMS so active near-end frames dominate.
    t_rms = torch.sqrt(torch.mean(t_f**2, dim=-1) + 1e-8)  # [B, F]
    frame_w = 0.25 + 1.75 * (t_rms / (t_rms.mean(dim=-1, keepdim=True) + 1e-6)).clamp(0.0, 3.0)
    frame_err = torch.mean(torch.abs(e_f - t_f), dim=-1)  # [B, F]
    clip_l1 = torch.sum(frame_w * frame_err, dim=-1) / (torch.sum(frame_w, dim=-1) + 1e-6)
    clip_scale = torch.sqrt(torch.mean(target**2, dim=-1) + 1e-6)
    return torch.sum((clip_l1 / clip_scale) * mask) / (torch.sum(mask) + 1e-6)


def _si_sdr_loss(torch: Any, est: Any, target: Any, mask: Any | None = None) -> Any:
    """Negative SI-SDR loss over active target samples (clamped to prevent outlier domination)."""
    est_zm = est - est.mean(dim=-1, keepdim=True)
    tgt_zm = target - target.mean(dim=-1, keepdim=True)
    tgt_e = torch.sum(tgt_zm**2, dim=-1, keepdim=True) + 1e-7
    proj = (torch.sum(est_zm * tgt_zm, dim=-1, keepdim=True) / tgt_e) * tgt_zm
    noise = est_zm - proj
    val = (
        10.0
        * torch.log10((torch.sum(proj**2, dim=-1) + 1e-7) / (torch.sum(noise**2, dim=-1) + 1e-7))
    ).clamp(min=-15.0, max=25.0)
    if mask is not None:
        if mask.sum() < 0.5:
            return est.new_tensor(0.0)
        return -torch.sum(val * mask) / (torch.sum(mask) + 1e-6)
    return -torch.mean(val)


@dataclass(frozen=True)
class AECTrainConfig:
    """Deterministic training configuration shared identically across RIR generators."""

    sample_rate_hz: int = 16000
    clip_samples: int = 32000  # 2.0 s clips
    n_train_examples: int = 1200
    n_val_examples: int = 160
    epochs: int = 24
    batch_size: int = 16
    lr: float = 1.2e-3
    hidden_dim: int = 128
    seed: int = 42
    single_talk_prob: float = 0.30
    nearend_only_prob: float = 0.10
    nonlinear_prob: float = 0.85
    nonlinear_profile: str = "automotive_rich"
    echo_perturbation_prob: float = 0.70
    base_delay_ms_range: tuple[float, float] = (0.0, 12.0)


@dataclass(frozen=True)
class BFTrainConfig:
    """Deterministic 4-mic beamforming training configuration shared across generators."""

    n_mics: int = 4
    sample_rate_hz: int = 16000
    clip_samples: int = 32000  # 2.0 s clips
    n_train_examples: int = 1200
    n_val_examples: int = 160
    epochs: int = 24
    batch_size: int = 16
    lr: float = 1.2e-3
    hidden_dim: int = 128
    seed: int = 42
    conditioned: bool = True
    single_talker_prob: float = 0.25
    tdoa_jitter_ms: float = 0.05


def _load_generator_train_tensors(
    manifest: CorpusManifest,
    corpus_root: Path,
    generator: GeneratorName,
) -> tuple[list[RIRTensor], list[RIRTensor]]:
    echo_tensors = [
        load_hdf5(corpus_root / e.relative_path)
        for e in manifest.entries
        if e.split == "train" and e.generator == generator and e.task_role == "echo_speaker_to_mic"
    ]
    talk_tensors = [
        load_hdf5(corpus_root / e.relative_path)
        for e in manifest.entries
        if e.split == "train" and e.generator == generator and e.task_role == "talker_to_mic"
    ]
    if not echo_tensors or not talk_tensors:
        raise ValueError(f"missing train echo/talker RIR tensors for generator {generator!r}")
    return echo_tensors, talk_tensors


def build_synthetic_aec_dataset(
    echo_tensors: Sequence[RIRTensor],
    talk_tensors: Sequence[RIRTensor],
    speech_waves: Sequence[Real],
    noise_waves: Sequence[Real],
    *,
    n_examples: int,
    config: AECTrainConfig,
    seed: int,
) -> dict[str, NDArray[np.float32]]:
    """Pre-render deterministic AEC training/validation clips from one RIR generator."""
    rng = np.random.default_rng(seed)
    L = config.clip_samples
    rate = config.sample_rate_hz

    mics = np.empty((n_examples, L), dtype=np.float32)
    fars = np.empty((n_examples, L), dtype=np.float32)
    targets = np.empty((n_examples, L), dtype=np.float32)
    is_double = np.empty((n_examples,), dtype=np.float32)

    n_pairs = min(len(echo_tensors), len(talk_tensors))
    for i in range(n_examples):
        pair_idx = int(rng.integers(0, n_pairs))
        e_t = echo_tensors[pair_idx]
        t_t = talk_tensors[pair_idx]
        n_m = e_t.rirs.shape[1]
        spk_idx = int(rng.integers(0, e_t.rirs.shape[0]))
        mic_idx = int(rng.integers(0, n_m))
        e_single = _slice_single_source(e_t, spk_idx)

        far_raw = speech_waves[int(rng.integers(0, len(speech_waves)))]
        far = _normalize_rms(_crop_or_pad(far_raw, L, rng), float(rng.uniform(0.05, 0.14)))[None, :]

        playback = (
            sample_nonlinear_playback(
                1,
                seed=seed * 10000 + i,
                profile=(
                    "automotive_rich"
                    if config.nonlinear_profile == "automotive_rich"
                    else "default"
                ),
            )
            if rng.random() < config.nonlinear_prob
            else None
        )
        echo_pert = (
            sample_echo_path_perturbation(
                seed=seed * 10000 + 5000 + i,
                base_delay_ms_range=config.base_delay_ms_range,
            )
            if rng.random() < config.echo_perturbation_prob
            else None
        )

        # Build [n_m, L + 512] synchronized noise from public noise clips.
        nse_raw = noise_waves[int(rng.integers(0, len(noise_waves)))]
        nse_seg = _crop_or_pad(nse_raw, L + 512, rng, require_active=True)
        nse_mc = np.stack([np.roll(nse_seg, int(rng.integers(0, 64))) for _ in range(n_m)], axis=0)

        draw_u = rng.random()
        if draw_u < config.single_talk_prob:
            mix = synthesize_aec_mixture(
                e_single,
                far,
                sample_rate_hz=rate,
                seed=seed * 10000 + i,
                playback=playback,
                echo_perturbation=echo_pert,
                noise=nse_mc,
                noise_sample_rate_hz=rate,
                snr_db=float(rng.uniform(15.0, 30.0)),
            )
            m_raw = mix.mic_mix[mic_idx]
            scale = 0.08 / max(float(np.sqrt(np.mean(m_raw**2))), 1e-6)
            mics[i] = (m_raw * scale).astype(np.float32)
            fars[i] = _normalize_rms(mix.farend_ref[0], 0.08).astype(np.float32)
            targets[i] = 0.0
            is_double[i] = 0.0
        elif draw_u < config.single_talk_prob + config.nearend_only_prob:
            # Near-end single-talk (silent far-end): exact broadband pass-through target
            # prevents learning static band-limiting notches when RIRs are band-limited.
            near_raw = speech_waves[int(rng.integers(0, len(speech_waves)))]
            near = _normalize_rms(
                _crop_or_pad(near_raw, L, rng, require_active=True),
                float(rng.uniform(0.05, 0.14)),
            )
            nse_1 = _crop_or_pad(nse_raw, L, rng, require_active=True)
            nse_gain = (
                float(np.sqrt(np.mean(near**2)))
                / (float(np.sqrt(np.mean(nse_1**2))) + 1e-8)
                * (10.0 ** (-float(rng.uniform(14.0, 28.0)) / 20.0))
            )
            m_raw = near + nse_gain * nse_1
            scale = 0.08 / max(float(np.sqrt(np.mean(m_raw**2))), 1e-6)
            mics[i] = (m_raw * scale).astype(np.float32)
            fars[i] = 0.0
            targets[i] = (m_raw * scale).astype(np.float32)
            is_double[i] = 1.0
        else:
            talk_idx = int(rng.integers(0, t_t.rirs.shape[0]))
            t_single = _slice_single_source(t_t, talk_idx)
            near_raw = speech_waves[int(rng.integers(0, len(speech_waves)))]
            near = _normalize_rms(
                _crop_or_pad(near_raw, L, rng, require_active=True),
                float(rng.uniform(0.05, 0.14)),
            )[None, :]
            mix = synthesize_aec_mixture(
                e_single,
                far,
                sample_rate_hz=rate,
                seed=seed * 10000 + i,
                nearend_rir=t_single,
                nearend_dry=near,
                ser_db=float(rng.uniform(-6.0, 12.0)),
                playback=playback,
                echo_perturbation=echo_pert,
                noise=nse_mc,
                noise_sample_rate_hz=rate,
                snr_db=float(rng.uniform(10.0, 28.0)),
            )
            # Blend broadband dry near-end component on 30% of DT clips (identically across
            # all 3 generators) and preserve a gentle ambient noise floor in target so AEC
            # learns pure echo cancellation rather than a static low-frequency high-pass notch.
            m_near = mix.nearend_mic[mic_idx]
            if rng.random() < 0.30:
                dry_scaled = near[0] * (
                    float(np.sqrt(np.mean(m_near**2)))
                    / (float(np.sqrt(np.mean(near[0] ** 2))) + 1e-8)
                )
                m_near = 0.5 * m_near + 0.5 * dry_scaled
                m_raw = m_near + mix.echo_mic[mic_idx] + mix.noise_mic[mic_idx]
            else:
                m_raw = mix.mic_mix[mic_idx]
            scale = 0.08 / max(float(np.sqrt(np.mean(m_raw**2))), 1e-6)
            mics[i] = (m_raw * scale).astype(np.float32)
            fars[i] = _normalize_rms(mix.farend_ref[0], 0.08).astype(np.float32)
            targets[i] = ((m_near + 0.35 * mix.noise_mic[mic_idx]) * scale).astype(np.float32)
            is_double[i] = 1.0

    return {"mic": mics, "far": fars, "target": targets, "is_double": is_double}


def build_synthetic_bf_dataset(
    talk_tensors: Sequence[RIRTensor],
    speech_waves: Sequence[Real],
    noise_waves: Sequence[Real],
    *,
    n_examples: int,
    config: BFTrainConfig,
    seed: int,
    multich_noise_waves: Sequence[Real] | None = None,
) -> dict[str, NDArray[np.float32]]:
    """Pre-render deterministic 4-mic beamforming training/validation clips with target TDOAs."""
    rng = np.random.default_rng(seed)
    L = config.clip_samples
    M = config.n_mics
    rate = config.sample_rate_hz

    eligible = [t for t in talk_tensors if t.rirs.shape[1] >= M and t.rirs.shape[0] >= 2]
    if not eligible:
        raise ValueError(f"no training talker RIR tensors have >= {M} mics and >= 2 seats")

    mics = np.empty((n_examples, M, L), dtype=np.float32)
    targets = np.empty((n_examples, L), dtype=np.float32)
    target_tdoas = np.zeros((n_examples, M), dtype=np.float32)

    for i in range(n_examples):
        t_t = eligible[int(rng.integers(0, len(eligible)))]
        n_seats, total_mics, _ = t_t.rirs.shape
        if total_mics == M:
            mic_sub = list(range(M))
        else:
            start_m = int(rng.integers(0, total_mics - M + 1))
            mic_sub = list(range(start_m, start_m + M))
        t_sub = _slice_mics(t_t, mic_sub)

        seat_perm = rng.permutation(n_seats)
        tgt_seat, itf_seat = int(seat_perm[0]), int(seat_perm[1])
        tgt_rir = _slice_single_source(t_sub, tgt_seat)
        itf_rir = _slice_single_source(t_sub, itf_seat)

        src_pos = np.asarray(tgt_rir.metadata["source_positions"][0], dtype=np.float64)
        rec_pos = np.asarray(tgt_rir.metadata["receiver_positions"], dtype=np.float64)
        c0 = float(tgt_rir.metadata.get("c0", 343.0))
        tdoa = geometric_tdoa_seconds(src_pos, rec_pos, ref_mic=0, c0=c0)
        if config.tdoa_jitter_ms > 0.0:
            jitter = rng.normal(0.0, config.tdoa_jitter_ms * 1e-3, size=M)
            jitter[0] = 0.0
            tdoa = tdoa + jitter
        target_tdoas[i] = tdoa.astype(np.float32)

        s_tgt = _normalize_rms(
            _crop_or_pad(
                speech_waves[int(rng.integers(0, len(speech_waves)))],
                L,
                rng,
                require_active=True,
            )
        )[None, :]

        # Mix real multi-channel driving noise (when provided) with public mono noise clips.
        use_mc_noise = bool(multich_noise_waves) and (rng.random() < 0.55)
        if use_mc_noise:
            assert multich_noise_waves is not None
            mc_full = multich_noise_waves[int(rng.integers(0, len(multich_noise_waves)))]
            ch_avail, n_avail = mc_full.shape
            if ch_avail >= M and n_avail >= L + 64:
                ch_off = int(rng.integers(0, ch_avail - M + 1))
                t_off = int(rng.integers(0, n_avail - (L + 64) + 1))
                nse_mc = mc_full[ch_off : ch_off + M, t_off : t_off + L + 64].copy()
            else:
                use_mc_noise = False
        if not use_mc_noise:
            nse_raw = _crop_or_pad(
                noise_waves[int(rng.integers(0, len(noise_waves)))],
                L + 512,
                rng,
                require_active=True,
            )
            nse_mc = np.stack(
                [np.roll(nse_raw, int(rng.integers(0, 48))) for _ in range(M)], axis=0
            )

        single_talker = rng.random() < config.single_talker_prob
        if single_talker:
            mix = synthesize_beamforming_mixture(
                tgt_rir,
                s_tgt,
                sample_rate_hz=rate,
                seed=seed * 10000 + i,
                noise=nse_mc,
                noise_sample_rate_hz=rate,
                snr_db=float(rng.uniform(-2.0, 15.0)),
            )
        else:
            s_itf = _normalize_rms(
                _crop_or_pad(
                    speech_waves[int(rng.integers(0, len(speech_waves)))],
                    L,
                    rng,
                    require_active=True,
                )
            )[None, :]
            mix = synthesize_beamforming_mixture(
                tgt_rir,
                s_tgt,
                sample_rate_hz=rate,
                seed=seed * 10000 + i,
                interferer_rir=itf_rir,
                interferer_dry=s_itf,
                sir_db=float(rng.uniform(-3.0, 6.0)),
                noise=nse_mc,
                noise_sample_rate_hz=rate,
                snr_db=float(rng.uniform(0.0, 15.0)),
            )
        m_raw = mix.mic_mix
        scale = 0.08 / max(float(np.sqrt(np.mean(m_raw**2))), 1e-6)
        mics[i] = (m_raw * scale).astype(np.float32)
        targets[i] = (mix.target_mic[0] * scale).astype(np.float32)

    return {"mic": mics, "target": targets, "target_tdoa_s": target_tdoas}


def train_neural_aec_model(
    manifest: CorpusManifest,
    corpus_root: Path,
    generator: GeneratorName,
    train_speech: Sequence[Real],
    val_speech: Sequence[Real],
    noise_waves: Sequence[Real],
    *,
    config: AECTrainConfig,
    device: str = "cuda",
    checkpoint_path: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Train ``NeuralAECNet`` deterministically on one generator's training RIRs."""
    torch = _require_torch()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    echo_t, talk_t = _load_generator_train_tensors(manifest, corpus_root, generator)
    tr_data = build_synthetic_aec_dataset(
        echo_t,
        talk_t,
        train_speech,
        noise_waves,
        n_examples=config.n_train_examples,
        config=config,
        seed=config.seed,
    )
    va_data = build_synthetic_aec_dataset(
        echo_t,
        talk_t,
        val_speech,
        noise_waves,
        n_examples=config.n_val_examples,
        config=config,
        seed=config.seed + 999,
    )

    dev = torch.device(device)
    model = build_neural_aec_net(hidden_dim=config.hidden_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.epochs)

    tr_mic = torch.from_numpy(tr_data["mic"])
    tr_far = torch.from_numpy(tr_data["far"])
    tr_tgt = torch.from_numpy(tr_data["target"])
    tr_dt = torch.from_numpy(tr_data["is_double"])

    va_mic = torch.from_numpy(va_data["mic"])
    va_far = torch.from_numpy(va_data["far"])
    va_tgt = torch.from_numpy(va_data["target"])
    va_dt = torch.from_numpy(va_data["is_double"])

    best_val = float("inf")
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    gen_perm = torch.Generator().manual_seed(config.seed)

    for epoch in range(1, config.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_mic), generator=gen_perm)
        tr_loss_sum = 0.0
        steps = 0
        for start in range(0, len(tr_mic), config.batch_size):
            idx = perm[start : start + config.batch_size]
            mic = tr_mic[idx].to(dev)
            far = tr_far[idx].to(dev)
            tgt = tr_tgt[idx].to(dev)
            dt = tr_dt[idx].to(dev)

            est = model(mic, far)
            # Double-talk-aware balanced loss:
            # - Complex + magnitude MR-STFT strictly on double-talk clips enforces exact
            #   near-end phase, polarity, and broadband preservation without driving ST
            #   to infinite attenuation.
            # - Direct SDR + SI-SDR + active-frame L1 protect near-end preservation during DT.
            # - Bounded ST ERLE with residual noise floor (capped at 26 dB) achieves strong
            #   echo suppression without sacrificing double-talk near-end speech.
            dt_idx = dt > 0.5
            stft_dt = (
                _mr_complex_stft_loss(
                    torch, est[dt_idx], tgt[dt_idx], norm_ref=mic[dt_idx], complex_weight=0.6
                )
                if dt_idx.any()
                else est.new_tensor(0.0)
            )
            sdr_l = _direct_sdr_loss(torch, est, tgt, mask=dt, max_sdr_db=25.0)
            sisdr_l = _si_sdr_loss(torch, est, tgt, mask=dt)
            act_l1 = _active_frame_l1_loss(torch, est, tgt, mask=dt)
            st_mask = 1.0 - dt
            if st_mask.sum() > 0.5:
                est_pow = (est**2).mean(dim=-1)
                mic_pow = (mic**2).mean(dim=-1).clamp(min=1e-7)
                st_erle = (10.0 * torch.log10(mic_pow / (est_pow + 2e-4 * mic_pow))).clamp(
                    min=-5.0, max=26.0
                )
                st_erle_l = -torch.sum(st_erle * st_mask) / (st_mask.sum() + 1e-6) / 10.0
            else:
                st_erle_l = est.new_tensor(0.0)

            loss = stft_dt + 0.50 * act_l1 + 0.12 * sdr_l + 0.05 * sisdr_l + 0.55 * st_erle_l
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        va_loss_sum = 0.0
        va_steps = 0
        with torch.no_grad():
            for start in range(0, len(va_mic), config.batch_size):
                mic = va_mic[start : start + config.batch_size].to(dev)
                far = va_far[start : start + config.batch_size].to(dev)
                tgt = va_tgt[start : start + config.batch_size].to(dev)
                dt = va_dt[start : start + config.batch_size].to(dev)
                est = model(mic, far)
                dt_idx = dt > 0.5
                stft_v = (
                    _mr_complex_stft_loss(
                        torch, est[dt_idx], tgt[dt_idx], norm_ref=mic[dt_idx], complex_weight=0.6
                    )
                    if dt_idx.any()
                    else est.new_tensor(0.0)
                )
                sdr_v = _direct_sdr_loss(torch, est, tgt, mask=dt, max_sdr_db=25.0)
                st_mask = 1.0 - dt
                if st_mask.sum() > 0.5:
                    est_pow = (est**2).mean(dim=-1)
                    mic_pow = (mic**2).mean(dim=-1).clamp(min=1e-7)
                    st_erle = (10.0 * torch.log10(mic_pow / (est_pow + 2e-4 * mic_pow))).clamp(
                        min=-5.0, max=26.0
                    )
                    st_v = -torch.sum(st_erle * st_mask) / (st_mask.sum() + 1e-6) / 10.0
                else:
                    st_v = est.new_tensor(0.0)
                val_l = stft_v + 0.12 * sdr_v + 0.55 * st_v
                va_loss_sum += float(val_l.item())
                va_steps += 1
        val_loss = va_loss_sum / max(va_steps, 1)
        history.append(
            {"epoch": float(epoch), "train_loss": tr_loss_sum / max(steps, 1), "val_loss": val_loss}
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
    return model, {"best_val_loss": best_val, "history": history}


def train_neural_bf_model(
    manifest: CorpusManifest,
    corpus_root: Path,
    generator: GeneratorName,
    train_speech: Sequence[Real],
    val_speech: Sequence[Real],
    noise_waves: Sequence[Real],
    *,
    config: BFTrainConfig,
    device: str = "cuda",
    checkpoint_path: Path | None = None,
    multich_noise_waves: Sequence[Real] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Train 4-mic target-conditioned (or blind) Neural MVDR deterministically on one generator."""
    torch = _require_torch()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    _, talk_t = _load_generator_train_tensors(manifest, corpus_root, generator)
    tr_data = build_synthetic_bf_dataset(
        talk_t,
        train_speech,
        noise_waves,
        n_examples=config.n_train_examples,
        config=config,
        seed=config.seed,
        multich_noise_waves=multich_noise_waves,
    )
    va_data = build_synthetic_bf_dataset(
        talk_t,
        val_speech,
        noise_waves,
        n_examples=config.n_val_examples,
        config=config,
        seed=config.seed + 999,
        multich_noise_waves=multich_noise_waves,
    )

    dev = torch.device(device)
    if config.conditioned:
        model = build_target_conditioned_mvdr_net(
            n_mics=config.n_mics,
            hidden_dim=config.hidden_dim,
            sample_rate_hz=config.sample_rate_hz,
        ).to(dev)
    else:
        model = build_neural_mask_beamformer(n_mics=config.n_mics, hidden_dim=config.hidden_dim).to(
            dev
        )
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.epochs)

    tr_mic = torch.from_numpy(tr_data["mic"])
    tr_tgt = torch.from_numpy(tr_data["target"])
    tr_tdoa = torch.from_numpy(tr_data["target_tdoa_s"])
    va_mic = torch.from_numpy(va_data["mic"])
    va_tgt = torch.from_numpy(va_data["target"])
    va_tdoa = torch.from_numpy(va_data["target_tdoa_s"])

    best_val = float("inf")
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    gen_perm = torch.Generator().manual_seed(config.seed)

    for epoch in range(1, config.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_mic), generator=gen_perm)
        tr_loss_sum = 0.0
        steps = 0
        for start in range(0, len(tr_mic), config.batch_size):
            idx = perm[start : start + config.batch_size]
            mic = tr_mic[idx].to(dev)
            tgt = tr_tgt[idx].to(dev)
            est = model(mic, tr_tdoa[idx].to(dev)) if config.conditioned else model(mic)
            loss = (
                _mr_complex_stft_loss(torch, est, tgt, complex_weight=0.5)
                + 0.08 * _direct_sdr_loss(torch, est, tgt, max_sdr_db=25.0)
                + 0.05 * _si_sdr_loss(torch, est, tgt)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        va_loss_sum = 0.0
        va_steps = 0
        with torch.no_grad():
            for start in range(0, len(va_mic), config.batch_size):
                mic = va_mic[start : start + config.batch_size].to(dev)
                tgt = va_tgt[start : start + config.batch_size].to(dev)
                est = (
                    model(mic, va_tdoa[start : start + config.batch_size].to(dev))
                    if config.conditioned
                    else model(mic)
                )
                val_l = (
                    _mr_complex_stft_loss(torch, est, tgt, complex_weight=0.5)
                    + 0.08 * _direct_sdr_loss(torch, est, tgt, max_sdr_db=25.0)
                    + 0.05 * _si_sdr_loss(torch, est, tgt)
                )
                va_loss_sum += float(val_l.item())
                va_steps += 1
        val_loss = va_loss_sum / max(va_steps, 1)
        history.append(
            {"epoch": float(epoch), "train_loss": tr_loss_sum / max(steps, 1), "val_loss": val_loss}
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
    return model, {"best_val_loss": best_val, "history": history}
