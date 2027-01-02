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
    sample_nonlinear_playback,
    synthesize_aec_mixture,
    synthesize_beamforming_mixture,
)
from cabinrir.solvers.rir_tensor import RIRTensor, load_hdf5

from .corpus import CorpusManifest, GeneratorName
from .models import build_neural_aec_net, build_neural_mask_beamformer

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


def _mr_stft_loss(torch: Any, est: Any, target: Any, *, norm_ref: Any | None = None) -> Any:
    """Multi-resolution STFT magnitude + log-magnitude loss safe for zero targets."""
    ref_wave = target if norm_ref is None else norm_ref
    loss = est.new_tensor(0.0)
    for n_fft, hop in ((256, 64), (512, 160), (1024, 256)):
        win = torch.hann_window(n_fft, device=est.device)
        e_mag = torch.abs(
            torch.stft(est, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        )
        t_mag = torch.abs(
            torch.stft(target, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        )
        r_mag = torch.abs(
            torch.stft(ref_wave, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        )
        denom = torch.norm(r_mag, p="fro", dim=(-2, -1)) + 1e-3
        sc = torch.norm(t_mag - e_mag, p="fro", dim=(-2, -1)) / denom
        log_l1 = torch.mean(torch.abs(torch.log1p(t_mag) - torch.log1p(e_mag)), dim=(-2, -1))
        loss = loss + torch.mean(sc + log_l1)
    return loss / 3.0


def _si_sdr_loss(torch: Any, est: Any, target: Any, mask: Any | None = None) -> Any:
    """Negative SI-SDR loss over active target samples."""
    est_zm = est - est.mean(dim=-1, keepdim=True)
    tgt_zm = target - target.mean(dim=-1, keepdim=True)
    tgt_e = torch.sum(tgt_zm**2, dim=-1, keepdim=True) + 1e-7
    proj = (torch.sum(est_zm * tgt_zm, dim=-1, keepdim=True) / tgt_e) * tgt_zm
    noise = est_zm - proj
    val = 10.0 * torch.log10(
        (torch.sum(proj**2, dim=-1) + 1e-7) / (torch.sum(noise**2, dim=-1) + 1e-7)
    )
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
    n_train_examples: int = 800
    n_val_examples: int = 120
    epochs: int = 18
    batch_size: int = 16
    lr: float = 1.5e-3
    hidden_dim: int = 128
    seed: int = 42
    single_talk_prob: float = 0.35
    nonlinear_prob: float = 0.85


@dataclass(frozen=True)
class BFTrainConfig:
    """Deterministic 4-mic beamforming training configuration shared across generators."""

    n_mics: int = 4
    sample_rate_hz: int = 16000
    clip_samples: int = 32000  # 2.0 s clips
    n_train_examples: int = 800
    n_val_examples: int = 120
    epochs: int = 18
    batch_size: int = 16
    lr: float = 1.2e-3
    hidden_dim: int = 128
    seed: int = 42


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
            sample_nonlinear_playback(1, seed=seed * 10000 + i)
            if rng.random() < config.nonlinear_prob
            else None
        )

        # Build [n_m, L + 512] synchronized noise from public noise clips (decorrelated or shared).
        nse_raw = noise_waves[int(rng.integers(0, len(noise_waves)))]
        nse_seg = _crop_or_pad(nse_raw, L + 512, rng, require_active=True)
        # Spatialize lightly across mics so SNR calibration stays exact.
        nse_mc = np.stack([np.roll(nse_seg, int(rng.integers(0, 64))) for _ in range(n_m)], axis=0)

        single_talk = rng.random() < config.single_talk_prob
        if single_talk:
            mix = synthesize_aec_mixture(
                e_single,
                far,
                sample_rate_hz=rate,
                seed=seed * 10000 + i,
                playback=playback,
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
        else:
            talk_idx = int(rng.integers(0, t_t.rirs.shape[0]))
            t_single = _slice_single_source(t_t, talk_idx)
            near_raw = speech_waves[int(rng.integers(0, len(speech_waves)))]
            near = _normalize_rms(_crop_or_pad(near_raw, L, rng), float(rng.uniform(0.05, 0.14)))[
                None, :
            ]
            mix = synthesize_aec_mixture(
                e_single,
                far,
                sample_rate_hz=rate,
                seed=seed * 10000 + i,
                nearend_rir=t_single,
                nearend_dry=near,
                ser_db=float(rng.uniform(-5.0, 10.0)),
                playback=playback,
                noise=nse_mc,
                noise_sample_rate_hz=rate,
                snr_db=float(rng.uniform(8.0, 25.0)),
            )
            m_raw = mix.mic_mix[mic_idx]
            scale = 0.08 / max(float(np.sqrt(np.mean(m_raw**2))), 1e-6)
            mics[i] = (m_raw * scale).astype(np.float32)
            fars[i] = _normalize_rms(mix.farend_ref[0], 0.08).astype(np.float32)
            targets[i] = (mix.nearend_mic[mic_idx] * scale).astype(np.float32)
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
) -> dict[str, NDArray[np.float32]]:
    """Pre-render deterministic 4-mic beamforming training/validation clips."""
    rng = np.random.default_rng(seed)
    L = config.clip_samples
    M = config.n_mics
    rate = config.sample_rate_hz

    eligible = [t for t in talk_tensors if t.rirs.shape[1] >= M and t.rirs.shape[0] >= 2]
    if not eligible:
        raise ValueError(f"no training talker RIR tensors have >= {M} mics and >= 2 seats")

    mics = np.empty((n_examples, M, L), dtype=np.float32)
    targets = np.empty((n_examples, L), dtype=np.float32)

    for i in range(n_examples):
        t_t = eligible[int(rng.integers(0, len(eligible)))]
        n_seats, total_mics, _ = t_t.rirs.shape
        # Pick 4 mics preserving order; mic 0 of the sub-array is reference mic.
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

        s_tgt = _normalize_rms(
            _crop_or_pad(speech_waves[int(rng.integers(0, len(speech_waves)))], L, rng)
        )[None, :]
        s_itf = _normalize_rms(
            _crop_or_pad(speech_waves[int(rng.integers(0, len(speech_waves)))], L, rng)
        )[None, :]

        # Create multi-mic noise by rendering a noise source from a third seat + mild diffuse noise.
        nse_raw = _crop_or_pad(
            noise_waves[int(rng.integers(0, len(noise_waves)))], L + 512, rng, require_active=True
        )
        nse_mc = np.stack([np.roll(nse_raw, int(rng.integers(0, 48))) for _ in range(M)], axis=0)

        mix = synthesize_beamforming_mixture(
            tgt_rir,
            s_tgt,
            sample_rate_hz=rate,
            seed=seed * 10000 + i,
            interferer_rir=itf_rir,
            interferer_dry=s_itf,
            sir_db=float(rng.uniform(-3.0, 9.0)),
            noise=nse_mc,
            noise_sample_rate_hz=rate,
            snr_db=float(rng.uniform(0.0, 15.0)),
        )
        m_raw = mix.mic_mix
        scale = 0.08 / max(float(np.sqrt(np.mean(m_raw**2))), 1e-6)
        mics[i] = (m_raw * scale).astype(np.float32)
        targets[i] = (mix.target_mic[0] * scale).astype(np.float32)

    return {"mic": mics, "target": targets}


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
            # Double-talk: MR-STFT + SI-SDR; Single-talk: bounded MR-STFT + echo suppression.
            stft_l = _mr_stft_loss(torch, est, tgt, norm_ref=mic)
            l1_l = torch.mean(torch.abs(est - tgt)) * 10.0
            sisdr_l = _si_sdr_loss(torch, est, tgt, mask=dt)
            st_mask = 1.0 - dt
            if st_mask.sum() > 0.5:
                st_energy = torch.sum((est**2).mean(dim=-1) * st_mask) / (st_mask.sum() + 1e-6)
                mic_energy = torch.sum((mic**2).mean(dim=-1) * st_mask) / (st_mask.sum() + 1e-6)
                echo_pen = torch.log1p(st_energy / (mic_energy + 1e-6) * 20.0)
            else:
                echo_pen = est.new_tensor(0.0)

            loss = stft_l + l1_l + 0.03 * sisdr_l + 0.5 * echo_pen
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
                val_l = _mr_stft_loss(torch, est, tgt, norm_ref=mic) + 10.0 * torch.mean(
                    torch.abs(est - tgt)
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
) -> tuple[Any, dict[str, Any]]:
    """Train 4-mic ``NeuralMaskBeamformer`` deterministically on one generator's training RIRs."""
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
    )
    va_data = build_synthetic_bf_dataset(
        talk_t,
        val_speech,
        noise_waves,
        n_examples=config.n_val_examples,
        config=config,
        seed=config.seed + 999,
    )

    dev = torch.device(device)
    model = build_neural_mask_beamformer(n_mics=config.n_mics, hidden_dim=config.hidden_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.epochs)

    tr_mic = torch.from_numpy(tr_data["mic"])
    tr_tgt = torch.from_numpy(tr_data["target"])
    va_mic = torch.from_numpy(va_data["mic"])
    va_tgt = torch.from_numpy(va_data["target"])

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
            est = model(mic)
            loss = _mr_stft_loss(torch, est, tgt) + 0.05 * _si_sdr_loss(torch, est, tgt)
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
                est = model(mic)
                val_l = _mr_stft_loss(torch, est, tgt) + 0.05 * _si_sdr_loss(torch, est, tgt)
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
