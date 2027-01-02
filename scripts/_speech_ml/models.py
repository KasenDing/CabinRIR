"""AEC and multi-microphone beamforming model families for sim-to-real evaluation.

Includes:
  1. Pure NumPy/SciPy CPU baselines:
     - ``AdaptiveNLMSAEC``: double-talk-aware normalized LMS echo canceller with
       simulated-RIR energy tap weighting (matching ``scripts/_echo_filter.py``).
     - ``FrequencyDomainMVDR``: multi-channel STFT MVDR / delay-and-sum beamformer
       built from simulated steering vectors and optional noise spatial covariance.
  2. Optional PyTorch GPU neural architectures (lazy-imported so core CPU CI
     never requires PyTorch):
     - ``NeuralAECNet``: low-latency STFT complex ratio mask residual echo suppressor.
     - ``NeuralMaskBeamformer``: multi-channel log-mag + inter-microphone phase
       difference (cos/sin IPD) mask-based neural MVDR beamformer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft, stft

Real = NDArray[np.float64]
Complex = NDArray[np.complex128]


def _check_1d(values: ArrayLike, name: str) -> Real:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or not arr.size or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a nonempty finite 1D array")
    return arr


def _check_2d(values: ArrayLike, name: str) -> Real:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or not arr.size or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a nonempty finite 2D array")
    return arr


def rir_energy_prior(impulses: ArrayLike, filter_len: int, *, sigma_samples: float = 16.0) -> Real:
    """Compute diagonal NLMS tap step-size weights from simulated RIR energy profiles."""
    taps = _check_2d(impulses, "impulses")
    if type(filter_len) is not int or filter_len < taps.shape[1]:
        raise ValueError("filter_len must be an integer >= impulses.shape[1]")
    peak = np.max(np.abs(taps), axis=1, keepdims=True)
    normed = taps / np.where(peak > 0, peak, 1.0)
    power = np.pad(normed**2, ((0, 0), (0, filter_len - taps.shape[1])))
    if sigma_samples > 0:
        power = gaussian_filter1d(power, sigma_samples, axis=1, mode="constant")
    total = power.sum(axis=1, keepdims=True)
    dist = np.divide(power, total, where=total > 0, out=np.full_like(power, 1.0 / filter_len))
    return 0.5 + 0.5 * filter_len * dist


@dataclass(frozen=True)
class AdaptiveAECResult:
    """Output waveform and final filter taps from ``AdaptiveNLMSAEC``."""

    estimate: Real
    echo_estimate: Real
    taps: Real


class AdaptiveNLMSAEC:
    """Double-talk-safe normalized LMS echo canceller with optional RIR tap prior.

    Uses a Geigel-style energy-ratio double-talk detector (DTD) to freeze
    adaptation when near-end speech dominates, preserving near-end speech quality
    while still converging rapidly during far-end single-talk intervals.
    """

    def __init__(
        self,
        filter_len: int = 1024,
        *,
        step_size: float = 0.4,
        reg: float = 1e-6,
        dtd_threshold: float = 0.5,
        tap_prior: ArrayLike | None = None,
    ) -> None:
        if type(filter_len) is not int or filter_len <= 0:
            raise ValueError("filter_len must be a positive integer")
        if not 0.0 < step_size <= 1.5:
            raise ValueError("step_size must lie in (0, 1.5]")
        if reg <= 0.0:
            raise ValueError("reg must be positive")
        self.filter_len = filter_len
        self.step_size = float(step_size)
        self.reg = float(reg)
        self.dtd_threshold = float(dtd_threshold)
        if tap_prior is not None:
            prior = _check_1d(tap_prior, "tap_prior")
            if len(prior) != filter_len or np.any(prior <= 0):
                raise ValueError("tap_prior must have length filter_len and positive entries")
            self.tap_prior = prior.copy()
        else:
            self.tap_prior = np.ones(filter_len, dtype=np.float64)

    def process(
        self,
        mic: ArrayLike,
        farend: ArrayLike,
        *,
        adapt_enabled: bool = True,
        initial_taps: ArrayLike | None = None,
    ) -> AdaptiveAECResult:
        """Cancel far-end echo from a mono microphone signal."""
        y = _check_1d(mic, "mic")
        x = _check_1d(farend, "farend")
        if y.shape != x.shape:
            raise ValueError("mic and farend must have identical lengths")

        n = len(y)
        L = self.filter_len
        if initial_taps is not None:
            w = _check_1d(initial_taps, "initial_taps").copy()
            if len(w) != L:
                raise ValueError("initial_taps must have length filter_len")
        else:
            w = np.zeros(L, dtype=np.float64)

        x_pad = np.pad(x, (L - 1, 0))
        windows = np.lib.stride_tricks.sliding_window_view(x_pad, L)
        echo_hat = np.zeros(n, dtype=np.float64)
        err = np.zeros(n, dtype=np.float64)
        prior = self.tap_prior
        mu = self.step_size
        reg = self.reg
        dtd = self.dtd_threshold

        # Exponentially smoothed power ratio for lightweight causal double-talk detection.
        x_pow_ema = 1e-8
        y_pow_ema = 1e-8
        echo_pow_ema = 1e-8
        alpha_ema = 0.99
        for i in range(n):
            u = windows[i][::-1]
            y_hat = float(np.dot(w, u))
            e = y[i] - y_hat
            echo_hat[i] = y_hat
            err[i] = e
            if adapt_enabled:
                x_pow_ema = alpha_ema * x_pow_ema + (1.0 - alpha_ema) * float(x[i] * x[i])
                y_pow_ema = alpha_ema * y_pow_ema + (1.0 - alpha_ema) * float(y[i] * y[i])
                echo_pow_ema = alpha_ema * echo_pow_ema + (1.0 - alpha_ema) * float(y_hat * y_hat)
                far_active = x_pow_ema > 1e-7
                # During double-talk (mic power far exceeds estimated echo or scaled far-end),
                # strongly attenuate updates to prevent near-end speech cancellation.
                ref_bound = max(echo_pow_ema * 2.5, dtd * x_pow_ema)
                dtd_scale = 1.0 if (far_active and y_pow_ema <= ref_bound + 1e-8) else 0.01
                if far_active:
                    direction = prior * u
                    denom = float(np.dot(direction, u)) + reg
                    w += (mu * dtd_scale * e / denom) * direction
        return AdaptiveAECResult(estimate=err, echo_estimate=echo_hat, taps=w)


class FrequencyDomainMVDR:
    """Multi-channel STFT MVDR / delay-and-sum beamformer from simulated RIRs.

    Computes distortionless spatial weights ``w(f) = R_n(f)^-1 d(f) / (d(f)^H R_n(f)^-1 d(f))``
    normalized to unit target gain at the reference microphone, where ``d(f)`` is
    the relative transfer function (RTF) from a simulated RIR generator.
    """

    def __init__(
        self,
        steering_rirs: ArrayLike,
        *,
        sample_rate_hz: int = 16000,
        n_fft: int = 512,
        hop: int = 256,
        ref_mic: int = 0,
        diag_loading: float = 1e-2,
        noise_cov: ArrayLike | None = None,
    ) -> None:
        rirs = _check_2d(steering_rirs, "steering_rirs")
        n_mics = rirs.shape[0]
        if type(n_fft) is not int or n_fft <= 0 or n_fft % 2 != 0:
            raise ValueError("n_fft must be a positive even integer")
        if type(hop) is not int or not 0 < hop <= n_fft:
            raise ValueError("hop must be in (0, n_fft]")
        if type(ref_mic) is not int or not 0 <= ref_mic < n_mics:
            raise ValueError(f"ref_mic must be in [0, {n_mics})")
        if diag_loading <= 0.0:
            raise ValueError("diag_loading must be positive")

        self.sample_rate_hz = sample_rate_hz
        self.n_fft = n_fft
        self.hop = hop
        self.n_mics = n_mics
        self.ref_mic = ref_mic
        self.diag_loading = float(diag_loading)

        # Steering transfer function H(f) [M, F] from simulated RIRs.
        h_f = np.fft.rfft(rirs, n=n_fft, axis=-1)  # [M, F]
        n_freqs = h_f.shape[1]
        if noise_cov is not None:
            r_n = np.asarray(noise_cov, dtype=np.complex128)
            if r_n.shape != (n_freqs, n_mics, n_mics) or not np.isfinite(r_n).all():
                raise ValueError(f"noise_cov must have shape ({n_freqs}, {n_mics}, {n_mics})")
        else:
            r_n = np.broadcast_to(
                np.eye(n_mics, dtype=np.complex128), (n_freqs, n_mics, n_mics)
            ).copy()

        weights = np.zeros((n_freqs, n_mics), dtype=np.complex128)
        eye = np.eye(n_mics, dtype=np.complex128)
        for f in range(n_freqs):
            d = h_f[:, f]
            norm_d = np.linalg.norm(d)
            if norm_d < 1e-12:
                weights[f, ref_mic] = 1.0
                continue
            # Normalize relative transfer function to reference mic (or unit norm if ref silent).
            if abs(d[ref_mic]) > 1e-6 * norm_d:
                rtf = d / d[ref_mic]
            else:
                rtf = d / norm_d
            cov = r_n[f]
            trace = float(np.real(np.trace(cov))) / n_mics
            loaded = cov + (self.diag_loading * max(trace, 1e-12)) * eye
            sol = np.linalg.solve(loaded, rtf)
            denom = complex(np.vdot(rtf, sol))
            if abs(denom) < 1e-12:
                weights[f, ref_mic] = 1.0
            else:
                weights[f] = sol / denom
        self.weights = weights  # [F, M]

    @classmethod
    def estimate_noise_covariance(
        cls,
        noise_multich: ArrayLike,
        *,
        sample_rate_hz: int = 16000,
        n_fft: int = 512,
        hop: int = 256,
    ) -> Complex:
        """Estimate frequency-domain spatial noise covariance [F, M, M] from multi-mic noise."""
        noise = _check_2d(noise_multich, "noise_multich")
        _, _, spec = stft(
            noise, fs=sample_rate_hz, window="hann", nperseg=n_fft, noverlap=n_fft - hop, axis=-1
        )
        # spec has shape [M, F, T] -> compute mean outer product across T per frequency.
        cov = np.einsum("mft,nft->fmn", spec, np.conj(spec)) / max(spec.shape[-1], 1)
        return cov

    def apply(self, mic_signals: ArrayLike) -> Real:
        """Apply fixed linear spatial weights to [M, N] signals and return mono [N] output."""
        x = _check_2d(mic_signals, "mic_signals")
        if x.shape[0] != self.n_mics:
            raise ValueError(f"expected {self.n_mics} microphone channels, got {x.shape[0]}")
        n_samples = x.shape[1]
        _, _, spec = stft(
            x,
            fs=self.sample_rate_hz,
            window="hann",
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop,
            axis=-1,
        )
        # y(f, t) = w(f)^H x(f, t)
        out_spec = np.einsum("fm,mft->ft", np.conj(self.weights), spec)
        _, y = istft(
            out_spec,
            fs=self.sample_rate_hz,
            window="hann",
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop,
        )
        return np.asarray(y[:n_samples], dtype=np.float64)


# ---------------------------------------------------------------------------
# Optional PyTorch Neural Models (lazy-imported; zero impact on CPU-only CI)
# ---------------------------------------------------------------------------


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for neural AEC/beamforming models; install torch in a separate evaluation environment"
        ) from exc
    return torch


def build_neural_aec_net(
    *,
    n_fft: int = 512,
    hop: int = 160,
    hidden_dim: int = 128,
    num_layers: int = 2,
) -> Any:
    """Construct a compact causal STFT complex-ratio-mask Neural AEC network (PyTorch).

    Inputs: ``(mic_wave [B, N], farend_wave [B, N])`` -> returns ``est_nearend [B, N]``.
    Takes log-magnitude and normalized real/imag spectra of microphone, far-end
    reference, and cross-spectral magnitude features to predict a bounded complex
    ratio mask applied to the microphone STFT.
    """
    torch = _require_torch()
    nn = torch.nn

    n_bins = n_fft // 2 + 1

    class NeuralAECNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_fft = n_fft
            self.hop = hop
            self.register_buffer("window", torch.hann_window(n_fft))
            # Input features per bin: [mic_re, mic_im, mic_logmag, far_re, far_im, far_logmag]
            self.conv_in = nn.Sequential(
                nn.Conv2d(6, 32, kernel_size=(3, 3), padding=(1, 1)),
                nn.BatchNorm2d(32),
                nn.SiLU(),
                nn.Conv2d(32, 32, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
                nn.BatchNorm2d(32),
                nn.SiLU(),
                nn.Conv2d(32, 32, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
                nn.BatchNorm2d(32),
                nn.SiLU(),
            )
            freq_down = ((n_bins + 1) // 2 + 1) // 2
            self.freq_down = freq_down
            self.proj_in = nn.Linear(32 * freq_down, hidden_dim)
            self.gru = nn.GRU(
                hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=False
            )
            self.proj_out = nn.Linear(hidden_dim, n_bins * 2)

        def forward(self, mic_wave: Any, farend_wave: Any) -> Any:
            length = mic_wave.shape[-1]
            # Per-clip RMS normalization ensures gain invariance across RIR conventions & hardware.
            mic_rms = mic_wave.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
            far_rms = farend_wave.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
            mic_norm = mic_wave / mic_rms
            far_norm = farend_wave / far_rms
            mic_spec = torch.stft(
                mic_norm,
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=self.window,
                return_complex=True,
            )
            far_spec = torch.stft(
                far_norm,
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=self.window,
                return_complex=True,
            )
            mic_mag = torch.log1p(torch.abs(mic_spec))
            far_mag = torch.log1p(torch.abs(far_spec))
            # Normalize complex components by magnitude floor for stable scaling.
            mic_scale = torch.clamp(torch.abs(mic_spec), min=1e-4)
            far_scale = torch.clamp(torch.abs(far_spec), min=1e-4)
            feats = torch.stack(
                [
                    mic_spec.real / mic_scale,
                    mic_spec.imag / mic_scale,
                    mic_mag,
                    far_spec.real / far_scale,
                    far_spec.imag / far_scale,
                    far_mag,
                ],
                dim=1,
            )  # [B, 6, F, T]
            h = self.conv_in(feats)  # [B, 32, F', T]
            b, c, f_d, t = h.shape
            seq = h.permute(0, 3, 1, 2).reshape(b, t, c * f_d)
            seq = self.proj_in(seq)
            seq, _ = self.gru(seq)
            mask = torch.tanh(self.proj_out(seq)) * 2.0  # bounded CRM in [-2, 2]
            mask = mask.reshape(b, t, n_bins, 2).permute(0, 2, 1, 3)
            crm = torch.complex(mask[..., 0], mask[..., 1])
            est_spec = mic_spec * crm
            est_norm = torch.istft(
                est_spec,
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=self.window,
                length=length,
            )
            return est_norm * mic_rms

    return NeuralAECNet()


def build_neural_mask_beamformer(
    n_mics: int,
    *,
    n_fft: int = 512,
    hop: int = 160,
    hidden_dim: int = 128,
    num_layers: int = 2,
    ref_mic: int = 0,
    diag_loading: float = 1e-3,
) -> Any:
    """Construct a multi-channel neural mask-based MVDR beamformer (PyTorch).

    Takes ``mic_waves [B, M, N]`` and extracts reference log-magnitude plus
    inter-microphone phase differences ``cos(Δφ_m), sin(Δφ_m)`` relative to
    ``ref_mic`` (directly testing phase coherence across microphones!).
    Predicts speech mask ``M_s(t, f)`` and interference+noise mask ``M_n(t, f)``,
    computes differentiable MVDR spatial filtering, and applies a light residual
    magnitude mask.
    """
    torch = _require_torch()
    nn = torch.nn

    if n_mics < 2:
        raise ValueError("NeuralMaskBeamformer requires at least 2 microphones")
    n_bins = n_fft // 2 + 1
    # Channels: M log-mags + 2*(M-1) cos/sin IPDs relative to ref_mic
    in_channels = n_mics + 2 * (n_mics - 1)

    class NeuralMaskBeamformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_mics = n_mics
            self.n_fft = n_fft
            self.hop = hop
            self.ref_mic = ref_mic
            self.diag_loading = diag_loading
            self.register_buffer("window", torch.hann_window(n_fft))
            self.other_mics = [m for m in range(n_mics) if m != ref_mic]
            self.conv_in = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=(3, 3), padding=(1, 1)),
                nn.BatchNorm2d(32),
                nn.SiLU(),
                nn.Conv2d(32, 32, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
                nn.BatchNorm2d(32),
                nn.SiLU(),
                nn.Conv2d(32, 32, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
                nn.BatchNorm2d(32),
                nn.SiLU(),
            )
            freq_down = ((n_bins + 1) // 2 + 1) // 2
            self.proj_in = nn.Linear(32 * freq_down, hidden_dim)
            self.gru = nn.GRU(
                hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True
            )
            # Predict 3 masks per bin: speech mask, noise mask, post-filter gain
            self.proj_out = nn.Linear(hidden_dim * 2, n_bins * 3)

        def forward(self, mic_waves: Any) -> Any:
            b, m, length = mic_waves.shape
            if m != self.n_mics:
                raise ValueError(f"expected {self.n_mics} microphones, got {m}")
            # Array-wide RMS normalization preserves inter-mic amplitude & phase ratios.
            arr_rms = mic_waves.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-5)
            norm_waves = mic_waves / arr_rms
            flat = norm_waves.reshape(b * m, length)
            spec = torch.stft(
                flat,
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=self.window,
                return_complex=True,
            )  # [B*M, F, T]
            _, f_bins, t_frames = spec.shape
            spec = spec.reshape(b, m, f_bins, t_frames)

            log_mag = torch.log1p(torch.abs(spec))  # [B, M, F, T]
            ref_angle = torch.angle(spec[:, self.ref_mic : self.ref_mic + 1])  # [B, 1, F, T]
            other_angle = torch.angle(spec[:, self.other_mics])  # [B, M-1, F, T]
            ipd = other_angle - ref_angle
            feats = torch.cat([log_mag, torch.cos(ipd), torch.sin(ipd)], dim=1)

            h = self.conv_in(feats)
            _, c, f_d, t = h.shape
            seq = h.permute(0, 3, 1, 2).reshape(b, t, c * f_d)
            seq = self.proj_in(seq)
            seq, _ = self.gru(seq)
            masks = torch.sigmoid(self.proj_out(seq))
            masks = masks.reshape(b, t, f_bins, 3).permute(0, 2, 1, 3)
            m_s = masks[..., 0].clamp(1e-4, 1.0)  # [B, F, T]
            m_n = masks[..., 1].clamp(1e-4, 1.0)  # [B, F, T]
            m_post = masks[..., 2]  # [B, F, T]

            # Differentiable mask-based MVDR per batch and frequency:
            # R_s = sum_t m_s(f, t) x x^H, R_n = sum_t m_n(f, t) x x^H
            x = spec.permute(0, 2, 1, 3)  # [B, F, M, T]
            r_s = torch.einsum("bft,bfmt,bfnt->bfmn", m_s, x, x.conj()) / (
                m_s.sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
            )
            r_n = torch.einsum("bft,bfmt,bfnt->bfmn", m_n, x, x.conj()) / (
                m_n.sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
            )
            eye = torch.eye(m, dtype=r_n.dtype, device=r_n.device).view(1, 1, m, m)
            trace_n = r_n.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1, keepdim=True).unsqueeze(-1)
            r_n_load = r_n + self.diag_loading * torch.clamp(trace_n, min=1e-6) * eye

            # Reference-column MVDR: w = R_n^-1 R_s e_ref / tr(R_n^-1 R_s)
            r_inv_rs = torch.linalg.solve(r_n_load, r_s)  # [B, F, M, M]
            e_ref = torch.zeros(m, dtype=r_n.dtype, device=r_n.device)
            e_ref[self.ref_mic] = 1.0
            num = torch.einsum("bfmn,n->bfm", r_inv_rs, e_ref)  # [B, F, M]
            den = r_inv_rs.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)  # [B, F, 1]
            den = torch.where(den.abs() < 1e-6, torch.ones_like(den), den)
            w = num / den  # [B, F, M]

            mvdr_spec = torch.einsum("bfm,bfmt->bft", w.conj(), x)
            out_spec = mvdr_spec * (0.25 + 0.75 * m_post)
            est_norm = torch.istft(
                out_spec,
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=self.window,
                length=length,
            )
            return est_norm * arr_rms.squeeze(1)

    return NeuralMaskBeamformer()


def transcribe_waveforms(
    waveforms: list[Real],
    *,
    sample_rate_hz: int = 16000,
    backend: Literal["faster-whisper", "whisper"] = "faster-whisper",
    model_name: str = "base.en",
    device: str = "cuda",
) -> list[str]:
    """Transcribe 16 kHz mono float waveforms with an optional local open ASR backend."""
    if sample_rate_hz != 16000:
        raise ValueError("ASR transcription expects 16000 Hz mono waveforms")
    if backend == "faster-whisper":
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError("faster-whisper is required for backend='faster-whisper'") from exc
        compute_type = "float16" if device.startswith("cuda") else "int8"
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
        texts: list[str] = []
        for wave in waveforms:
            segments, _ = model.transcribe(
                np.asarray(wave, dtype=np.float32), language="en", beam_size=5, vad_filter=False
            )
            texts.append(" ".join(seg.text.strip() for seg in segments).strip())
        return texts
    if backend == "whisper":
        try:
            import whisper
        except ImportError as exc:
            raise ImportError("openai-whisper is required for backend='whisper'") from exc
        model = whisper.load_model(model_name, device=device)
        texts = []
        for wave in waveforms:
            out = model.transcribe(
                np.asarray(wave, dtype=np.float32), language="en", fp16=device.startswith("cuda")
            )
            texts.append(str(out["text"]).strip())
        return texts
    raise ValueError(f"unsupported ASR backend {backend!r}")
