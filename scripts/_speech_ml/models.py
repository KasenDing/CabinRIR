"""AEC and multi-microphone beamforming model families for sim-to-real evaluation.

Includes:
  1. Pure NumPy/SciPy CPU baselines and geometric steering helpers:
     - ``AdaptiveNLMSAEC``: double-talk-aware normalized LMS echo canceller with
       simulated-RIR energy tap weighting (matching ``scripts/_echo_filter.py``).
     - ``FrequencyDomainMVDR``: multi-channel STFT MVDR / delay-and-sum beamformer
       built from simulated steering vectors and optional noise spatial covariance.
     - ``geometric_tdoa_seconds`` / ``estimate_gcc_phat_tdoa`` /
       ``steered_delay_and_sum`` / ``geometric_mvdr_beamform``: target-direction
       TDOA estimation and classical geometric beamforming baselines.
  2. Optional PyTorch GPU neural architectures (lazy-imported so core CPU CI
     never requires PyTorch):
     - ``NeuralAECNet``: causal multi-lag subband echo canceller + polarity-safe
       complex ratio mask residual suppressor with causal coherence features.
     - ``NeuralMaskBeamformer``: blind multi-channel mask-based neural MVDR.
     - ``TargetConditionedMVDRNet``: target-seat-conditioned neural mask MVDR
       using explicit geometric target IPD and steering-vector features to
       eliminate target/interferer permutation ambiguity.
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


def geometric_tdoa_seconds(
    source_position_m: ArrayLike,
    mic_positions_m: ArrayLike,
    *,
    ref_mic: int = 0,
    c0: float = 343.0,
) -> Real:
    """Compute direct-path relative TDOA (seconds) for ``[M, 3]`` mics relative to ``ref_mic``.

    Positive ``tdoa[m]`` means sound arrives at microphone ``m`` later than at ``ref_mic``.
    """
    src = np.asarray(source_position_m, dtype=np.float64)
    mics = np.asarray(mic_positions_m, dtype=np.float64)
    if src.shape != (3,) or not np.isfinite(src).all():
        raise ValueError("source_position_m must be a finite 3D coordinate vector")
    if mics.ndim != 2 or mics.shape[1] != 3 or mics.shape[0] < 2 or not np.isfinite(mics).all():
        raise ValueError("mic_positions_m must have shape [M, 3] with M >= 2")
    if type(ref_mic) is not int or not 0 <= ref_mic < mics.shape[0]:
        raise ValueError(f"ref_mic must lie in [0, {mics.shape[0]})")
    if c0 <= 0.0 or not np.isfinite(c0):
        raise ValueError("c0 must be positive and finite")
    dists = np.linalg.norm(mics - src[None, :], axis=1)
    return np.ascontiguousarray((dists - dists[ref_mic]) / float(c0), dtype=np.float64)


def estimate_gcc_phat_tdoa(
    mic_waves: ArrayLike,
    *,
    sample_rate_hz: int = 16000,
    ref_mic: int = 0,
    max_tdoa_s: float = 0.004,
    band_hz: tuple[float, float] = (200.0, 4500.0),
) -> Real:
    """Estimate multi-channel relative TDOA (seconds) via speech-band GCC-PHAT.

    Matches the exact sign convention of ``geometric_tdoa_seconds``: if channel ``m``
    is delayed by ``+tau`` seconds relative to ``ref_mic``, returns ``+tau``.
    """
    x = _check_2d(mic_waves, "mic_waves")
    n_mics, n_samples = x.shape
    if n_mics < 2:
        raise ValueError("estimate_gcc_phat_tdoa requires at least 2 microphones")
    if type(ref_mic) is not int or not 0 <= ref_mic < n_mics:
        raise ValueError(f"ref_mic must lie in [0, {n_mics})")
    if sample_rate_hz <= 0 or max_tdoa_s <= 0.0:
        raise ValueError("sample_rate_hz and max_tdoa_s must be positive")

    nfft = 1 << (n_samples * 2 - 1).bit_length()
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sample_rate_hz))
    band_mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    x_ref = x[ref_mic] - np.mean(x[ref_mic])
    spec_ref = np.fft.rfft(x_ref, nfft)
    max_lag = max(1, min(int(round(max_tdoa_s * sample_rate_hz)), nfft // 2 - 1))

    tdoa = np.zeros(n_mics, dtype=np.float64)
    for m in range(n_mics):
        if m == ref_mic:
            continue
        xm = x[m] - np.mean(x[m])
        spec_m = np.fft.rfft(xm, nfft)
        cross = spec_m * np.conj(spec_ref)
        phat = np.where(band_mask, cross / np.maximum(np.abs(cross), 1e-12), 0.0)
        cc = np.fft.irfft(phat, nfft)
        # Positive lags [0..max_lag] and negative lags [nfft-max_lag..nfft-1].
        pos = cc[: max_lag + 1]
        neg = cc[nfft - max_lag :]
        ordered = np.concatenate([neg, pos])
        peak = int(np.argmax(ordered))
        lag = float(peak - max_lag)
        # Parabolic sub-sample refinement when peak is strictly interior.
        if 0 < peak < len(ordered) - 1:
            y_l, y_c, y_r = ordered[peak - 1], ordered[peak], ordered[peak + 1]
            denom = y_l - 2.0 * y_c + y_r
            if abs(denom) > 1e-12:
                lag += float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5))
        tdoa[m] = lag / float(sample_rate_hz)
    return tdoa


def steered_delay_and_sum(
    mic_waves: ArrayLike,
    target_tdoa_s: ArrayLike,
    *,
    sample_rate_hz: int = 16000,
    n_fft: int = 512,
    hop: int = 160,
) -> Real:
    """Apply frequency-domain TDOA-aligned delay-and-sum beamforming."""
    x = _check_2d(mic_waves, "mic_waves")
    tdoa = _check_1d(target_tdoa_s, "target_tdoa_s")
    n_mics, n_samples = x.shape
    if len(tdoa) != n_mics:
        raise ValueError("target_tdoa_s length must match mic_waves channel count")
    freqs, _, spec = stft(
        x, fs=sample_rate_hz, window="hann", nperseg=n_fft, noverlap=n_fft - hop, axis=-1
    )  # [M, F, T]
    steer = np.exp(1j * 2.0 * np.pi * freqs[None, :] * tdoa[:, None])  # [M, F]
    out_spec = np.mean(spec * steer[:, :, None], axis=0)
    _, y = istft(out_spec, fs=sample_rate_hz, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    return np.ascontiguousarray(y[:n_samples], dtype=np.float64)


def geometric_mvdr_beamform(
    mic_waves: ArrayLike,
    target_tdoa_s: ArrayLike,
    *,
    sample_rate_hz: int = 16000,
    n_fft: int = 512,
    hop: int = 160,
    ref_mic: int = 0,
    diag_loading: float = 2e-2,
) -> Real:
    """Classical frequency-domain geometric MPDR/MVDR steered to ``target_tdoa_s``."""
    x = _check_2d(mic_waves, "mic_waves")
    tdoa = _check_1d(target_tdoa_s, "target_tdoa_s")
    n_mics, n_samples = x.shape
    if len(tdoa) != n_mics:
        raise ValueError("target_tdoa_s length must match mic_waves channel count")
    if type(ref_mic) is not int or not 0 <= ref_mic < n_mics:
        raise ValueError(f"ref_mic must lie in [0, {n_mics})")

    rel_tdoa = tdoa - tdoa[ref_mic]
    freqs, _, spec = stft(
        x, fs=sample_rate_hz, window="hann", nperseg=n_fft, noverlap=n_fft - hop, axis=-1
    )  # [M, F, T]
    n_freqs = len(freqs)
    cov = np.einsum("mft,nft->fmn", spec, np.conj(spec)) / max(spec.shape[-1], 1)
    eye = np.eye(n_mics, dtype=np.complex128)
    weights = np.zeros((n_freqs, n_mics), dtype=np.complex128)
    for f in range(n_freqs):
        d = np.exp(-1j * 2.0 * np.pi * freqs[f] * rel_tdoa)  # d[ref_mic] == 1.0
        trace = float(np.real(np.trace(cov[f]))) / n_mics
        loaded = cov[f] + (diag_loading * max(trace, 1e-12)) * eye
        sol = np.linalg.solve(loaded, d)
        denom = complex(np.vdot(d, sol))
        weights[f] = sol / denom if abs(denom) > 1e-12 else d / n_mics
    out_spec = np.einsum("fm,mft->ft", np.conj(weights), spec)
    _, y = istft(out_spec, fs=sample_rate_hz, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    return np.ascontiguousarray(y[:n_samples], dtype=np.float64)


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
    n_filter_taps: int = 4,
) -> Any:
    """Construct a causal double-talk-aware STFT Neural AEC network (PyTorch).

    Inputs: ``(mic_wave [B, N], farend_wave [B, N])`` -> returns ``est_nearend [B, N]``.

    Architecture:
      1. Extracts 14 causal per-bin features: normalized mic/far-end complex
         spectra, log-magnitudes, local mic-to-far log energy ratio, multi-lag
         (0..2 frames) normalized cross-spectra, and causal exponentially-smoothed
         magnitude-squared coherence (a direct causal double-talk cue).
      2. Causal frequency-strided Conv2d + unidirectional GRU predicts:
         a) Bounded complex subband echo-cancellation filter taps ``h_l(f, t)``
            for ``n_filter_taps`` causal lags, subtracting linear echo without
            distorting concurrent near-end speech.
         b) A polarity-safe polar complex ratio mask ``g * exp(j * delta_phi)``
            with ``g in (0, 1.25)`` and ``|delta_phi| <= pi / 3``, preventing
            180-degree polarity flips while preserving double-talk speech.
    """
    torch = _require_torch()
    nn = torch.nn
    F = torch.nn.functional

    n_bins = n_fft // 2 + 1
    in_channels = 14
    n_coh_lags = 3

    class NeuralAECNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_fft = n_fft
            self.hop = hop
            self.n_filter_taps = n_filter_taps
            self.register_buffer("window", torch.hann_window(n_fft))
            # Causal exponential smoothing kernel along time (length 8, newest on right).
            ema_w = torch.tensor([0.75 ** (7 - k) for k in range(8)], dtype=torch.float32)
            ema_w = ema_w / ema_w.sum()
            self.register_buffer("ema_kernel", ema_w.view(1, 1, 1, 8))

            self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=(3, 3))
            self.bn1 = nn.BatchNorm2d(32)
            self.conv2 = nn.Conv2d(32, 32, kernel_size=(3, 3), stride=(2, 1))
            self.bn2 = nn.BatchNorm2d(32)
            self.conv3 = nn.Conv2d(32, 32, kernel_size=(3, 3), stride=(2, 1))
            self.bn3 = nn.BatchNorm2d(32)
            self.act = nn.SiLU()

            freq_down = ((n_bins + 1) // 2 + 1) // 2
            self.freq_down = freq_down
            self.proj_in = nn.Linear(32 * freq_down, hidden_dim)
            self.gru = nn.GRU(
                hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=False
            )
            # Outputs per bin: 2*n_filter_taps complex subtraction taps + 2 polar CRM params.
            self.proj_out = nn.Linear(hidden_dim, n_bins * (2 * n_filter_taps + 2))
            nn.init.normal_(self.proj_out.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.proj_out.bias)

        def _causal_ema(self, x: Any) -> Any:
            # x: [B, F, T] -> [B, F, T] via causal 1D depthwise smoothing along T.
            b, f_b, t_f = x.shape
            padded = F.pad(x.reshape(b * f_b, 1, 1, t_f), (7, 0, 0, 0))
            out = F.conv2d(padded, self.ema_kernel)
            return out.reshape(b, f_b, t_f)

        def forward(self, mic_wave: Any, farend_wave: Any) -> Any:
            length = mic_wave.shape[-1]
            mic_rms = mic_wave.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
            far_rms_raw = farend_wave.pow(2).mean(dim=-1, keepdim=True).sqrt()
            far_active = (far_rms_raw > 1e-5).to(mic_wave.dtype)
            far_rms = far_rms_raw.clamp(min=1e-5)

            mic_norm = mic_wave / mic_rms
            far_norm = (farend_wave / far_rms) * far_active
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
            mic_abs = torch.abs(mic_spec)
            far_abs = torch.abs(far_spec)
            mic_mag = torch.log1p(mic_abs)
            far_mag = torch.log1p(far_abs)
            mic_scale = torch.clamp(mic_abs, min=1e-4)
            far_scale = torch.clamp(far_abs, min=1e-4)

            # Build causal lagged far-end spectra for multi-lag coherence & linear subtraction.
            n_lags_total = max(self.n_filter_taps, n_coh_lags)
            far_lags = [far_spec]
            for lag in range(1, n_lags_total):
                pad_l = torch.zeros_like(far_spec[..., :lag])
                far_lags.append(torch.cat([pad_l, far_spec[..., :-lag]], dim=-1))

            # Causal EMA cross-coherence across lags 0..2 (peaks near 1 on echo, drops on DT).
            mic_pow_ema = self._causal_ema(mic_abs.pow(2))
            cross_feats = []
            coh_list = []
            for lag in range(n_coh_lags):
                fl = far_lags[lag]
                fl_abs = torch.abs(fl)
                fl_scale = torch.clamp(fl_abs, min=1e-4)
                cross = mic_spec * fl.conj()
                cross_feats.append(cross.real / (mic_scale * fl_scale))
                cross_feats.append(cross.imag / (mic_scale * fl_scale))
                c_re = self._causal_ema(cross.real)
                c_im = self._causal_ema(cross.imag)
                fl_pow_ema = self._causal_ema(fl_abs.pow(2))
                coh = (c_re.pow(2) + c_im.pow(2)) / (mic_pow_ema * fl_pow_ema + 1e-6)
                coh_list.append(coh.clamp(0.0, 1.0))
            max_coh = torch.stack(coh_list, dim=0).amax(dim=0)

            feats = torch.stack(
                [
                    mic_spec.real / mic_scale,
                    mic_spec.imag / mic_scale,
                    mic_mag,
                    far_spec.real / far_scale,
                    far_spec.imag / far_scale,
                    far_mag,
                    mic_mag - far_mag,
                    *cross_feats,
                    max_coh,
                ],
                dim=1,
            )  # [B, 14, F, T]

            # Causal time padding (left=2, right=0) and symmetric freq padding (1, 1).
            h = self.act(self.bn1(self.conv1(F.pad(feats, (2, 0, 1, 1)))))
            h = self.act(self.bn2(self.conv2(F.pad(h, (2, 0, 1, 1)))))
            h = self.act(self.bn3(self.conv3(F.pad(h, (2, 0, 1, 1)))))

            b, c, f_d, t = h.shape
            seq = h.permute(0, 3, 1, 2).reshape(b, t, c * f_d)
            seq = self.proj_in(seq)
            seq, _ = self.gru(seq)
            raw = self.proj_out(seq).reshape(b, t, n_bins, 2 * self.n_filter_taps + 2)
            raw = raw.permute(0, 2, 1, 3)  # [B, F, T, 2*L + 2]

            # Stage 1: causal multi-lag subband linear echo subtraction.
            taps_raw = torch.tanh(raw[..., : 2 * self.n_filter_taps]) * 1.5
            echo_lin = torch.zeros_like(mic_spec)
            for lag in range(self.n_filter_taps):
                h_re = taps_raw[..., 2 * lag]
                h_im = taps_raw[..., 2 * lag + 1]
                echo_lin = echo_lin + torch.complex(h_re, h_im) * far_lags[lag]
            res_spec = mic_spec - echo_lin * far_active.unsqueeze(-1)

            # Stage 2: polarity-safe polar CRM (g > 0, |delta_phi| <= pi/3 -> Re(crm) > 0).
            raw_g = raw[..., -2]
            raw_phi = raw[..., -1]
            gain = torch.sigmoid(raw_g + 1.0) * 1.25
            delta_phi = (float(np.pi) / 3.0) * torch.tanh(raw_phi)
            crm = torch.complex(gain * torch.cos(delta_phi), gain * torch.sin(delta_phi))
            est_spec = res_spec * crm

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


def build_target_conditioned_mvdr_net(
    n_mics: int,
    *,
    n_fft: int = 512,
    hop: int = 160,
    hidden_dim: int = 128,
    num_layers: int = 2,
    ref_mic: int = 0,
    diag_loading: float = 5e-2,
    sample_rate_hz: int = 16000,
) -> Any:
    """Construct a distortionless target-conditioned neural mask MVDR beamformer (PyTorch).

    Eliminates target/interferer permutation ambiguity by explicitly conditioning
    on the target talker's relative inter-microphone arrival delays ``target_tdoa_s``
    (shape ``[B, M]``, seconds). Predicts speech and interference+noise TF masks
    ``(m_s, m_n)`` and outputs pure distortionless linear MVDR spatial filtering
    (no destructive nonlinear TF post-filter, preserving broadband speech for ASR).
    """
    torch = _require_torch()
    nn = torch.nn

    if n_mics < 2:
        raise ValueError("TargetConditionedMVDRNet requires at least 2 microphones")
    n_bins = n_fft // 2 + 1
    in_channels = n_mics + 4 * (n_mics - 1) + 2

    class TargetConditionedMVDRNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_mics = n_mics
            self.n_fft = n_fft
            self.hop = hop
            self.ref_mic = ref_mic
            self.diag_loading = diag_loading
            self.sample_rate_hz = sample_rate_hz
            self.register_buffer("window", torch.hann_window(n_fft))
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate_hz))
            self.register_buffer("freqs_hz", freqs)  # [F]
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
            # Predict 2 distortionless spatial covariance masks per bin: target speech & noise+interferer.
            self.proj_out = nn.Linear(hidden_dim * 2, n_bins * 2)

        def forward(
            self,
            mic_waves: Any,
            target_tdoa_s: Any | None = None,
            *,
            output_ref_mic: int | None = None,
        ) -> Any:
            b, m, length = mic_waves.shape
            if m != self.n_mics:
                raise ValueError(f"expected {self.n_mics} microphones, got {m}")
            out_ref = self.ref_mic if output_ref_mic is None else int(output_ref_mic)
            if target_tdoa_s is None:
                tdoa = mic_waves.new_zeros((b, m))
            else:
                tdoa = target_tdoa_s.to(device=mic_waves.device, dtype=mic_waves.dtype)
                if tdoa.ndim == 1:
                    tdoa = tdoa.unsqueeze(0).expand(b, -1)
            rel_tdoa = tdoa - tdoa[:, self.ref_mic : self.ref_mic + 1]  # [B, M]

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

            # Geometric target phase & unit-norm steering vector d(f) = exp(-j 2 pi f rel_tdoa)/sqrt(M).
            target_phase = (
                -2.0 * float(np.pi) * rel_tdoa[:, :, None] * self.freqs_hz[None, None, :]
            )  # [B, M, F]
            d_steer = torch.complex(torch.cos(target_phase), torch.sin(target_phase)) / float(
                np.sqrt(m)
            )  # [B, M, F]

            log_mag = torch.log1p(torch.abs(spec))  # [B, M, F, T]
            ref_angle = torch.angle(spec[:, self.ref_mic : self.ref_mic + 1])  # [B, 1, F, T]
            other_angle = torch.angle(spec[:, self.other_mics])  # [B, M-1, F, T]
            ipd_obs = other_angle - ref_angle  # [B, M-1, F, T]
            ipd_tgt = target_phase[:, self.other_mics, :, None]  # [B, M-1, F, 1]
            ipd_err = ipd_obs - ipd_tgt

            # Steered delay-and-sum spatial response & normalized beam power ratio in [0, 1].
            ds_spec = torch.einsum("bmf,bmft->bft", d_steer.conj(), spec)  # [B, F, T]
            ds_abs = torch.abs(ds_spec)
            x_norm = torch.sqrt(torch.sum(spec.abs().pow(2), dim=1) + 1e-8)  # [B, F, T]
            ds_ratio = (ds_abs / x_norm).clamp(0.0, 1.0).unsqueeze(1)  # [B, 1, F, T]
            ds_logmag = torch.log1p(ds_abs).unsqueeze(1)  # [B, 1, F, T]

            feats = torch.cat(
                [
                    log_mag,
                    torch.cos(ipd_obs),
                    torch.sin(ipd_obs),
                    torch.cos(ipd_err),
                    torch.sin(ipd_err),
                    ds_ratio,
                    ds_logmag,
                ],
                dim=1,
            )  # [B, M + 4*(M-1) + 2, F, T]

            h = self.conv_in(feats)
            _, c, f_d, t = h.shape
            seq = h.permute(0, 3, 1, 2).reshape(b, t, c * f_d)
            seq = self.proj_in(seq)
            seq, _ = self.gru(seq)
            masks = torch.sigmoid(self.proj_out(seq))
            masks = masks.reshape(b, t, f_bins, 2).permute(0, 2, 1, 3)
            m_s = masks[..., 0].clamp(1e-4, 1.0)
            m_n = masks[..., 1].clamp(1e-4, 1.0)

            x = spec.permute(0, 2, 1, 3)  # [B, F, M, T]
            r_s = torch.einsum("bft,bfmt,bfnt->bfmn", m_s, x, x.conj()) / (
                m_s.sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
            )
            # Light rank-1 geometric steering prior keeps target covariance locked on target seat.
            d_bfm = d_steer.permute(0, 2, 1)  # [B, F, M]
            d_outer = torch.einsum("bfm,bfn->bfmn", d_bfm, d_bfm.conj())
            trace_s = r_s.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1, keepdim=True).unsqueeze(-1)
            r_s_reg = r_s + 5e-3 * torch.clamp(trace_s, min=1e-6) * d_outer

            r_n = torch.einsum("bft,bfmt,bfnt->bfmn", m_n, x, x.conj()) / (
                m_n.sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
            )
            eye = torch.eye(m, dtype=r_n.dtype, device=r_n.device).view(1, 1, m, m)
            trace_n = r_n.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1, keepdim=True).unsqueeze(-1)
            r_n_load = r_n + self.diag_loading * torch.clamp(trace_n, min=1e-6) * eye

            r_inv_rs = torch.linalg.solve(r_n_load, r_s_reg)
            e_ref = torch.zeros(m, dtype=r_n.dtype, device=r_n.device)
            e_ref[out_ref] = 1.0
            num = torch.einsum("bfmn,n->bfm", r_inv_rs, e_ref)
            den = r_inv_rs.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
            den = torch.where(den.abs() < 1e-6, torch.ones_like(den), den)
            w = num / den

            mvdr_spec = torch.einsum("bfm,bfmt->bft", w.conj(), x)
            est_norm = torch.istft(
                mvdr_spec,
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=self.window,
                length=length,
            )
            return est_norm * arr_rms.squeeze(1)

    return TargetConditionedMVDRNet()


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
