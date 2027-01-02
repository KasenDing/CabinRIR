"""Deterministic AEC and multi-microphone beamforming mixture synthesis.

All nonlinear loudspeaker processing and synchronized driving noise mixing stay
strictly outside the linear acoustic impulse response tensors (Guardrail #5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..solvers._arrays import finite_numbers
from .echo_path import EchoPathPerturbationConfig, apply_echo_path_perturbation
from .noise import _rms_db, mix_noise
from .playback import clip_playback, dc_block_playback, memory_polynomial

if TYPE_CHECKING:
    from ..solvers.rir_tensor import RIRTensor


def _scalar_db(value: object, name: str) -> float:
    scalar = finite_numbers(value, name)
    if scalar.ndim or not np.isfinite(scalar):
        raise ValueError(f"{name} must be a finite scalar")
    return float(scalar)


def _scale_component(
    reference: NDArray[np.float64],
    component: NDArray[np.float64],
    ratio_db: float,
    *,
    ref_name: str,
    comp_name: str,
) -> tuple[NDArray[np.float64], float]:
    """Scale component so 10*log10(||reference||^2 / ||gain*component||^2) == ratio_db."""
    gain_db = _rms_db(reference, ref_name) - _rms_db(component, comp_name) - ratio_db
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gain = float(np.power(10.0, gain_db / 20.0))
        scaled = gain * component
    if not np.isfinite(gain) or gain <= 0 or not np.isfinite(scaled).all():
        raise ValueError(f"requested {comp_name} scaling exceeds float64 range")
    if not np.any(scaled):
        raise ValueError(f"requested {comp_name} scaling underflows to zero")
    return scaled, gain


def _align_length(signal: NDArray[np.float64], length: int) -> NDArray[np.float64]:
    if signal.shape[1] >= length:
        return np.ascontiguousarray(signal[:, :length], dtype=np.float64)
    return np.pad(signal, ((0, 0), (0, length - signal.shape[1])), mode="constant")


@dataclass(frozen=True)
class NonlinearPlaybackConfig:
    """Optional deterministic distortion applied to far-end playback before linear RIRs."""

    clip_mode: Literal["hard", "soft"] | None = None
    clip_threshold: float | None = None
    polynomial_coefficients: NDArray[np.float64] | None = None
    neg_clip_threshold: float | None = None
    dc_block: bool = False

    def __post_init__(self) -> None:
        if (self.clip_mode is None) != (self.clip_threshold is None):
            raise ValueError("clip_mode and clip_threshold must both be set or both omitted")
        if self.clip_mode is None and self.neg_clip_threshold is not None:
            raise ValueError("neg_clip_threshold requires clip_mode and clip_threshold")
        if type(self.dc_block) is not bool:
            raise ValueError("dc_block must be a boolean")
        if self.clip_mode is not None:
            if not isinstance(self.clip_mode, str) or self.clip_mode not in ("hard", "soft"):
                raise ValueError("clip_mode must be 'hard' or 'soft'")
            limit = finite_numbers(self.clip_threshold, "clip_threshold")
            if limit.ndim or not np.isfinite(limit) or limit <= 0:
                raise ValueError("clip_threshold must be a positive scalar")
            object.__setattr__(self, "clip_threshold", float(limit))
            if self.neg_clip_threshold is not None:
                neg_lim = finite_numbers(self.neg_clip_threshold, "neg_clip_threshold")
                if neg_lim.ndim or not np.isfinite(neg_lim) or neg_lim <= 0:
                    raise ValueError("neg_clip_threshold must be a positive scalar")
                object.__setattr__(self, "neg_clip_threshold", float(neg_lim))
        if self.polynomial_coefficients is not None:
            bank = finite_numbers(self.polynomial_coefficients, "polynomial_coefficients").copy()
            if bank.ndim != 3 or not bank.size:
                raise ValueError("polynomial_coefficients must have shape [sources, powers, taps]")
            bank.setflags(write=False)
            object.__setattr__(self, "polynomial_coefficients", bank)

    def apply(self, farend_dry: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return distorted far-end playback tracks without modifying the dry reference."""
        drive = farend_dry
        if self.clip_mode is not None:
            assert self.clip_threshold is not None
            drive = clip_playback(
                drive,
                mode=self.clip_mode,
                threshold=self.clip_threshold,
                neg_threshold=self.neg_clip_threshold,
            )
        if self.polynomial_coefficients is not None:
            drive = memory_polynomial(drive, coefficients=self.polynomial_coefficients)
        if self.dc_block:
            drive = dc_block_playback(drive)
        return drive


def sample_nonlinear_playback(
    n_sources: int,
    *,
    seed: int,
    memory_taps: int = 3,
    clip_threshold_range: tuple[float, float] = (0.65, 0.95),
    profile: Literal["default", "automotive_rich"] = "default",
) -> NonlinearPlaybackConfig:
    """Deterministically sample mild-to-moderate automotive loudspeaker nonlinearity.

    Linear tap 0 is fixed at 1.0 for every source; delayed linear taps and
    2nd/3rd-order memory polynomial terms decay exponentially with delay.
    With ``profile="automotive_rich"``, adds asymmetric suspension clipping,
    stronger 2nd/3rd-order excursion harmonics, and AC-coupled DC blocking.
    """
    if type(n_sources) is not int or n_sources <= 0:
        raise ValueError("n_sources must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(memory_taps) is not int or memory_taps <= 0:
        raise ValueError("memory_taps must be a positive integer")
    if profile not in ("default", "automotive_rich"):
        raise ValueError("profile must be 'default' or 'automotive_rich'")
    if (
        not isinstance(clip_threshold_range, tuple)
        or len(clip_threshold_range) != 2
        or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or x <= 0
            for x in clip_threshold_range
        )
        or clip_threshold_range[0] > clip_threshold_range[1]
    ):
        raise ValueError("clip_threshold_range must be an ordered pair of positive scalars")

    rng = np.random.default_rng(seed)
    clip_mode: Literal["hard", "soft"] = "soft" if int(rng.integers(2)) == 0 else "hard"
    low, high = clip_threshold_range
    threshold = float(rng.uniform(low, high))

    coeffs = np.zeros((n_sources, 3, memory_taps), dtype=np.float64)
    delays = np.arange(memory_taps, dtype=np.float64)
    linear_decay = np.exp(-0.7 * delays)
    nonlinear_decay = np.exp(-0.8 * delays)
    coeffs[:, 0, 0] = 1.0
    if profile == "default":
        if memory_taps > 1:
            coeffs[:, 0, 1:] = (
                rng.uniform(-0.08, 0.08, size=(n_sources, memory_taps - 1)) * (linear_decay[1:])
            )
        coeffs[:, 1, :] = rng.uniform(-0.06, 0.06, size=(n_sources, memory_taps)) * nonlinear_decay
        coeffs[:, 2, :] = rng.uniform(-0.12, 0.12, size=(n_sources, memory_taps)) * nonlinear_decay
        return NonlinearPlaybackConfig(
            clip_mode=clip_mode,
            clip_threshold=threshold,
            polynomial_coefficients=coeffs,
        )

    # Richer automotive door-woofer profile: asymmetric saturation + stronger memory distortion.
    asym_ratio = float(rng.uniform(0.75, 1.25))
    neg_threshold = float(np.clip(threshold * asym_ratio, 0.35, 1.25))
    if memory_taps > 1:
        coeffs[:, 0, 1:] = (
            rng.uniform(-0.12, 0.12, size=(n_sources, memory_taps - 1)) * linear_decay[1:]
        )
    coeffs[:, 1, :] = rng.uniform(-0.14, 0.14, size=(n_sources, memory_taps)) * nonlinear_decay
    coeffs[:, 2, :] = rng.uniform(-0.22, 0.22, size=(n_sources, memory_taps)) * nonlinear_decay
    return NonlinearPlaybackConfig(
        clip_mode=clip_mode,
        clip_threshold=threshold,
        neg_clip_threshold=neg_threshold,
        polynomial_coefficients=coeffs,
        dc_block=True,
    )


class AECMixture(NamedTuple):
    """Synchronized multi-microphone AEC mixture with exact ground-truth components."""

    mic_mix: NDArray[np.float64]
    farend_ref: NDArray[np.float64]
    echo_mic: NDArray[np.float64]
    nearend_mic: NDArray[np.float64]
    noise_mic: NDArray[np.float64]
    echo_gain: float
    noise_gain: float
    noise_offset_samples: int | None


class BeamformingMixture(NamedTuple):
    """Synchronized multi-microphone beamforming mixture with exact ground-truth components."""

    mic_mix: NDArray[np.float64]
    target_mic: NDArray[np.float64]
    interferer_mic: NDArray[np.float64]
    noise_mic: NDArray[np.float64]
    interferer_gain: float
    noise_gain: float
    noise_offset_samples: int | None


def synthesize_aec_mixture(
    echo_rir: RIRTensor,
    farend_dry: ArrayLike,
    *,
    sample_rate_hz: int,
    seed: int,
    nearend_rir: RIRTensor | None = None,
    nearend_dry: ArrayLike | None = None,
    ser_db: float | None = None,
    playback: NonlinearPlaybackConfig | None = None,
    echo_perturbation: EchoPathPerturbationConfig | None = None,
    noise: ArrayLike | None = None,
    noise_sample_rate_hz: int | None = None,
    snr_db: float | None = None,
    keep_tail: bool = False,
) -> AECMixture:
    """Render a deterministic AEC mixture while preserving the clean far-end reference.

    Nonlinear playback distortion is applied strictly before linear RIR convolution,
    optional causal micro time-varying echo-path perturbation is applied strictly
    after linear convolution, and neither alters ``farend_ref`` or the linear
    ``RIRTensor`` instances.
    In double-talk, ``ser_db`` calibrates near-end-to-echo array RMS ratio and
    ``snr_db`` calibrates near-end-to-noise array RMS ratio. In single-talk
    (``nearend_dry=None``), ``snr_db`` calibrates echo-to-noise array RMS ratio.
    """
    from ..rendering.linear import render_microphones

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(keep_tail) is not bool:
        raise ValueError("keep_tail must be a boolean")
    if (nearend_rir is None) != (nearend_dry is None):
        raise ValueError("nearend_rir and nearend_dry must both be provided or both omitted")
    if nearend_dry is None and ser_db is not None:
        raise ValueError("ser_db requires nearend_rir and nearend_dry")
    if (noise is None) != (snr_db is None):
        raise ValueError("noise and snr_db must both be provided or both omitted")
    if noise is not None and noise_sample_rate_hz is None:
        raise ValueError("noise_sample_rate_hz is required when noise is provided")
    if noise is None and noise_sample_rate_hz is not None:
        raise ValueError("noise_sample_rate_hz requires noise")
    if playback is not None and not isinstance(playback, NonlinearPlaybackConfig):
        raise ValueError("playback must be a NonlinearPlaybackConfig or None")
    if echo_perturbation is not None and not isinstance(
        echo_perturbation, EchoPathPerturbationConfig
    ):
        raise ValueError("echo_perturbation must be an EchoPathPerturbationConfig or None")

    farend = finite_numbers(farend_dry, "farend_dry").copy()
    if farend.ndim != 2 or not farend.size:
        raise ValueError("farend_dry must have nonempty shape [sources, samples]")
    base_len = farend.shape[1]

    drive = playback.apply(farend) if playback is not None else farend
    echo_full = render_microphones(echo_rir, drive, sample_rate_hz=sample_rate_hz)
    if echo_perturbation is not None:
        echo_full = apply_echo_path_perturbation(
            echo_full, sample_rate_hz=sample_rate_hz, config=echo_perturbation
        )
    receivers = echo_full.shape[0]

    if nearend_rir is not None and nearend_dry is not None:
        nearend = finite_numbers(nearend_dry, "nearend_dry")
        if nearend.ndim != 2 or nearend.shape[1] != base_len:
            raise ValueError("nearend_dry must have shape [sources, samples] matching farend_dry")
        nearend_full = render_microphones(nearend_rir, nearend, sample_rate_hz=sample_rate_hz)
        if nearend_full.shape[0] != receivers:
            raise ValueError("nearend_rir receiver count must match echo_rir")
        out_len = max(echo_full.shape[1], nearend_full.shape[1]) if keep_tail else base_len
        echo_mic = _align_length(echo_full, out_len)
        nearend_mic = _align_length(nearend_full, out_len)
    else:
        out_len = echo_full.shape[1] if keep_tail else base_len
        echo_mic = _align_length(echo_full, out_len)
        nearend_mic = np.zeros_like(echo_mic)

    echo_gain = 1.0
    if ser_db is not None:
        echo_mic, echo_gain = _scale_component(
            nearend_mic,
            echo_mic,
            _scalar_db(ser_db, "ser_db"),
            ref_name="nearend_mic",
            comp_name="echo_mic",
        )

    noise_gain = 0.0
    noise_offset: int | None = None
    if noise is not None:
        assert snr_db is not None and noise_sample_rate_hz is not None
        snr_target = _scalar_db(snr_db, "snr_db")
        ref_signal = nearend_mic if nearend_dry is not None else echo_mic
        mixed = mix_noise(
            ref_signal,
            noise,
            sample_rate_hz=sample_rate_hz,
            noise_sample_rate_hz=noise_sample_rate_hz,
            snr_db=snr_target,
            seed=seed,
        )
        noise_gain = mixed.gain
        noise_offset = mixed.offset_samples
        noise_mic = mixed.samples - ref_signal
    else:
        noise_mic = np.zeros_like(echo_mic)

    mic_mix = nearend_mic + echo_mic + noise_mic
    return AECMixture(
        mic_mix=mic_mix,
        farend_ref=farend,
        echo_mic=echo_mic,
        nearend_mic=nearend_mic,
        noise_mic=noise_mic,
        echo_gain=echo_gain,
        noise_gain=noise_gain,
        noise_offset_samples=noise_offset,
    )


def synthesize_beamforming_mixture(
    target_rir: RIRTensor,
    target_dry: ArrayLike,
    *,
    sample_rate_hz: int,
    seed: int,
    interferer_rir: RIRTensor | None = None,
    interferer_dry: ArrayLike | None = None,
    sir_db: float | None = None,
    noise: ArrayLike | None = None,
    noise_sample_rate_hz: int | None = None,
    snr_db: float | None = None,
    keep_tail: bool = False,
) -> BeamformingMixture:
    """Render a deterministic multi-microphone target + interferer + driving-noise mixture.

    ``sir_db`` calibrates the array-wide target-to-interferer RMS ratio and
    ``snr_db`` calibrates the array-wide target-to-noise RMS ratio.
    """
    from ..rendering.linear import render_microphones

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(keep_tail) is not bool:
        raise ValueError("keep_tail must be a boolean")
    if (interferer_rir is None) != (interferer_dry is None):
        raise ValueError("interferer_rir and interferer_dry must both be provided or both omitted")
    if interferer_dry is None and sir_db is not None:
        raise ValueError("sir_db requires interferer_rir and interferer_dry")
    if (noise is None) != (snr_db is None):
        raise ValueError("noise and snr_db must both be provided or both omitted")
    if noise is not None and noise_sample_rate_hz is None:
        raise ValueError("noise_sample_rate_hz is required when noise is provided")
    if noise is None and noise_sample_rate_hz is not None:
        raise ValueError("noise_sample_rate_hz requires noise")

    target = finite_numbers(target_dry, "target_dry")
    if target.ndim != 2 or not target.size:
        raise ValueError("target_dry must have nonempty shape [sources, samples]")
    base_len = target.shape[1]

    target_full = render_microphones(target_rir, target, sample_rate_hz=sample_rate_hz)
    receivers = target_full.shape[0]

    if interferer_rir is not None and interferer_dry is not None:
        interferer = finite_numbers(interferer_dry, "interferer_dry")
        if interferer.ndim != 2 or interferer.shape[1] != base_len:
            raise ValueError(
                "interferer_dry must have shape [sources, samples] matching target_dry"
            )
        interf_full = render_microphones(interferer_rir, interferer, sample_rate_hz=sample_rate_hz)
        if interf_full.shape[0] != receivers:
            raise ValueError("interferer_rir receiver count must match target_rir")
        out_len = max(target_full.shape[1], interf_full.shape[1]) if keep_tail else base_len
        target_mic = _align_length(target_full, out_len)
        interferer_mic = _align_length(interf_full, out_len)
    else:
        out_len = target_full.shape[1] if keep_tail else base_len
        target_mic = _align_length(target_full, out_len)
        interferer_mic = np.zeros_like(target_mic)

    interferer_gain = 1.0 if interferer_dry is not None else 0.0
    if sir_db is not None:
        interferer_mic, interferer_gain = _scale_component(
            target_mic,
            interferer_mic,
            _scalar_db(sir_db, "sir_db"),
            ref_name="target_mic",
            comp_name="interferer_mic",
        )

    noise_gain = 0.0
    noise_offset: int | None = None
    if noise is not None:
        assert snr_db is not None and noise_sample_rate_hz is not None
        snr_target = _scalar_db(snr_db, "snr_db")
        mixed = mix_noise(
            target_mic,
            noise,
            sample_rate_hz=sample_rate_hz,
            noise_sample_rate_hz=noise_sample_rate_hz,
            snr_db=snr_target,
            seed=seed,
        )
        noise_gain = mixed.gain
        noise_offset = mixed.offset_samples
        noise_mic = mixed.samples - target_mic
    else:
        noise_mic = np.zeros_like(target_mic)

    mic_mix = target_mic + interferer_mic + noise_mic
    return BeamformingMixture(
        mic_mix=mic_mix,
        target_mic=target_mic,
        interferer_mic=interferer_mic,
        noise_mic=noise_mic,
        interferer_gain=interferer_gain,
        noise_gain=noise_gain,
        noise_offset_samples=noise_offset,
    )
