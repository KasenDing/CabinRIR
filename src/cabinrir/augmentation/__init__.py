"""Optional signal augmentation outside the linear acoustic path."""

from .mixtures import (
    AECMixture,
    BeamformingMixture,
    NonlinearPlaybackConfig,
    sample_nonlinear_playback,
    synthesize_aec_mixture,
    synthesize_beamforming_mixture,
)
from .noise import NoiseMix, mix_noise
from .playback import clip_playback, memory_polynomial

__all__ = [
    "AECMixture",
    "BeamformingMixture",
    "NoiseMix",
    "NonlinearPlaybackConfig",
    "clip_playback",
    "memory_polynomial",
    "mix_noise",
    "sample_nonlinear_playback",
    "synthesize_aec_mixture",
    "synthesize_beamforming_mixture",
]
