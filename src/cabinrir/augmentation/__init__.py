"""Optional signal augmentation outside the linear acoustic path."""

from .echo_path import (
    EchoPathPerturbationConfig,
    apply_echo_path_perturbation,
    sample_echo_path_perturbation,
)
from .mixtures import (
    AECMixture,
    BeamformingMixture,
    NonlinearPlaybackConfig,
    sample_nonlinear_playback,
    synthesize_aec_mixture,
    synthesize_beamforming_mixture,
)
from .noise import NoiseMix, mix_noise
from .playback import clip_playback, dc_block_playback, memory_polynomial

__all__ = [
    "AECMixture",
    "BeamformingMixture",
    "EchoPathPerturbationConfig",
    "NoiseMix",
    "NonlinearPlaybackConfig",
    "apply_echo_path_perturbation",
    "clip_playback",
    "dc_block_playback",
    "memory_polynomial",
    "mix_noise",
    "sample_echo_path_perturbation",
    "sample_nonlinear_playback",
    "synthesize_aec_mixture",
    "synthesize_beamforming_mixture",
]
