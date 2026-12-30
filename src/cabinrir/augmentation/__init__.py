"""Optional signal augmentation outside the linear acoustic path."""

from .noise import NoiseMix, mix_noise
from .playback import clip_playback, memory_polynomial

__all__ = ["NoiseMix", "clip_playback", "memory_polynomial", "mix_noise"]
