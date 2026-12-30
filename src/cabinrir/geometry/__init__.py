"""Cabin geometry inputs in SI units, with angles in degrees."""

from .layouts import front_phone_pose, headrest_speakers, pillar_microphones, resolve_transducers
from .spec import (
    CabinEnvelope,
    CabinSpec,
    DeviceSpec,
    InteriorSpec,
    OccupantSpec,
    TransducerSpec,
    load_cabin_spec,
)

__all__ = [
    "CabinEnvelope",
    "CabinSpec",
    "DeviceSpec",
    "InteriorSpec",
    "OccupantSpec",
    "TransducerSpec",
    "front_phone_pose",
    "headrest_speakers",
    "load_cabin_spec",
    "pillar_microphones",
    "resolve_transducers",
]
