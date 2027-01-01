"""Normal-incidence boundaries and profiles. Requires the optional materials extra."""

from .library import MaterialProfile, MaterialSource, MaterialSpec, load_material_profile
from .models import (
    Air,
    AirLayer,
    JCALModel,
    JCAModel,
    LimpMembrane,
    LimpSheet,
    MikiModel,
    PassiveImpedance,
    PermeableFacing,
    PorousStack,
    ResistiveFacing,
    ResistiveMaterial,
    ResistiveSheet,
    RigidAirGap,
)
from .randomizer import MaterialBounds, sample_material_profile

__all__ = [
    "Air",
    "AirLayer",
    "JCALModel",
    "JCAModel",
    "LimpMembrane",
    "LimpSheet",
    "MaterialBounds",
    "MaterialProfile",
    "MaterialSource",
    "MaterialSpec",
    "MikiModel",
    "PassiveImpedance",
    "PermeableFacing",
    "PorousStack",
    "ResistiveFacing",
    "ResistiveMaterial",
    "ResistiveSheet",
    "RigidAirGap",
    "load_material_profile",
    "sample_material_profile",
]
