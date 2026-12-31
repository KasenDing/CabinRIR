"""Normal-incidence boundaries and profiles. Requires the optional materials extra."""

from .library import MaterialProfile, MaterialSource, MaterialSpec, load_material_profile
from .models import (
    Air,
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
)
from .randomizer import MaterialBounds, sample_material_profile

__all__ = [
    "Air",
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
    "load_material_profile",
    "sample_material_profile",
]
