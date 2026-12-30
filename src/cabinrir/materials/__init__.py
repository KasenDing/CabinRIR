"""Normal-incidence boundaries and profiles. Requires the optional materials extra."""

from .library import MaterialProfile, MaterialSource, MaterialSpec, load_material_profile
from .models import Air, JCALModel, JCAModel, LimpMembrane, MikiModel, ResistiveMaterial

__all__ = [
    "Air",
    "JCALModel",
    "JCAModel",
    "LimpMembrane",
    "MaterialProfile",
    "MaterialSource",
    "MaterialSpec",
    "MikiModel",
    "ResistiveMaterial",
    "load_material_profile",
]
