"""Normal-incidence boundaries and profiles. Requires the optional materials extra."""

from .library import (
    MaterialProfile,
    MaterialSource,
    MaterialSpec,
    load_material_profile,
    partitioned_absorption_area,
)
from .models import (
    Air,
    AirLayer,
    JCALModel,
    JCAModel,
    LimpMembrane,
    LimpSheet,
    MassLawPanel,
    MikiModel,
    PassiveImpedance,
    PermeableFacing,
    PorousStack,
    ResistiveFacing,
    ResistiveMaterial,
    ResistiveSheet,
    RigidAirGap,
)
from .randomizer import MaterialBounds, compose_material_profile, sample_material_profile

__all__ = [
    "Air",
    "AirLayer",
    "JCALModel",
    "JCAModel",
    "LimpMembrane",
    "LimpSheet",
    "MassLawPanel",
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
    "compose_material_profile",
    "load_material_profile",
    "partitioned_absorption_area",
    "sample_material_profile",
]
