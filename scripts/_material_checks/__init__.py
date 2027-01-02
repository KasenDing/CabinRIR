"""Offline material comparisons for scripts/check_material_evidence.py."""

from pathlib import Path

from cabinrir.materials import MaterialProfile

EXAMPLE = Path(__file__).resolve().parents[2] / "configs/materials/illustrative_cabin.json"
DEFAULT_PROFILE = (
    Path(__file__).resolve().parents[2] / "configs/materials/default_automotive_materials.json"
)


def _unused_source_id(base: MaterialProfile, preferred: str) -> str:
    """Keep existing citations intact when adding an experimental construction."""
    while preferred in base.sources:
        preferred += "_"
    return preferred
