"""Keep a textile, its rigid air space and their separate sources together."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("numpy")

from cabinrir.materials import (
    LimpMembrane,
    MaterialBounds,
    MaterialProfile,
    PermeableFacing,
    ResistiveFacing,
    RigidAirGap,
    load_material_profile,
    sample_material_profile,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
GAP = {"type": "rigid_air_gap", "depth": 0.1}


def _load(tmp_path: Path, data: dict[str, Any]) -> MaterialProfile:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return load_material_profile(path)


@pytest.mark.parametrize("moving", [False, True])
def test_textile_replay_and_source_limits(tmp_path: Path, moving: bool) -> None:
    data = load_material_profile(EXAMPLE).to_dict()
    source = dict(kind="illustrative", reference="synthetic tube")
    data["sources"]["cloth"] = dict(source, conditions="thin sheet", frequency_range_hz=[300, 2000])
    data["sources"]["fixture"] = dict(
        source, conditions="rigid rear wall", frequency_range_hz=[200, 1600]
    )
    model = dict(type="resistive_facing", specific_resistance=400, backing=GAP)
    if moving:
        model.update(type="permeable_facing", surface_mass=0.2)
    data["surfaces"]["occupant"].update(model=model, model_source="cloth", backing_source="fixture")
    profile = _load(tmp_path, data)
    assert profile.to_dict() == data
    depth = "occupant.model.backing.depth"
    bounds = MaterialBounds(
        profiles=[profile], frequencies_hz=[300, 1600], limits={depth: (0.1, 0.1)}
    )
    draw = sample_material_profile(seed=7, bounds=bounds)
    assert _load(tmp_path, draw.to_dict()) == draw
    surface = draw.surfaces["occupant"]
    gap = RigidAirGap(depth=0.1)
    assert surface.model == (
        PermeableFacing(0.2, 400, gap) if moving else ResistiveFacing(400, gap)
    )
    assert draw.sources[surface.model_source] == profile.sources["cloth"]
    assert draw.sources[surface.backing_source] == profile.sources["fixture"]
    assert not surface.supports_extended_reaction
    with pytest.raises(ValueError, match="extended reaction"):
        surface.specular_gain([500], incidence_cosine=0.5, extended_reaction=True)
    for hz, key in ((299, "cloth"), (1601, "fixture")):
        with pytest.raises(ValueError, match=rf"occupant.*{key}.*{hz} Hz"):
            MaterialBounds(profiles=[draw], frequencies_hz=[hz])
    with pytest.raises(ValueError, match="backing.depth"):
        MaterialBounds(profiles=[draw], frequencies_hz=[500], limits={depth: (0, 0.09)})


def test_reject_misplaced_air_space(tmp_path: Path) -> None:
    data = load_material_profile(EXAMPLE).to_dict()
    layer = data["surfaces"]["occupant"]["model"]
    for bad in (
        GAP,
        dict(type="limp_membrane", surface_mass=0.1, backing=GAP),
        dict(type="porous_stack", layers=[layer, GAP]),
        dict(type="porous_stack", layers=[layer], termination=GAP),
        dict(type="resistive_facing", specific_resistance=400, backing=dict(GAP, air_gap=0.02)),
    ):
        data["surfaces"]["occupant"]["model"] = bad
        with pytest.raises(ValueError, match="occupant"):
            _load(tmp_path, data)


def test_python_profiles_reject_bare_or_unregistered_gap() -> None:
    class CustomGap(RigidAirGap):
        pass

    surface = load_material_profile(EXAMPLE).surfaces["occupant"]
    with pytest.raises(ValueError):
        replace(surface, model=RigidAirGap(0.1))
    with pytest.raises(ValueError):
        replace(surface, model=ResistiveFacing(400, CustomGap(0.1)))
    with pytest.raises(ValueError):
        LimpMembrane(0.2, RigidAirGap(0.1))
