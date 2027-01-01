"""Keep bare and covered stacks intact through sampling and wave export."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    AirLayer,
    JCALModel,
    JCAModel,
    LimpMembrane,
    LimpSheet,
    MassLawPanel,
    MaterialBounds,
    MaterialProfile,
    MikiModel,
    PassiveImpedance,
    PermeableFacing,
    PorousStack,
    ResistiveSheet,
    ThinPlate,
    load_material_profile,
    sample_material_profile,
)
from cabinrir.solvers.energy_bands import octave_centers, resolve_profile_bands

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
LAYERS = (
    MikiModel(12_000, 0.008),
    JCAModel(0.96, 9000, 1.1, 100e-6, 200e-6, 0.015),
    JCALModel(0.88, 32_000, 1.3, 85e-6, 165e-6, 0.012, 1.9e-9),
)


@pytest.fixture
def data() -> dict[str, Any]:
    raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    raw["sources"]["panel"] = dict(kind="illustrative", reference="test", conditions="synthetic")
    panel = raw["surfaces"]["headliner"]
    panel["model_source"] = "panel"
    panel["model"] = {
        "type": "porous_stack",
        "layers": [
            {"type": kind, **asdict(layer)} for kind, layer in zip(("miki", "jca", "jcal"), LAYERS)
        ],
        "air_gap": 0.012,
    }
    return raw


@pytest.fixture
def covered(data: dict[str, Any]) -> dict[str, Any]:
    data["sources"]["cushion"] = dict(data["sources"]["panel"], frequency_range_hz=[125, 8000])
    surfaces = data["surfaces"]
    stack = surfaces["headliner"]["model"]
    surfaces["seat_fabric"]["model"] = dict(
        type="permeable_facing", surface_mass=0.2, specific_resistance=400, backing=stack
    )
    surfaces["seat_leather"]["model"]["backing"] = stack
    for tag in ("seat_fabric", "seat_leather"):
        surfaces[tag]["backing_source"] = "cushion"
    return data


def _load(tmp_path: Path, data: dict[str, Any]) -> MaterialProfile:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    return load_material_profile(path)


@pytest.mark.parametrize(("count", "gap"), [(2, 0.0), (3, 0.012)])
def test_stack_sampling_and_ray_bands(
    tmp_path: Path, data: dict[str, Any], count: int, gap: float
) -> None:
    model = data["surfaces"]["headliner"]["model"]
    model["layers"] = model["layers"][:count]
    if not gap:
        del model["air_gap"]  # Omitted gap defaults to contact with the wall.
    profile = _load(tmp_path, data)
    model["air_gap"] = gap
    assert profile.to_dict() == data
    bounds = MaterialBounds(profiles=[profile], frequencies_hz=(250, 500, 1000, 2000, 4000, 8000))
    draw = sample_material_profile(seed=37, bounds=bounds)
    panel = draw.surfaces["headliner"]
    assert panel.model == PorousStack(layers=LAYERS[:count], air_gap=gap)
    assert draw.sources[panel.model_source] == profile.sources["panel"]
    assert _load(tmp_path, draw.to_dict()) == draw
    bands = resolve_profile_bands(draw, ["headliner"], 16000)["headliner"]
    np.testing.assert_allclose(bands["absorption"], panel.model.absorption(octave_centers(16000)))
    with pytest.raises(ValueError, match="headliner at 16000 Hz"):
        resolve_profile_bands(draw, ["headliner"], 48000)


def test_internal_air_keeps_its_position_and_limits(
    tmp_path: Path, covered: dict[str, Any]
) -> None:
    layers = covered["surfaces"]["headliner"]["model"]["layers"]
    layers.insert(1, {"type": "air_layer", "thickness": 0.02})
    profile = _load(tmp_path, covered)
    assert profile.to_dict() == covered
    path = "seat_fabric.model.backing.layers.1.thickness"
    bounds = MaterialBounds(
        profiles=[profile], frequencies_hz=[500, 1000, 4000], limits={path: (0.01, 0.02)}
    )
    draw = sample_material_profile(seed=37, bounds=bounds)
    assert _load(tmp_path, draw.to_dict()) == draw
    stack = PorousStack((LAYERS[0], AirLayer(0.02), *LAYERS[1:]), air_gap=0.012)
    assert draw.surfaces["headliner"].model == stack
    seat = draw.surfaces["seat_fabric"]
    assert seat.model.backing == stack
    assert draw.sources[seat.backing_source] == profile.sources["cushion"]
    with pytest.raises(ValueError, match="thickness"):
        MaterialBounds(profiles=[profile], frequencies_hz=[500], limits={path: (0, 0.015)})
    with pytest.raises(ValueError, match="8001 Hz"):
        MaterialBounds(profiles=[profile], frequencies_hz=[8001])


@pytest.mark.parametrize(
    "kind, sheet, field, limits",
    [
        ("limp_sheet", LimpSheet(0.075), "surface_mass", (0.07, 0.08)),
        ("resistive_sheet", ResistiveSheet(420), "specific_resistance", (400, 450)),
    ],
)
def test_buried_sheet_keeps_position_source_and_limit(
    tmp_path: Path,
    data: dict[str, Any],
    kind: str,
    sheet: LimpSheet | ResistiveSheet,
    field: str,
    limits: tuple[float, float],
) -> None:
    panel = data["surfaces"]["headliner"]
    panel["model"]["layers"].append({"type": kind, **asdict(sheet)})
    profile = _load(tmp_path, data)
    assert profile.to_dict() == data
    path = f"headliner.model.layers.3.{field}"
    bounds = MaterialBounds(
        profiles=[profile], frequencies_hz=[250, 1000, 4000], limits={path: limits}
    )
    draw = sample_material_profile(seed=37, bounds=bounds)
    assert _load(tmp_path, draw.to_dict()) == draw
    spec = draw.surfaces["headliner"]
    assert spec.model == PorousStack((*LAYERS, sheet), air_gap=0.012)
    assert draw.sources[spec.model_source] == profile.sources["panel"]
    bands = resolve_profile_bands(draw, ["headliner"], 16000)["headliner"]
    np.testing.assert_allclose(bands["absorption"], spec.model.absorption(octave_centers(16000)))
    with pytest.raises(ValueError, match=field):
        MaterialBounds(profiles=[profile], frequencies_hz=[1000], limits={path: (0, limits[0])})


@pytest.mark.parametrize(
    "element",
    [
        {"type": "limp_sheet", "surface_mass": 0.075},
        {"type": "air_layer", "thickness": 0.02},
        {"type": "resistive_sheet", "specific_resistance": 420},
    ],
)
def test_internal_element_needs_a_stack(
    tmp_path: Path, data: dict[str, Any], element: dict[str, Any]
) -> None:
    panel = data["surfaces"]["headliner"]
    stack = panel["model"]
    for bad in (element, dict(type="limp_membrane", surface_mass=0.1, backing=element)):
        panel["model"] = bad
        with pytest.raises(ValueError, match="headliner"):
            _load(tmp_path, data)
    panel["model"] = stack
    stack["layers"].insert(1, dict(element, thickness=0.01, surface_mass=0.075))
    with pytest.raises(ValueError, match="headliner"):
        _load(tmp_path, data)


def test_covered_seats_retain_backing_and_source_band(
    tmp_path: Path, covered: dict[str, Any]
) -> None:
    profile = _load(tmp_path, covered)
    assert profile.to_dict() == covered
    bounds = MaterialBounds(profiles=[profile], frequencies_hz=(250, 1000, 8000))
    draw = sample_material_profile(seed=37, bounds=bounds)
    assert sample_material_profile(seed=37, bounds=bounds) == _load(tmp_path, draw.to_dict())
    stack = PorousStack(LAYERS, air_gap=0.012)
    models = {
        "seat_fabric": PermeableFacing(0.2, 400, stack),
        "seat_leather": LimpMembrane(0.765, stack),
    }
    bands = resolve_profile_bands(draw, models, 16000)
    for tag, model in models.items():
        seat = draw.surfaces[tag]
        assert seat.model == model
        assert draw.sources[seat.backing_source] == profile.sources["cushion"]
        np.testing.assert_allclose(
            bands[tag]["absorption"], model.absorption(octave_centers(16000))
        )
    with pytest.raises(ValueError, match="seat_fabric.*cushion.*8001 Hz"):
        MaterialBounds(profiles=[draw], frequencies_hz=(250, 8001))


def test_terminal_load_replay_and_limits(tmp_path: Path, covered: dict[str, Any]) -> None:
    # All three surfaces share the stack, including both kinds of cover.
    stack = covered["surfaces"]["headliner"]["model"]
    stack["termination"] = dict(
        type="passive_impedance", branches=[[0.1, 410, 0]], frequency_range_hz=[250, 4000]
    )
    profile = _load(tmp_path, covered)
    assert profile.to_dict() == covered
    bounds = MaterialBounds(
        profiles=[profile],
        frequencies_hz=(250, 1000, 4000),
        limits={"headliner.model.termination.branches.0.0": (0.1, 0.1)},
    )
    draw = sample_material_profile(19, bounds=bounds)
    assert _load(tmp_path, draw.to_dict()) == draw
    for tag in ("headliner", "seat_fabric", "seat_leather"):
        surface = draw.surfaces[tag]
        assert not surface.supports_extended_reaction
        with pytest.raises(ValueError, match="termination"):
            surface.specular_gain([1000], incidence_cosine=0.5, extended_reaction=True)
        assert abs(surface.specular_gain([1000], incidence_cosine=0.5)[0]) <= 1
    with pytest.raises(ValueError, match="impedance requires"):
        MaterialBounds(profiles=[draw], frequencies_hz=(250, 4001))


def test_lined_panel_replay(tmp_path: Path, covered: dict[str, Any]) -> None:
    stack = covered["surfaces"]["headliner"]["model"]
    stack["termination"] = dict(type="mass_law_panel", surface_mass=6.24)
    profile = _load(tmp_path, covered)
    assert profile.to_dict() == covered
    bounds = MaterialBounds(
        profiles=[profile],
        frequencies_hz=(250, 4000),
        limits={"headliner.model.termination.surface_mass": (6.24, 6.24)},
    )
    draw = sample_material_profile(19, bounds=bounds)
    assert _load(tmp_path, draw.to_dict()) == draw
    for tag in ("headliner", "seat_fabric", "seat_leather"):
        surface = draw.surfaces[tag]
        assert surface.supports_extended_reaction
        gain = surface.specular_gain([1000], incidence_cosine=0.6, extended_reaction=True)
        assert abs(gain[0]) < 1
    body = draw.surfaces["headliner"]
    assert body.model.termination == MassLawPanel(6.24)
    loss = body.diffuse_absorption([1000], extended_reaction=True)
    assert 0 < body.model.diffuse_transmission([1000])[0] < loss[0] <= 1


def test_stack_termination_rejects_unknown_loads(tmp_path: Path, data: dict[str, Any]) -> None:
    class CustomLoad(PassiveImpedance):
        pass

    for bad in (
        LAYERS[0],
        ThinPlate(6.24, 30),
        CustomLoad(branches=((0, 410, 0),), frequency_range_hz=(250, 4000)),
    ):
        with pytest.raises(ValueError, match="termination"):
            PorousStack(LAYERS, termination=bad)
    stack = data["surfaces"]["headliner"]["model"]
    for item in (
        None,
        stack["layers"][0],
        {"type": "passive_impedance", "branches": []},
        dict(type="thin_plate", surface_mass=6.24, flexural_rigidity=30),
        dict(type="mass_law_panel", surface_mass=0),
    ):
        stack["termination"] = item
        with pytest.raises(ValueError, match="headliner"):
            _load(tmp_path, data)


@pytest.mark.parametrize(
    ("internal", "load"),
    [
        ("none", "rigid"),
        ("none", "fit"),
        ("sheet", "rigid"),
        ("sheet", "fit"),
        ("air", "fit"),
        ("sheet", "panel"),
    ],
)
def test_stack_wave_export(
    tmp_path: Path, covered: dict[str, Any], internal: str, load: str
) -> None:
    pytest.importorskip("scipy")
    h5py = pytest.importorskip("h5py")
    from cabinrir.solvers.pffdtd_boundary import fit_profile

    stack = covered["surfaces"]["headliner"]["model"]
    if load == "panel":
        stack["termination"] = dict(type="mass_law_panel", surface_mass=6.24)
    elif load == "fit":
        stack["termination"] = dict(
            type="passive_impedance", branches=[[0.03, 410, 0]], frequency_range_hz=[200, 2000]
        )
    if internal == "sheet":
        stack["layers"].insert(1, {"type": "limp_sheet", "surface_mass": 0.075})
    if internal == "air":
        stack["layers"].insert(1, {"type": "air_layer", "thickness": 0.02})
    tags = ("headliner", "seat_fabric", "seat_leather")
    fits = fit_profile(
        _load(tmp_path, covered),
        tags,
        air=Air(c0=343.2),
        time_step_s=0.999 / 16000,
        frequency_range_hz=(200, 2000),
        max_reflection_error=0.02,
    )
    for tag in tags:
        fit = fits[tag]
        assert fit.max_error <= 0.02
        path = tmp_path / f"{tag}.h5"
        fit.save(path)
        with h5py.File(path) as file:
            assert json.loads(file.attrs["model_json"]) == covered["surfaces"][tag]["model"]
            np.testing.assert_array_equal(file["DEF"][()], fit.coefficients)


@pytest.mark.parametrize("layers", [None, {}, [], [{}], [{"type": "resistive", "resistance": 500}]])
def test_invalid_json_layers(tmp_path: Path, data: dict[str, Any], layers: object) -> None:
    data["surfaces"]["headliner"]["model"]["layers"] = layers
    with pytest.raises(ValueError, match="headliner"):
        _load(tmp_path, data)


def test_invalid_stack_and_facing_nesting(tmp_path: Path, covered: dict[str, Any]) -> None:
    panel = covered["surfaces"]["headliner"]
    fabric = covered["surfaces"]["seat_fabric"]["model"]
    leather = covered["surfaces"]["seat_leather"]["model"]
    for model in (
        dict(type="porous_stack", layers=[panel["model"]]),
        dict(type="porous_stack", layers=[fabric]),
        dict(fabric, backing=leather),
        dict(leather, backing=fabric),
        dict(fabric, backing=dict(type="resistive", resistance=500)),
    ):
        panel["model"] = model
        with pytest.raises(ValueError, match="headliner"):
            _load(tmp_path, covered)
