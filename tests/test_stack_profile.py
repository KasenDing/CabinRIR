"""Keep a synthetic headliner assembly intact through sampling and wave export."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    JCALModel,
    JCAModel,
    MaterialBounds,
    MaterialProfile,
    MikiModel,
    PorousStack,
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


def test_stack_wave_export(tmp_path: Path, data: dict[str, Any]) -> None:
    pytest.importorskip("scipy")
    h5py = pytest.importorskip("h5py")
    from cabinrir.solvers.pffdtd_boundary import fit_profile

    fits = fit_profile(
        _load(tmp_path, data),
        ["headliner"],
        air=Air(c0=343.2),
        time_step_s=0.999 / 16000,
        frequency_range_hz=(200, 2000),
        max_reflection_error=0.02,
    )
    fit = fits["headliner"]
    assert fit.max_error <= 0.02
    path = tmp_path / "headliner.h5"
    fit.save(path)
    with h5py.File(path) as file:
        assert json.loads(file.attrs["model_json"]) == data["surfaces"]["headliner"]["model"]
        np.testing.assert_array_equal(file["DEF"][()], fit.coefficients)


@pytest.mark.parametrize("layers", [None, {}, [], [{}], [{"type": "resistive", "resistance": 500}]])
def test_invalid_json_layers(tmp_path: Path, data: dict[str, Any], layers: object) -> None:
    data["surfaces"]["headliner"]["model"]["layers"] = layers
    with pytest.raises(ValueError, match="headliner"):
        _load(tmp_path, data)


def test_stack_cannot_be_nested(tmp_path: Path, data: dict[str, Any]) -> None:
    panel = data["surfaces"]["headliner"]
    stack = panel["model"]
    for model in (
        dict(type="porous_stack", layers=[stack], air_gap=0.0),
        dict(type="limp_membrane", surface_mass=0.4, backing=stack),
        dict(type="permeable_facing", surface_mass=0.2, specific_resistance=400, backing=stack),
    ):
        panel["model"] = model
        with pytest.raises(ValueError, match="headliner"):
            _load(tmp_path, data)
