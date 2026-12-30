"""Synthetic dimensional impedance branches through sampling and wave export."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    MaterialBounds,
    MaterialProfile,
    MaterialSource,
    PassiveImpedance,
    load_material_profile,
    sample_material_profile,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"
BRANCHES = ((0.04, 300, 400_000), (0.08, 800, 3_200_000))
BAND = (200, 2000)
MODEL = dict(
    type="passive_impedance",
    branches=[list(row) for row in BRANCHES],
    frequency_range_hz=list(BAND),
)


def _impedance(f: np.ndarray) -> np.ndarray:
    omega = 2 * np.pi * f
    a = 300 + 1j * (0.04 * omega - 400_000 / omega)
    b = 800 + 1j * (0.08 * omega - 3_200_000 / omega)
    return a * b / (a + b)


def test_parallel_branches_in_si_and_closed_band() -> None:
    rows, band = np.array(BRANCHES), list(BAND)
    model = PassiveImpedance(branches=rows, frequency_range_hz=band)
    rows[:] = 0
    band.clear()
    assert model.branches == BRANCHES and model.frequency_range_hz == BAND
    air = Air(c0=350)
    f = np.array([2000, 500, 200, 1000, 500])
    z = _impedance(f)
    np.testing.assert_allclose(model.surface_impedance(f, air=air), z, rtol=1e-13)
    alpha = 1 - np.abs((z - air.z0) / (z + air.z0)) ** 2
    np.testing.assert_allclose(model.absorption(f, air=air), alpha, rtol=1e-13)
    for outside in (np.nextafter(200, 0), np.nextafter(2000, np.inf)):
        with pytest.raises(ValueError):
            model.surface_impedance([500, outside])

    resistor = PassiveImpedance(branches=((0, 400, 0),), frequency_range_hz=BAND)
    np.testing.assert_allclose(resistor.surface_impedance(f), 400)


@pytest.mark.parametrize(
    "branches",
    [
        (),
        (0, 300, 0),
        ((0, 300),),
        ((0, 300, 0, 1),),
        ((-1, 300, 0),),
        ((0, 0, 0),),
        ((0, -1, 0),),
        ((0, 300, -1),),
        ((0, 300, np.nan),),
        ((np.inf, 300, 0),),
        ((0, True, 0),),
        ((0, 300, 0), (False, 300, 0)),
        np.ma.array(BRANCHES, mask=True),
    ],
)
def test_invalid_branches(branches: object) -> None:
    with pytest.raises(ValueError):
        PassiveImpedance(branches=branches, frequency_range_hz=BAND)


@pytest.mark.parametrize(
    "band", [(1,), (1, 2, 3), (0, 2), (2, 2), (2, 1), (True, 2), (1, np.inf), (np.nan, 2)]
)
def test_invalid_band(band: tuple) -> None:
    with pytest.raises(ValueError):
        PassiveImpedance(branches=BRANCHES, frequency_range_hz=band)


@pytest.fixture
def profile() -> MaterialProfile:
    base = load_material_profile(EXAMPLE)
    source = MaterialSource(
        kind="illustrative",
        reference="Synthetic two-branch panel",
        conditions="Normal incidence",
        frequency_range_hz=(250, 3000),
    )
    door = replace(
        base.surfaces["door_panel"],
        model=PassiveImpedance(branches=BRANCHES, frequency_range_hz=BAND),
        model_source="panel",
    )
    return replace(
        base,
        sources={**base.sources, "panel": source},
        surfaces={**base.surfaces, "door_panel": door},
    )


def test_sample_replay_and_independent_limits(profile: MaterialProfile, tmp_path: Path) -> None:
    candidates = (load_material_profile(EXAMPLE), profile)
    with pytest.raises(ValueError, match="door_panel.*panel.*200 Hz"):
        MaterialBounds(profiles=candidates, frequencies_hz=[200])
    with pytest.raises(ValueError, match="door_panel"):
        MaterialBounds(profiles=candidates, frequencies_hz=[2100])
    bounds = MaterialBounds(profiles=candidates, frequencies_hz=[250, 1000, 2000])
    sample = sample_material_profile(seed=19, bounds=bounds)
    assert sample == sample_material_profile(seed=19, bounds=bounds)
    data = sample.to_dict()
    assert data["surfaces"]["door_panel"]["model"] == MODEL
    assert sample.sources[sample.surfaces["door_panel"].model_source] == profile.sources["panel"]
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    assert load_material_profile(path) == sample


def test_wave_export_retains_original_si_model(profile: MaterialProfile, tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    h5py = pytest.importorskip("h5py")
    from cabinrir.solvers.pffdtd_boundary import fit_profile

    air = Air(c0=343.2)
    fit = fit_profile(
        profile,
        ["door_panel"],
        air=air,
        time_step_s=0.999 / 16000,
        frequency_range_hz=(250, 1800),
        max_branches=2,
        max_reflection_error=0.025,
    )["door_panel"]
    f = np.linspace(250, 1800, 1001)
    z = _impedance(f)
    np.testing.assert_allclose(fit.reflection(f), (z - air.z0) / (z + air.z0), rtol=0, atol=0.025)
    path = tmp_path / "panel.h5"
    fit.save(path)
    with h5py.File(path, "r") as saved:
        assert json.loads(saved.attrs["model_json"]) == MODEL
        np.testing.assert_array_equal(saved.attrs["frequency_range_hz"], (250, 1800))
        np.testing.assert_array_equal(saved["DEF"][()], fit.coefficients)
