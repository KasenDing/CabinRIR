"""Coherent image-source checks on generated air cavities."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.geometry.interior import build_cabin
from cabinrir.geometry.shell import build_shell
from cabinrir.materials import Air, load_material_profile
from cabinrir.rendering import DirectPath, early_response

ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_material_profile(ROOT / "configs/materials/illustrative_cabin.json")
F = np.array([1500, 600, 1500, 4000])
SOURCE = DeviceSpec(position_m=(1.0, 0.05, 0.6), orientation_deg=(0, 0, 0))
MIC = DeviceSpec(position_m=(1.4, 0.05, 0.6), orientation_deg=(0, 0, 180))


def test_floor_image_and_local_directional_null() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    air = Air(c0=340)
    shell = build_shell(spec, c0=air.c0)
    args = dict(spec=spec, profile=PROFILE, air=air, frequencies_hz=F)

    # A vertical half-space pattern with a horizontal null isolates the floor.
    def down(bearing: tuple[float, ...], frequencies: np.ndarray) -> np.ndarray:
        return max(-bearing[2], 0) * np.exp(-2j * np.pi * frequencies * 0.0001)

    def cardioid(bearing: tuple[float, ...], frequencies: np.ndarray) -> float:
        return (1 + bearing[0]) / 2

    result = early_response(
        shell, source=SOURCE, receiver=MIC, source_gain=down, receiver_gain=cardioid, **args
    )
    assert result.paths[0].reflection is None and not result.paths[0].transfer.any()
    (floor,) = (path for path in result.paths if path.transfer.any())
    assert floor.reflection.tag == "carpet"
    assert floor.reflection.point_m == pytest.approx((1.2, 0.05, 0.0))
    length = np.hypot(0.4, 1.2)
    mu = 1.2 / length
    assert floor.distance_m == pytest.approx(length)
    assert floor.delay_s == pytest.approx(length / 340)
    assert floor.reflection.incidence_cosine == pytest.approx(mu)
    for bearing in (floor.departure_xyz, floor.arrival_xyz):
        assert bearing == pytest.approx((0.4 / length, 0, -mu))
    mat = PROFILE.surfaces["carpet"]
    z = mat.model.surface_impedance(F, air=air)
    reflection = (z - air.z0 / mu) / (z + air.z0 / mu)
    pressure = mu * (1 + 0.4 / length) / 2 * np.sqrt(1 - mat.scattering) * reflection
    expected = pressure * np.exp(-2j * np.pi * F * (length / 340 + 0.0001)) / (4 * np.pi * length)
    np.testing.assert_allclose(result.total, expected, atol=1e-14)
    np.testing.assert_array_equal(result.frequencies_hz, F)
    reverse = early_response(
        shell, source=MIC, receiver=SOURCE, source_gain=cardioid, receiver_gain=down, **args
    )
    np.testing.assert_allclose(reverse.total, expected, atol=1e-14)


def test_occupied_hatchback_visibility_and_complex_sum() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/hatchback.json")
    source = replace(SOURCE, position_m=(0.785, -0.55, 0.90))
    across = replace(MIC, position_m=(0.785, 0, 0.90))
    behind = replace(MIC, position_m=(1.32, -0.55, 0.90))
    args = dict(spec=spec, profile=PROFILE, frequencies_hz=F)
    for driver in (False, True):
        shell = build_cabin(spec, seats=True, occupants=driver)
        for receiver in (across, behind):
            response = early_response(shell, source=source, receiver=receiver, **args)
            paths = response.paths
            if driver and receiver == across:
                assert len(paths) == 3
                assert {p.reflection.tag for p in paths} == {
                    "glass_windshield",
                    "headliner",
                    "seat_fabric",
                }
            else:
                assert paths[0].reflection is None
                np.testing.assert_allclose(
                    paths[0].transfer, DirectPath(source, receiver).transfer(F)
                )
            assert np.linalg.norm(response.total) > 0
            np.testing.assert_allclose(response.total, np.sum([p.transfer for p in paths], axis=0))
            reverse = early_response(shell, source=receiver, receiver=source, **args)
            np.testing.assert_allclose(response.total, reverse.total, rtol=0, atol=1e-13)
            for a, b in zip(paths, reverse.paths, strict=True):
                assert a.reflection == b.reflection
                assert a.arrival_xyz == pytest.approx(b.departure_xyz)
                np.testing.assert_allclose(a.transfer, b.transfer, rtol=0, atol=1e-13)


def test_rejects_invalid_inputs_and_stale_geometry() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/sedan.json")
    shell = build_shell(spec)
    args = dict(spec=spec, profile=PROFILE, frequencies_hz=F, source=SOURCE, receiver=MIC)
    for bad in (
        {"receiver": SOURCE},
        {"receiver": replace(MIC, position_m=(1, 0, 0))},
        {"frequencies_hz": [500, 0]},
        {"frequencies_hz": [500, True]},
        {"source_gain": 1},
        {"source_gain": lambda d, f: [1, 2]},
        {"receiver_gain": lambda d, f: np.nan},
        {"profile": None},
    ):
        with pytest.raises(ValueError):
            early_response(shell, **{**args, **bad})
    stale = replace(shell, report=replace(shell.report, volume_m3=2.0))
    with pytest.raises(ValueError, match="verification"):
        early_response(stale, **args)


def test_no_visible_path_preserves_frequency_bins() -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/coupe.json")
    shell = build_cabin(spec, seats=True)
    result = early_response(
        shell,
        spec=spec,
        profile=PROFILE,
        source=replace(SOURCE, position_m=(0.69, -0.22, 0.30)),
        receiver=replace(MIC, position_m=(1.27, -0.62, 0.16)),
        frequencies_hz=F,
    )
    assert result.paths == ()
    np.testing.assert_array_equal(result.frequencies_hz, F)
    np.testing.assert_array_equal(result.total, np.zeros_like(F, dtype=np.complex128))
