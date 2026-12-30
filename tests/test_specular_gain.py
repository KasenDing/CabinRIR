"""Locally reacting plane waves on synthetic boundaries."""

from dataclasses import replace

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import Air, MaterialSpec, MikiModel, ResistiveMaterial

SEAT = MaterialSpec(
    model=MikiModel(16_000, 0.08), scattering=0.36, model_source="test", scattering_source="test"
)


def test_normal_incidence_matches_absorption() -> None:
    f = np.geomspace(161, 15_999, 257)
    gain = SEAT.specular_gain(f, incidence_cosine=1)
    expected = (1 - SEAT.scattering) * (1 - SEAT.model.absorption(f))
    np.testing.assert_allclose(abs(gain) ** 2, expected, atol=1e-14)


def test_oblique_gain_retains_phase_and_frequency_order() -> None:
    # Independent impedances from test_materials.py with Z0 / cos(theta) = 825.944 Pa·s/m.
    gain = SEAT.specular_gain([1000, 250], incidence_cosine=np.float32(0.5))
    expected = [-0.107830343970543 - 0.105127452821493j, 0.066059473588537 - 0.468834473117958j]
    assert gain.dtype == np.complex128
    np.testing.assert_allclose(gain, expected, rtol=1e-12)


def test_matched_resistance_depends_on_angle() -> None:
    air = Air(rho0=1.1, c0=350)
    matched = replace(SEAT, model=ResistiveMaterial(air.z0))
    assert matched.specular_gain([500], incidence_cosine=1, air=air)[0] == 0
    gain = matched.specular_gain([500], incidence_cosine=0.5, air=air)
    np.testing.assert_allclose(gain, [-0.8 / 3])
    oblique = replace(matched, model=ResistiveMaterial(2 * air.z0))
    assert oblique.specular_gain([500], incidence_cosine=0.5, air=air)[0] == 0


@pytest.mark.parametrize("cosine", [1e-8, 0.3, 0.75])
@pytest.mark.parametrize("scattering", [0.1, 0.6, 1.0])
def test_energy_partition(cosine: float, scattering: float) -> None:
    air = Air(rho0=1.15, c0=351)
    f = [250, 1000, 4000]
    z = SEAT.model.surface_impedance(f, air=air)
    load = air.z0 / cosine
    absorbed = 4 * load * z.real / abs(z + load) ** 2
    diffuse = scattering * (1 - absorbed)
    surface = replace(SEAT, scattering=scattering)
    gain = surface.specular_gain(f, incidence_cosine=cosine, air=air)
    np.testing.assert_allclose(abs(gain) ** 2 + diffuse + absorbed, 1, rtol=1e-14)
    if scattering == 1:
        assert not gain.any()


@pytest.mark.parametrize("bad", [True, 0, -0.1, 1.01, np.inf, np.nan, 1j, "1", [0.5]])
def test_invalid_incidence(bad: object) -> None:
    with pytest.raises(ValueError, match="incidence_cosine"):
        SEAT.specular_gain([500], incidence_cosine=bad)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        500,
        [[500]],
        [0],
        [-1],
        [np.nan],
        [np.inf],
        [1j],
        [500, True],
        np.ma.array([200, 400], mask=[False, True]),
    ],
)
def test_invalid_frequency_vector(bad: object) -> None:
    resistive = replace(SEAT, model=ResistiveMaterial(500))
    with pytest.raises(ValueError, match="f_hz"):
        resistive.model.surface_impedance(bad)
    with pytest.raises(ValueError, match="f_hz"):
        resistive.specular_gain(bad, incidence_cosine=1)


def test_fully_scattered_surface_still_checks_inputs() -> None:
    diffuse = replace(SEAT, scattering=1)
    for endpoint in (160, 16_000):
        with pytest.raises(ValueError, match="Miki"):
            diffuse.specular_gain([500, endpoint], incidence_cosine=1)
    with pytest.raises(ValueError, match="Air"):
        diffuse.specular_gain([500], incidence_cosine=1, air=None)
