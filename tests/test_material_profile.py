"""Profiles preserve the origins of each boundary, its layers and scattering."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    JCALModel,
    JCAModel,
    KelvinVoigtPlate,
    LimpMembrane,
    MassLawPanel,
    MaterialProfile,
    MikiModel,
    PorousStack,
    ResistiveFacing,
    ResistiveMaterial,
    RigidAirGap,
    ThinPlate,
    compose_material_profile,
    load_material_profile,
)
from cabinrir.materials.library import _model_dict
from cabinrir.surfaces import SURFACE_TAGS

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/materials/illustrative_cabin.json"


@pytest.mark.parametrize("angle", [0, 37, 75, 90])
def test_absorption_range_matches_pressure_over_angles(angle: int) -> None:
    profile = load_material_profile(EXAMPLE)
    f = [2050, 500, 1000, 500]
    air = Air(rho0=1.16, c0=351)
    u = np.cos(np.deg2rad(np.linspace(0, angle, 32769)))
    for tag in ("seat_fabric", "seat_leather", "headliner", "carpet", "dashboard_trim"):
        z = profile.surfaces[tag].model.surface_impedance(f, air=air)[:, None] / air.z0
        alpha = 1 - abs((z * u - 1) / (z * u + 1)) ** 2
        result = profile.absorption_range(tag, f, air=air, max_angle_deg=angle)
        expected = np.column_stack((alpha.min(axis=1), alpha.max(axis=1)))
        np.testing.assert_allclose(result, expected, atol=1e-6, rtol=0)
        if not angle:
            np.testing.assert_array_equal(result[:, 0], result[:, 1])


def test_absorption_range_resolves_grazing_peak_and_velocity_node() -> None:
    profile = load_material_profile(EXAMPLE)
    tag = "dashboard_trim"
    air = Air()
    for ratio in (0.5, 1, 2, 1e12):
        panel = replace(profile.surfaces[tag], model=ResistiveMaterial(air.z0 * ratio))
        candidate = replace(profile, surfaces={**profile.surfaces, tag: panel})
        low, high = candidate.absorption_range(tag, [1000])[0]
        assert low == 0
        assert high == pytest.approx(1 if ratio >= 1 else 4 * ratio / (1 + ratio) ** 2)

    gap = RigidAirGap(depth=air.c0 / 4000)
    screen = replace(profile.surfaces[tag], model=ResistiveFacing(air.z0, gap))
    candidate = replace(profile, surfaces={**profile.surfaces, tag: screen})
    np.testing.assert_array_equal(candidate.absorption_range(tag, [1000, 2000]), [[0, 1], [0, 0]])
    limited = candidate.absorption_range(tag, [1000, 2000], max_angle_deg=60)
    np.testing.assert_allclose(limited, [[8 / 9, 1], [0, 0]])


def test_absorption_range_checks_input_and_frequency_support() -> None:
    profile = load_material_profile(EXAMPLE)
    for invalid in (True, -1, 91, np.inf, np.nan, "75"):
        with pytest.raises(ValueError, match="max_angle_deg"):
            profile.absorption_range("carpet", [500], max_angle_deg=invalid)
    with pytest.raises(ValueError, match="air"):
        profile.absorption_range("carpet", [500], air=None)
    with pytest.raises(ValueError, match="unknown surface"):
        profile.absorption_range("floor", [500])
    for bad in ([], [0], [100, True], [np.inf]):
        with pytest.raises(ValueError):
            profile.absorption_range("carpet", bad)
    with pytest.raises(ValueError, match="Miki"):
        profile.absorption_range("seat_fabric", [160])


def test_sample_absorption_band_checks_backing_edges_before_scattering() -> None:
    profile = load_material_profile(EXAMPLE)
    tag = "seat_leather"
    surface = profile.surfaces[tag]
    sources = dict(profile.sources)
    sources[surface.scattering_source] = replace(
        sources[surface.scattering_source], frequency_range_hz=(950, 1050)
    )
    key = surface.backing_source
    assert key
    sources[key] = replace(sources[key], frequency_range_hz=(850, 1150))
    profile = replace(profile, sources=sources)
    air = Air(rho0=1.16, c0=351)
    f, alpha = profile.sample_absorption_band(
        tag, 1000, width="third-octave", incidence="extended-diffuse", air=air
    )
    np.testing.assert_allclose(f, np.geomspace(1000 / 2 ** (1 / 6), 1000 * 2 ** (1 / 6), 129))
    assert f[64] == 1000
    # Use the full backing band even where the scattering source has no support.
    profile.absorption_range(tag, [850, 1150], air=air)
    with pytest.raises(ValueError, match=key):
        profile.absorption_range(tag, [849, 1150], air=air)
    # Integrate projected power directly at the two edges and the center.
    assert isinstance(surface.model, LimpMembrane)
    stack = PorousStack((surface.model.backing,))
    grid = f[::64]
    sheet = 2j * np.pi * grid * surface.model.surface_mass
    expected = np.zeros(3)
    u, w = np.polynomial.legendre.leggauss(80)
    for cosine, weight in zip((u + 1) / 2, w, strict=True):
        r = stack.plane_wave_reflection(grid, incidence_cosine=cosine, air=air)
        z = (1 + r) / (1 - r) + cosine * sheet / air.z0
        expected += weight * cosine * (1 - abs((z - 1) / (z + 1)) ** 2)
    np.testing.assert_allclose(alpha[::64], expected, atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match="seat_leather source 'trim'"):
        profile.sample_absorption_band(tag, 1000, width="octave", incidence="normal")


@pytest.mark.parametrize(
    "center, width, incidence, message",
    [
        (True, "octave", "normal", "center_hz"),
        (np.inf, "octave", "diffuse", "center_hz"),
        (0, "octave", "normal", "center_hz"),
        (500, "half", "normal", "width"),
        (500, "octave", "unknown", "incidence"),
        (200, "octave", "normal", "Miki"),
    ],
)
def test_invalid_absorption_band(center: float, width: str, incidence: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_material_profile(EXAMPLE).sample_absorption_band(
            "headliner", center, width=width, incidence=incidence
        )


def test_example_and_round_trip(tmp_path: Path) -> None:
    profile = load_material_profile(EXAMPLE)
    assert profile.surfaces.keys() == SURFACE_TAGS
    assert profile.to_dict() == json.loads(EXAMPLE.read_text(encoding="utf-8"))
    path = tmp_path / "copy.json"
    path.write_text(json.dumps(profile.to_dict(), allow_nan=False), encoding="utf-8")
    assert load_material_profile(path) == profile

    f = [250, 500, 1000, 2000, 4000, 8000]
    for tag, surface in profile.surfaces.items():
        source = profile.sources[surface.scattering_source]
        if tag in ("carpet", "occupant"):
            assert source.kind == "illustrative"
        else:
            assert "10.1109/I3DA48870.2021.9610977" in source.reference
            assert surface.scattering == 0.1
        z = surface.model.surface_impedance(f)
        alpha = surface.model.absorption(f)
        assert np.all(np.isfinite(z) & (z.real >= 0))
        assert np.all((0 <= alpha) & (alpha <= 1))

    seat = profile.surfaces["seat_leather"]
    facing = profile.sources[seat.model_source]
    assert facing.kind == "literature" and "10.3390/ma17051076" in facing.reference
    assert seat.backing_source == "trim" == profile.surfaces["seat_fabric"].model_source
    assert profile.sources[seat.backing_source].kind == "illustrative"
    leather = seat.model
    fabric = profile.surfaces["seat_fabric"].model
    assert isinstance(leather, LimpMembrane) and leather.backing == fabric
    assert leather.surface_mass == 0.765
    assert leather.absorption([250])[0] > fabric.absorption([250])[0]
    assert leather.absorption([1000])[0] < fabric.absorption([1000])[0]
    with pytest.raises(ValueError, match="Miki"):
        leather.surface_impedance([125])


def test_layer_inputs_keep_units_and_sources() -> None:
    profile = load_material_profile(EXAMPLE)
    panel = profile.surfaces["headliner"]
    foam = profile.surfaces["carpet"]
    assert "10.3390/polym12092098" in profile.sources[panel.model_source].reference
    assert panel.model == MikiModel(14_989, 0.01427)
    assert panel.model.absorption([1000])[0] == pytest.approx(0.1652369830903175)
    assert "10.3390/ma19163490" in profile.sources[foam.model_source].reference
    assert foam.model == JCAModel(0.98, 15_000, 1.2, 150e-6, 300e-6, 0.03)
    assert foam.model.absorption([1000])[0] == pytest.approx(0.4779335530181671)


def test_legacy_assembly_source_round_trip(tmp_path: Path) -> None:
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    seat = data["surfaces"]["seat_leather"]
    seat["model_source"] = seat.pop("backing_source")
    seat["model"]["surface_mass"] = 0.5
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    profile = load_material_profile(path)
    leather = profile.surfaces["seat_leather"]
    assert leather.model_source == "trim" and leather.backing_source is None
    assert profile.to_dict() == data
    seat["model"] = {"type": "resistive", "resistance": 200}
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="seat_leather requires a limp_membrane"):
        load_material_profile(path)


def test_jcal_profile_round_trip(tmp_path: Path) -> None:
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    surfaces = data["surfaces"]
    layer = dict(surfaces["carpet"]["model"], type="jcal", thermal_permeability=2e-9)
    surfaces["seat_fabric"]["model"] = layer
    surfaces["seat_leather"]["model"]["backing"] = layer
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    profile = load_material_profile(path)
    fabric = profile.surfaces["seat_fabric"].model
    assert isinstance(fabric, JCALModel)
    assert profile.surfaces["seat_leather"].model == LimpMembrane(0.765, fabric)
    assert profile.to_dict() == data


def test_profile_snapshots_and_validates_constructor_inputs() -> None:
    profile = load_material_profile(EXAMPLE)
    surfaces = dict(profile.surfaces)
    sources = dict(profile.sources)
    copied = replace(profile, surfaces=surfaces, sources=sources)
    surfaces.clear()
    sources.clear()
    assert copied == profile
    with pytest.raises(TypeError):
        copied.surfaces["carpet"] = profile.surfaces["occupant"]
    with pytest.raises(ValueError, match="unknown source"):
        replace(profile, sources={})
    with pytest.raises(ValueError, match="missing surface"):
        replace(profile, surfaces={})


def test_reject_unregistered_models_at_every_depth() -> None:
    class MassLoaded(ResistiveMaterial):
        def _impedance(self, f: np.ndarray, air: Air) -> np.ndarray:
            return super()._impedance(f, air) + 2j * np.pi * f * 0.1

    class CustomLayer(MikiModel):
        pass

    door = load_material_profile(EXAMPLE).surfaces["door_panel"]
    layer = CustomLayer(16000, 0.08)
    stack = PorousStack((MikiModel(12000, 0.02), layer))
    for model in (MassLoaded(420), LimpMembrane(0.5, layer), stack, LimpMembrane(0.5, stack)):
        with pytest.raises(ValueError, match="unsupported boundary model"):
            replace(door, model=model)
        with pytest.raises(ValueError, match="unsupported boundary model"):
            _model_dict(model)


def test_source_band_snapshots_and_json_round_trip(tmp_path: Path) -> None:
    base = load_material_profile(EXAMPLE)
    endpoints = [50, 6400]
    source = replace(base.sources["floor_foam"], frequency_range_hz=endpoints)
    profile = replace(base, sources={**base.sources, "floor_foam": source})
    endpoints.clear()
    assert source.frequency_range_hz == (50, 6400)
    data = profile.to_dict()
    assert data["sources"]["floor_foam"]["frequency_range_hz"] == [50, 6400]
    assert "frequency_range_hz" not in data["sources"]["trim"]
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    data["sources"]["floor_foam"]["frequency_range_hz"].clear()
    assert load_material_profile(path) == profile
    profile.check_source_bands("carpet", np.array([6400, 50, 500]))
    for f in (np.nextafter(50.0, 0.0), np.nextafter(6400.0, np.inf)):
        with pytest.raises(ValueError) as exc:
            profile.check_source_bands("carpet", [f])
        assert str(float(f)) in str(exc.value)
    with pytest.raises(ValueError, match=r"carpet.*floor_foam.*8000 Hz.*50.*6400"):
        profile.check_source_bands("carpet", [1000, 8000])
    profile.check_source_bands("occupant", [8000])


@pytest.mark.parametrize("shared", [None, "model_source", "backing_source"])
def test_ignoring_scattering_keeps_model_and_backing_ranges(shared: str | None) -> None:
    base = load_material_profile(EXAMPLE)
    tag = "seat_leather"
    seat = base.surfaces[tag]
    key = getattr(seat, shared) if shared else seat.scattering_source
    sources = dict(base.sources)
    sources[key] = replace(sources[key], frequency_range_hz=(500, 4000))
    seat = replace(seat, scattering_source=key)
    profile = replace(base, sources=sources, surfaces={**base.surfaces, tag: seat})
    with pytest.raises(ValueError, match=rf"{tag}.*{key}.*250 Hz"):
        profile.check_source_bands(tag, [500, 250])
    if shared:
        with pytest.raises(ValueError, match=key):
            profile.check_source_bands(tag, [250], include_scattering=False)
    else:
        profile.check_source_bands(tag, [250], include_scattering=False)


@pytest.mark.parametrize(
    "band",
    [
        None,
        500,
        [],
        [500],
        [1, 2, 3],
        [[1, 2]],
        [True, 2],
        [1, "2"],
        [0, 1],
        [-1, 1],
        [2, 1],
        [1, 1],
        [np.nan, 1],
        [1, np.inf],
        [1, 10**400],
    ],
)
def test_invalid_source_band(tmp_path: Path, band: object) -> None:
    data = load_material_profile(EXAMPLE).to_dict()
    data["sources"]["trim"]["frequency_range_hz"] = band
    path = tmp_path / "bad-band.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"sources\.trim.*frequency_range_hz"):
        load_material_profile(path)


def test_source_band_check_rejects_unknown_tag_and_invalid_inputs() -> None:
    profile = load_material_profile(EXAMPLE)
    with pytest.raises(ValueError, match="unknown surface"):
        profile.check_source_bands("missing", [250])
    with pytest.raises(ValueError, match="include_scattering"):
        profile.check_source_bands("carpet", [250], include_scattering=0)
    for grid in ([], [500, True], [np.nan], [-1], np.array([[500]])):
        with pytest.raises(ValueError, match="frequencies_hz"):
            profile.check_source_bands("carpet", grid)


@pytest.mark.parametrize("tag", sorted(SURFACE_TAGS))
def test_every_tag_is_required(tmp_path: Path, tag: str) -> None:
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    del data["surfaces"][tag]
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=tag):
        load_material_profile(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("extra", 1, "sources and surfaces"),
        ("sources", [], "sources"),
        ("sources.trim.reference", " ", "reference"),
        ("sources.trim.conditions", None, "conditions"),
        ("sources.trim.kind", "unknown", "kind"),
        ("surfaces", False, "surfaces"),
        ("surfaces.headliner.model_source", "missing", "unknown source"),
        ("surfaces.occupant.scattering_source", "missing", "unknown source"),
        ("surfaces.seat_leather.backing_source", "missing", "unknown source"),
        ("surfaces.seat_leather.backing_source", None, "backing_source"),
        ("surfaces.seat_leather.backing_source", "", "backing_source"),
        ("surfaces.seat_leather.backing_source", " ", "backing_source"),
        ("surfaces.seat_fabric.backing_source", "trim", "backing_source.*limp_membrane"),
        ("surfaces.carpet.scattering", 0.09999, "scattering"),
        ("surfaces.carpet.scattering", 1.001, "scattering"),
        ("surfaces.carpet.scattering", True, "scattering"),
        ("surfaces.carpet.scattering", float("nan"), "scattering"),
        ("surfaces.carpet.model.porosity", 1.1, "porosity"),
        ("surfaces.carpet.model.type", "jcal", "thermal_permeability"),
        ("surfaces.carpet.model.thermal_permeability", 2e-9, "thermal_permeability"),
        ("surfaces.headliner.model.thickness", -1, "thickness"),
        ("surfaces.door_panel.model.type", "absorption", "model type"),
        ("surfaces.door_panel.model.alpha", 0.1, "alpha"),
        ("surfaces.seat_leather.model.backing.type", "limp_membrane", "backing"),
        ("surfaces.seat_leather.model.backing.thickness", 0, "thickness"),
    ],
)
def test_reject_invalid_profile(tmp_path: Path, field: str, value: object, message: str) -> None:
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    *parents, key = field.split(".")
    target = data
    for parent in parents:
        target = target[parent]
    target[key] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_material_profile(path)


def test_reject_unknown_and_duplicate_tags(tmp_path: Path) -> None:
    original = EXAMPLE.read_text(encoding="utf-8")
    path = tmp_path / "invalid.json"
    for text in [
        '{"surfaces": {"carpet": {}, "carpet": {}}}',
        '{"model": {"thickness": 0.01, "thickness": 0.02}}',
    ]:
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate field"):
            load_material_profile(path)
    data = json.loads(original)
    data["surfaces"]["hood"] = data["surfaces"]["door_panel"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown surface tags.*hood"):
        load_material_profile(path)


def test_camry_glass_masses_and_diffuse_transmission() -> None:
    base = load_material_profile(EXAMPLE)
    donor = EXAMPLE.parent.parent / "examples/camry_glass.json"
    f = np.array([500, 1000, 4000])
    profile = compose_material_profile(base, donor, zones=["glass"], frequencies_hz=f)

    # Door fronts, door rears, small panes and rear window. Count the
    # shared reference area of the three rear layers just once.
    areas = [0.70500283, 0.56054574, 0.10958639, 1.05844674]
    interlayer = 0.0005 * 1000
    masses = [0.003 * 2573, 0.00414 * 2573, 0.00381 * 2163, 2 * 0.001734 * 2500 + interlayer]
    expected = {
        "glass_windshield": 2 * 0.0024615 * 2500 + interlayer,
        "glass_side_rear": np.average(masses, weights=areas),
    }
    for tag, mass in expected.items():
        surface = profile.surfaces[tag]
        assert isinstance(surface.model, MassLawPanel)
        assert surface.model.surface_mass == pytest.approx(mass, abs=5e-7)
        assert surface.scattering == base.surfaces[tag].scattering
        assert surface.scattering_source != surface.model_source
        for outside in (499, 4001):
            with pytest.raises(ValueError, match="outside"):
                profile.check_source_bands(tag, [outside])
        x = np.pi * f * mass / Air().z0
        tau = surface.diffuse_absorption(f, extended_reaction=True)
        np.testing.assert_allclose(tau, np.log1p(x**2) / x**2, rtol=2e-7)

    # Equal incident power per square meter. Combine power before taking dB.
    x = np.pi * np.outer(masses, f) / Air().z0
    separate = np.average(np.log1p(x**2) / x**2, axis=0, weights=areas)
    shared = profile.surfaces["glass_side_rear"].diffuse_absorption(f, extended_reaction=True)
    np.testing.assert_allclose(
        10 * np.log10(separate / shared), [0.13749, 0.14438, 0.15310], atol=1e-5
    )


def test_panel_radiation_and_profile_replay(tmp_path: Path) -> None:
    tag = "glass_windshield"
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    data["surfaces"][tag]["model"] = {"type": "mass_law_panel", "surface_mass": 10.1}
    path = tmp_path / "glass.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    profile = load_material_profile(path)
    assert profile.to_dict() == data
    surface = profile.surfaces[tag]
    assert surface.model == MassLawPanel(10.1) and surface.supports_extended_reaction

    f = np.array([1000, 1, 250, 1000])
    air = Air(c0=339)
    local = surface.specular_gain(f, incidence_cosine=1, air=air)
    normal = surface.specular_gain(f, incidence_cosine=1, air=air, extended_reaction=True)
    np.testing.assert_allclose(normal, local)
    mu = 0.02
    r = surface.specular_gain(f, incidence_cosine=mu, air=air, extended_reaction=True)
    mass = 2j * np.pi * f * 10.1
    np.testing.assert_allclose(r, np.sqrt(0.9) * mass / (mass + 2 * air.z0 / mu))
    assert not np.allclose(r, surface.specular_gain(f, incidence_cosine=mu, air=air))

    # Integrate the outgoing power over the incident hemisphere independently.
    roots, weights = np.polynomial.legendre.leggauss(128)
    u = (roots + 1) / 2
    t = 2 * air.z0 / (2 * air.z0 + mass[:, None] * u)
    expected = (abs(t) ** 2) @ (u * weights)
    areas = profile.absorption_areas({tag: 1.5}, f, air=air, extended_reaction_tags=[tag])
    np.testing.assert_allclose(areas[tag], 1.5 * expected, rtol=1e-10)
    for mass_limit, loss in ((1e-200, 1), (1e200, 0)):
        limit = replace(surface, model=MassLawPanel(mass_limit))
        np.testing.assert_array_equal(limit.diffuse_absorption(f, extended_reaction=True), loss)

    # The exterior air occupies the full rear half-space.
    panel = data["surfaces"][tag]["model"]
    for invalid in (
        dict(type="porous_stack", layers=[panel]),
        dict(type="limp_membrane", surface_mass=0.2, backing=panel),
    ):
        data["surfaces"][tag]["model"] = invalid
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match=tag):
            load_material_profile(path)


def test_thin_plate_replay_and_diffuse_coincidence(tmp_path: Path) -> None:
    tag = "glass_side_rear"
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    rigidity = 72e9 * 0.004**3 / (12 * (1 - 0.22**2))
    data["surfaces"][tag]["model"] = {
        "type": "thin_plate",
        "surface_mass": 10,
        "flexural_rigidity": rigidity,
    }
    path = tmp_path / "plate.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    profile = load_material_profile(path)
    surface = profile.surfaces[tag]
    plate = ThinPlate(10, rigidity)
    assert surface.model == plate and profile.to_dict() == data
    f = plate.critical_frequency_hz() * np.array([2, 0.5, 1, 8, 2])
    # Independent adaptive integration of 2 μ |T|² dμ, with the dimensional
    # plate pressure jump and breakpoints at grazing and bending coincidence.
    expected = np.array(
        [0.00248306320327, 0.00114487767428, 0.02088273254549, 0.00011701304031, 0.00248306320327]
    )
    areas = profile.absorption_areas({tag: 2.5}, f, extended_reaction_tags=[tag])
    np.testing.assert_allclose(areas[tag], 2.5 * expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(plate.diffuse_transmission(f), expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        surface.diffuse_absorption(f), MassLawPanel(10).diffuse_absorption(f)
    )
    mu = np.sqrt(0.5)
    gain = surface.specular_gain(f, incidence_cosine=mu, extended_reaction=True)
    assert abs(gain[0]) < 1e-11
    assert abs(surface.specular_gain(f, incidence_cosine=mu)[0]) > 0.9
    np.testing.assert_allclose(
        gain, np.sqrt(0.9) * plate.plane_wave_reflection(f, incidence_cosine=mu)
    )
    # In the transparent limit, rounding at the interval splits must not
    # make the profile fail its passive area check.
    clear = replace(surface, model=ThinPlate(1e-15, 1e-15))
    transparent = replace(profile, surfaces={**profile.surfaces, tag: clear})
    grid = np.geomspace(20000, 100000, 128)
    area = transparent.absorption_areas({tag: 1}, grid, extended_reaction_tags=[tag])
    np.testing.assert_allclose(area[tag], 1, atol=1e-14, rtol=0)


def test_kelvin_voigt_plate_profile_separates_heat_from_transmission() -> None:
    tag = "glass_windshield"
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    data["surfaces"][tag]["model"] = {
        "type": "kelvin_voigt_plate",
        "surface_mass": 10,
        "flexural_rigidity": 400,
        "bending_viscosity": 0.001,
    }
    profile = MaterialProfile.from_dict(data)
    surface = profile.surfaces[tag]
    plate = KelvinVoigtPlate(10, 400, 0.001)
    assert surface.model == plate and profile.to_dict() == data
    f = plate.critical_frequency_hz() * np.array([0.5, 1, 2, 4])
    # Adaptive integration of outgoing flux and work of the bending moment
    # separately, splitting at the coincidence angle.
    transmission = np.array(
        [0.00113283503169, 0.00847819275421, 0.00008635709992, 0.00000350541339]
    )
    heat = np.array([0.00016382356918, 0.02048958405175, 0.00478003498312, 0.00100061279260])
    np.testing.assert_allclose(plate.diffuse_transmission(f), transmission, atol=1e-10, rtol=0)
    area = profile.absorption_areas({tag: 2}, f, extended_reaction_tags=[tag])
    np.testing.assert_allclose(area[tag], 2 * (transmission + heat), atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        surface.diffuse_absorption(f), MassLawPanel(10).diffuse_absorption(f)
    )


def test_extended_reaction_uses_the_porous_stack_before_scattering() -> None:
    profile = load_material_profile(EXAMPLE)
    f = [250, 1500, 4000]
    air = Air(c0=337)
    for tag in ("carpet", "headliner"):
        surface = profile.surfaces[tag]
        assert surface.supports_extended_reaction
        stack = PorousStack((surface.model,))
        normal = surface.specular_gain(f, incidence_cosine=1, air=air, extended_reaction=True)
        np.testing.assert_allclose(normal, surface.specular_gain(f, incidence_cosine=1, air=air))
        gain = surface.specular_gain(f, incidence_cosine=0.4, air=air, extended_reaction=True)
        expected = stack.plane_wave_reflection(f, incidence_cosine=0.4, air=air)
        np.testing.assert_allclose(gain, np.sqrt(1 - surface.scattering) * expected)
        with pytest.raises(ValueError, match="boolean"):
            surface.specular_gain(f, incidence_cosine=1, extended_reaction=1)
    assert profile.surfaces["seat_leather"].supports_extended_reaction
    door = profile.surfaces["door_panel"]
    assert not door.supports_extended_reaction
    with pytest.raises(ValueError, match="porous layer or stack"):
        door.specular_gain(f, incidence_cosine=1, extended_reaction=True)
