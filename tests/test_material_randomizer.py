"""Sample intact synthetic constructions, including their local source records."""

import json
import random
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.materials import (
    Air,
    JCALModel,
    LimpMembrane,
    MaterialBounds,
    MaterialProfile,
    MaterialSource,
    MaterialSpec,
    MikiModel,
    PorousStack,
    ResistiveMaterial,
    compose_material_profile,
    load_material_profile,
    sample_material_profile,
)
from cabinrir.solvers.energy_bands import octave_centers, resolve_profile_bands
from cabinrir.surfaces import SURFACE_TAGS

ZONES = (
    ("glass_windshield", "glass_side_rear"),
    ("seat_fabric", "seat_leather"),
    ("headliner",),
    ("carpet",),
    ("dashboard_trim",),
    ("door_panel",),
    ("occupant",),
)
FREQUENCIES = (250.0, 1000.0, 8000.0)


def _candidate(i: int) -> MaterialProfile:
    # The occupant and seat backing may draw different records with the same local ID.
    sources = {
        key: MaterialSource(kind="illustrative", reference=f"{key} {i}", conditions="synthetic")
        for key in ("layer", "foam", "scatter")
    }
    sources["foam"] = replace(sources["foam"], frequency_range_hz=(50 + i, 16_000))
    foam = JCALModel(0.96, 14000 + i * 1000, 1.1, 100e-6, 200e-6, 0.08, 2e-9)
    models = {
        tag: ResistiveMaterial(1000 + 100 * i + j) for j, tag in enumerate(sorted(SURFACE_TAGS))
    }
    models["seat_fabric"] = foam
    models["occupant"] = JCALModel(
        0.94 + i * 0.02, 10_000 + 1000 * i, 1.1, 90e-6, 160e-6, 0.015 + i * 0.01, 1e-9
    )
    models["seat_leather"] = LimpMembrane(0.3 + i / 10, MikiModel(12000, 0.05) if i else foam)
    surfaces = {
        tag: MaterialSpec(
            model=model,
            scattering=0.2 + i / 2,
            model_source="foam" if tag == "occupant" else "layer",
            backing_source="foam" if tag == "seat_leather" else None,
            scattering_source="scatter",
        )
        for tag, model in models.items()
    }
    return MaterialProfile(sources=sources, surfaces=surfaces)


CANDIDATES = (_candidate(0), _candidate(1))


def _construction(profile: MaterialProfile, tag: str) -> tuple:
    spec = profile.surfaces[tag]
    return (
        spec.model,
        spec.scattering,
        profile.sources[spec.model_source],
        profile.sources[spec.backing_source] if spec.backing_source is not None else None,
        profile.sources[spec.scattering_source],
    )


def test_compose_keeps_whole_zones_and_distinct_local_sources() -> None:
    result = compose_material_profile(
        *CANDIDATES, zones=["seats", "glass"], frequencies_hz=FREQUENCIES
    )
    for tag in SURFACE_TAGS:
        index = int(tag in ZONES[0] + ZONES[1])
        assert _construction(result, tag) == _construction(CANDIDATES[index], tag)
        sources = result.surfaces[tag].source_ids()
        assert all(key.startswith(f"p{index}.") for key in sources)
    assert result == compose_material_profile(
        *CANDIDATES, zones=("glass", "seats"), frequencies_hz=FREQUENCIES
    )
    assert MaterialProfile.from_dict(result.to_dict()) == result


@pytest.mark.parametrize("zones", [[], "seats", ["seat_fabric"], ["glass", "glass"], [None]])
def test_compose_rejects_ambiguous_or_unknown_zones(zones: object) -> None:
    with pytest.raises(ValueError, match="zone"):
        compose_material_profile(*CANDIDATES, zones=zones, frequencies_hz=FREQUENCIES)


def test_additional_donor_preserves_local_sources_and_backing() -> None:
    base, donor = CANDIDATES
    result = compose_material_profile(
        base,
        donor,
        zones=["carpet"],
        frequencies_hz=FREQUENCIES,
        additional_donors=[(base, ["seats", "occupant"]), (donor, ["glass"])],
    )
    expected = (
        (base, ("headliner", "dashboard_trim", "door_panel")),
        (donor, ("carpet",)),
        (base, ("seat_fabric", "seat_leather", "occupant")),
        (donor, ("glass_windshield", "glass_side_rear")),
    )
    for index, (source, tags) in enumerate(expected):
        for tag in tags:
            assert _construction(result, tag) == _construction(source, tag)
            assert all(key.startswith(f"p{index}.") for key in result.surfaces[tag].source_ids())
    assert result.surfaces["seat_leather"].backing_source == "p2.foam"
    assert MaterialProfile.from_dict(result.to_dict()) == result


@pytest.mark.parametrize(
    "extra", [None, "xy", ["ab"], [(None, ["glass"])], [(CANDIDATES[0], "seats")]]
)
def test_invalid_additional_donors(extra: object) -> None:
    with pytest.raises(ValueError, match="donor|zones"):
        compose_material_profile(
            *CANDIDATES, zones=["glass"], frequencies_hz=FREQUENCIES, additional_donors=extra
        )


def test_seven_independent_choices_and_replay(tmp_path: Path) -> None:
    bounds = MaterialBounds(profiles=CANDIDATES, frequencies_hz=FREQUENCIES, air=Air(c0=350))
    path = tmp_path / "sample.json"
    draws = []
    for seed in range(100):
        sample = sample_material_profile(seed, bounds=bounds)
        text = json.dumps(sample.to_dict(), allow_nan=False)
        replay = sample_material_profile(seed, bounds=bounds)
        assert json.dumps(replay.to_dict(), allow_nan=False) == text
        path.write_text(text, encoding="utf-8")
        restored = load_material_profile(path)
        assert restored == sample

        choices = []
        for zone in ZONES:
            candidates = [p.surfaces[zone[0]].model for p in CANDIDATES]
            index = candidates.index(sample.surfaces[zone[0]].model)
            choices.append(index)
            for tag in zone:
                assert _construction(sample, tag) == _construction(CANDIDATES[index], tag)
                model = restored.surfaces[tag].model
                expected = CANDIDATES[index].surfaces[tag].model
                z = model.surface_impedance(FREQUENCIES, air=bounds.air)
                np.testing.assert_array_equal(
                    z, expected.surface_impedance(FREQUENCIES, air=bounds.air)
                )
                assert np.all(np.isfinite(z) & (z.real >= 0))
                alpha = model.absorption(FREQUENCIES, air=bounds.air)
                assert np.all((0 <= alpha) & (alpha <= 1))
        draws.append(choices)

    # Exercise every pair of choices without fixing a particular RNG sequence.
    columns = list(zip(*draws))
    assert all(20 <= sum(column) <= 80 for column in columns)
    for a, b in combinations(columns, 2):
        assert len(set(zip(a, b))) == 4


def test_linked_zones_preserve_unrelated_draws_and_sources() -> None:
    profiles = (*CANDIDATES, CANDIDATES[0])  # Equal constructions retain distinct source prefixes.
    groups = (("seats", "headliner", "carpet"), ("glass", "dashboard_trim"))
    bounds = MaterialBounds(profiles=profiles, frequencies_hz=FREQUENCIES, linked_zones=groups)
    reordered = replace(bounds, linked_zones=(groups[1][::-1], groups[0][::-1]))
    for seed in range(100):
        draw = sample_material_profile(seed, bounds=bounds)
        assert draw == sample_material_profile(seed, bounds=reordered)

        # Each group follows the earliest member in the original seven draws.
        rng = random.Random(seed)
        glass, seats, _, _, _, door, occupant = (rng.randrange(len(profiles)) for _ in ZONES)
        expected = (glass, seats, seats, seats, glass, door, occupant)
        for zone, i in zip(ZONES, expected, strict=True):
            for tag in zone:
                assert _construction(draw, tag) == _construction(profiles[i], tag)
                keys = profiles[i].surfaces[tag].source_ids()
                assert draw.surfaces[tag].source_ids() == tuple(f"p{i}.{key}" for key in keys)


def test_zone_candidates_keep_original_indices_and_independent_choices() -> None:
    profiles = CANDIDATES * 3
    base = MaterialBounds(profiles=profiles, frequencies_hz=FREQUENCIES)
    selected = {"seats": [5, 2], "occupant": [4, 0, 3]}
    bounds = replace(base, zone_candidates=selected)
    selected["seats"].clear()
    selected.clear()
    assert bounds.profile_indices("seat_leather") == (2, 5)
    assert bounds.profile_indices("occupant") == (0, 3, 4)
    linked = replace(bounds, linked_zones=(("carpet", "seats"),))
    assert linked.profile_indices("carpet") == (2, 5)
    pairs = set()
    for seed in range(100):
        original = sample_material_profile(seed, bounds=base)
        restricted = sample_material_profile(seed, bounds=bounds)
        draw = sample_material_profile(seed, bounds=linked)
        seat = draw.surfaces["seat_fabric"].model_source
        assert seat == restricted.surfaces["seat_fabric"].model_source
        assert seat == draw.surfaces["seat_leather"].model_source
        assert seat == draw.surfaces["carpet"].model_source
        assert draw.surfaces["occupant"] == restricted.surfaces["occupant"]
        for tag in ("glass_windshield", "headliner", "dashboard_trim", "door_panel"):
            assert draw.surfaces[tag] == original.surfaces[tag]
        pairs.add((seat, draw.surfaces["occupant"].model_source))
    assert pairs == {(f"p{i}.layer", f"p{j}.foam") for i in (2, 5) for j in (0, 3, 4)}


def test_zone_limits_follow_linked_assembly_but_all_profiles_still_need_the_grid() -> None:
    key = "seat_leather.model.backing.porosity"  # Only the first seat has a JCAL backing.
    bounds = MaterialBounds(
        profiles=CANDIDATES,
        frequencies_hz=FREQUENCIES,
        linked_zones=(("seats", "occupant"),),
        zone_candidates={"occupant": [0]},
        limits={key: (0.96, 0.96)},
        allowed_combinations={(key, "occupant.scattering"): [(0.96, 0.2)]},
    )
    with pytest.raises(ValueError, match=r"profiles\[1\].seat_leather"):
        replace(bounds, zone_candidates={"seats": [0, 1]})
    with pytest.raises(ValueError, match="not an allowed combination"):
        replace(bounds, allowed_combinations={(key, "occupant.scattering"): [(0.96, 0.3)]})
    with pytest.raises(ValueError, match="seat_leather"):
        replace(bounds, frequencies_hz=octave_centers(48000))


@pytest.mark.parametrize(
    "selection",
    [
        None,
        {"seat_leather": [0]},
        {"seats": []},
        {"seats": "0"},
        {"seats": [False]},
        {"seats": [0.0]},
        {"seats": [1, 1]},
        {"seats": [-1]},
        {"seats": [2]},
        {"seats": [0], "carpet": [1]},
    ],
)
def test_invalid_zone_candidates(selection: object) -> None:
    with pytest.raises(ValueError):
        MaterialBounds(
            profiles=CANDIDATES,
            frequencies_hz=FREQUENCIES,
            linked_zones=(("seats", "carpet"),),
            zone_candidates=selection,
        )


def test_link_all_zones_snapshots_both_sequences() -> None:
    group = ["glass", "seats", "headliner", "carpet", "dashboard_trim", "door_panel", "occupant"]
    groups = [group]
    bounds = MaterialBounds(profiles=CANDIDATES, frequencies_hz=FREQUENCIES, linked_zones=groups)
    group.clear()
    groups.clear()
    draw = sample_material_profile(19, bounds=bounds)
    i = random.Random(19).randrange(len(CANDIDATES))
    assert all(_construction(draw, t) == _construction(CANDIDATES[i], t) for t in SURFACE_TAGS)


@pytest.mark.parametrize(
    "groups",
    [
        None,
        "",
        ("seats", "carpet"),
        ({"seats", "carpet"},),
        ((),),
        (("carpet",),),
        (("carpet", "carpet"),),
        (("carpet", "seats"), ("headliner", "carpet")),
        (("seat_fabric", "carpet"),),
        (("seats", []),),
    ],
)
def test_reject_invalid_zone_groups(groups: object) -> None:
    with pytest.raises(ValueError):
        MaterialBounds(profiles=CANDIDATES, frequencies_hz=FREQUENCIES, linked_zones=groups)


def test_closed_limits_preserve_repeated_candidate_indices() -> None:
    profiles = (*CANDIDATES, CANDIDATES[0])
    limits = {
        "seat_fabric.model.thickness": (0.04, 0.08),
        "seat_leather.model.backing.thickness": (0.05, 0.08),
        "occupant.scattering": (0.2, 0.7),
    }
    bounds = MaterialBounds(profiles=profiles, frequencies_hz=FREQUENCIES, limits=limits)
    for seed in range(10):
        sample = sample_material_profile(seed, bounds=bounds)
        rng = random.Random(seed)
        for zone in ZONES:
            i = rng.randrange(len(profiles))
            for tag in zone:
                original = profiles[i].surfaces[tag].model_source
                assert sample.surfaces[tag].model_source == f"p{i}.{original}"
                assert _construction(sample, tag) == _construction(profiles[i], tag)


def test_limit_snapshot_and_indexed_layer() -> None:
    base = CANDIDATES[0]
    stack = PorousStack((MikiModel(12000, 0.02), MikiModel(15000, 0.03)))
    carpet = replace(base.surfaces["carpet"], model=stack)
    profile = replace(base, surfaces={**base.surfaces, "carpet": carpet})
    key = "carpet.model.layers.0.flow_resistivity"
    pair = [12000, 12000]
    limits = {key: pair}
    bounds = MaterialBounds(profiles=[profile], frequencies_hz=FREQUENCIES, limits=limits)
    pair.clear()
    limits.clear()
    assert bounds.limits == {key: (12000, 12000)}
    with pytest.raises(TypeError):
        bounds.limits[key] = (0, 1)
    replace(bounds, allowed_combinations={(key, "carpet.model.air_gap"): [(12000, 0)]})


def test_crossed_specimen_passes_individual_limits_only() -> None:
    fields = ("occupant.model.thickness", "occupant.model.flow_resistivity")
    rows = [[0.015, 10000], [0.025, 11000]]
    limits = dict(zip(fields, zip(*rows), strict=True))
    first, second = CANDIDATES
    spec = second.surfaces["occupant"]
    crossed = replace(spec, model=replace(spec.model, thickness=0.015))
    profile = replace(second, surfaces={**second.surfaces, "occupant": crossed})
    bounds = MaterialBounds(profiles=(first, profile), frequencies_hz=FREQUENCIES, limits=limits)
    with pytest.raises(ValueError) as error:
        replace(bounds, allowed_combinations={fields: rows})
    assert all(s in str(error.value) for s in ("profiles[1]", *fields, "0.015", "11000"))

    original = replace(bounds, profiles=(*CANDIDATES, first))
    tables = {fields: [*rows, rows[0], [0.02, 10500]]}
    checked = replace(original, allowed_combinations=tables)
    tables.clear()
    rows[0].clear()
    assert (0.015, 10000) in checked.allowed_combinations[fields]
    with pytest.raises(TypeError):
        checked.allowed_combinations[fields] = ()
    for seed in range(100):
        assert sample_material_profile(seed, bounds=checked) == sample_material_profile(
            seed, bounds=original
        )


def test_combination_must_survive_the_draw() -> None:
    fields = ("seat_fabric.model.flow_resistivity", "seat_leather.model.backing.thickness")
    rows = [(14000, 0.08), (15000, 0.05)]
    bounds = MaterialBounds(
        profiles=CANDIDATES, frequencies_hz=FREQUENCIES, allowed_combinations={fields: rows}
    )
    combined = {(*fields, "occupant.scattering"): [(14000, 0.08, 0.2), (15000, 0.05, 0.7)]}
    with pytest.raises(ValueError, match="linked_zones"):
        replace(bounds, allowed_combinations=combined)
    linked = replace(bounds, allowed_combinations=combined, linked_zones=[["occupant", "seats"]])
    with pytest.raises(ValueError, match="linked_zones"):
        replace(linked, linked_zones=[])
    with pytest.raises(ValueError, match=r"profiles\[1\].seat_leather.model.backing.porosity"):
        replace(
            bounds,
            allowed_combinations={
                (*fields, "seat_leather.model.backing.porosity"): [(14000, 0.08, 0.96)]
            },
        )


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [],
        [(np.nextafter(0.2, 1), 10000)],
        # A valid match cannot hide a malformed unused row.
        [(0.2, 10000), "12"],
        [(0.2, 10000), b"12"],
        [(0.2, 10000), (1,)],
        [(0.2, 10000), (0.2, 10000, 1)],
        [(0.2, 10000), (False, 0)],
        [(0.2, 10000), (0, -1)],
        [(0.2, 10000), (0, np.inf)],
        [(0.2, 10000), (0, np.nan)],
        [(0.2, 10000), (0.2, "10000")],
    ],
)
def test_invalid_combination_or_inexact_match(rows: object) -> None:
    fields = ("occupant.scattering", "occupant.model.flow_resistivity")
    with pytest.raises(ValueError):
        MaterialBounds(
            profiles=[CANDIDATES[0]],
            frequencies_hz=FREQUENCIES,
            allowed_combinations={fields: rows},
        )


@pytest.mark.parametrize("thickness", [80, np.nextafter(0.04, 0), np.nextafter(0.08, 1)])
def test_reject_mm_as_metres_and_first_values_outside_limits(thickness: float) -> None:
    first, second = CANDIDATES
    seat = second.surfaces["seat_fabric"]
    seat = replace(seat, model=replace(seat.model, thickness=thickness))
    second = replace(second, surfaces={**second.surfaces, "seat_fabric": seat})
    key = "seat_fabric.model.thickness"
    with pytest.raises(ValueError) as error:
        MaterialBounds(
            profiles=(first, second), frequencies_hz=FREQUENCIES, limits={key: (0.04, 0.08)}
        )
    assert "profiles[1]" in str(error.value) and key in str(error.value)


@pytest.mark.parametrize(
    "key, interval",
    [
        ("seat_leather.model.backing.porosity", (0, 1)),  # Missing from Miki.
        ("seat_leather.model.backing.thickness", (0.06, 0.08)),
        ("occupant.scattering", (0.2, 0.6)),
    ],
)
def test_limits_require_matching_fields_in_every_candidate(key: str, interval: tuple) -> None:
    with pytest.raises(ValueError) as error:
        MaterialBounds(profiles=CANDIDATES, frequencies_hz=FREQUENCIES, limits={key: interval})
    assert "profiles[1]" in str(error.value) and key in str(error.value)


@pytest.mark.parametrize(
    "limits",
    [
        [],
        {1: (0, 1)},
        {"occupant.model.type": (0, 1)},
        {"occupant": (0, 1)},
        {"occupant.scattering": b"01"},
        {"occupant.scattering": (0,)},
        {"occupant.scattering": (0, 1, 2)},
        {"occupant.scattering": (1, 0)},
        {"occupant.scattering": (False, 1)},
        {"occupant.scattering": (0, True)},
        {"occupant.scattering": ("0", 1)},
        {"occupant.scattering": (np.nan, 1)},
        {"occupant.scattering": (0, np.inf)},
    ],
)
def test_invalid_limits(limits: object) -> None:
    with pytest.raises(ValueError):
        MaterialBounds(profiles=CANDIDATES, frequencies_hz=FREQUENCIES, limits=limits)


def test_native_grid_must_cover_all_constructions() -> None:
    centers = np.array(octave_centers(16000))
    bounds = MaterialBounds(profiles=CANDIDATES, frequencies_hz=centers)
    centers[0] = 0
    assert bounds.frequencies_hz[0] == 125
    profile = sample_material_profile(8, bounds=bounds)
    table = resolve_profile_bands(profile, SURFACE_TAGS, 16000)
    for tag, row in table.items():
        surface = profile.surfaces[tag]
        np.testing.assert_allclose(
            row["absorption"], surface.model.absorption(bounds.frequencies_hz)
        )
        assert row["scattering"] == [surface.scattering] * 7
    with pytest.raises(ValueError, match="seat_leather"):
        MaterialBounds(profiles=CANDIDATES, frequencies_hz=octave_centers(48000))
    MaterialBounds(profiles=CANDIDATES[:1], frequencies_hz=octave_centers(48000))


def test_snapshots_and_global_random_state() -> None:
    profiles, frequencies = list(CANDIDATES), list(FREQUENCIES)
    bounds = MaterialBounds(profiles=profiles, frequencies_hz=frequencies)
    profiles.clear()
    frequencies.clear()
    assert bounds.profiles == CANDIDATES and bounds.frequencies_hz == FREQUENCIES
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        first = sample_material_profile(42, bounds=bounds)
        assert random.getstate() == python_state
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        random.random()
        np.random.random()
        assert sample_material_profile(42, bounds=bounds) == first
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@pytest.mark.parametrize("frequencies", [(120, 1000), (1000, 12000)])
def test_reject_miki_endpoint_in_second_leather_backing(frequencies: tuple) -> None:
    with pytest.raises(ValueError, match="seat_leather"):
        MaterialBounds(profiles=CANDIDATES, frequencies_hz=frequencies)


@pytest.mark.parametrize("field", ["model_source", "backing_source", "scattering_source"])
def test_check_each_source_before_sampling(field: str) -> None:
    first, second = CANDIDATES
    limited = replace(second.sources["layer"], frequency_range_hz=(250, 6400))
    seat = replace(second.surfaces["seat_leather"], **{field: "limited"})
    second = replace(
        second,
        sources={**second.sources, "limited": limited},
        surfaces={**second.surfaces, "seat_leather": seat},
    )
    MaterialBounds(profiles=(first, second), frequencies_hz=(250, 6400))
    with pytest.raises(ValueError, match=r"profiles\[1\]\.seat_leather.*limited.*8000 Hz"):
        MaterialBounds(profiles=(first, second), frequencies_hz=FREQUENCIES)
    # The limited seat is irrelevant only when neither selected nor retained.
    compose_material_profile(first, second, zones=["glass"], frequencies_hz=FREQUENCIES)
    with pytest.raises(ValueError, match=r"seat_leather.*p1\.limited.*8000 Hz"):
        compose_material_profile(first, second, zones=["seats"], frequencies_hz=FREQUENCIES)
    with pytest.raises(ValueError, match=r"seat_leather.*p0\.limited.*8000 Hz"):
        compose_material_profile(second, first, zones=["glass"], frequencies_hz=FREQUENCIES)


@pytest.mark.parametrize(
    "frequencies", [(), (0,), (True,), (250, True), (250, np.nan), (np.inf,), (10**400,), ((500,),)]
)
def test_invalid_frequencies(frequencies: tuple) -> None:
    with pytest.raises(ValueError):
        MaterialBounds(profiles=CANDIDATES, frequencies_hz=frequencies)


@pytest.mark.parametrize("profiles", [(), (CANDIDATES[0], None)])
def test_invalid_profiles(profiles: tuple) -> None:
    with pytest.raises(ValueError):
        MaterialBounds(profiles=profiles, frequencies_hz=FREQUENCIES)


@pytest.mark.parametrize("seed", [True, -1, 0.5, "1"])
def test_invalid_seed(seed: object) -> None:
    bounds = MaterialBounds(profiles=CANDIDATES, frequencies_hz=FREQUENCIES)
    with pytest.raises(ValueError):
        sample_material_profile(seed, bounds=bounds)
