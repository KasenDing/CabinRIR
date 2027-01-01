import json
from dataclasses import replace
from pathlib import Path

import pytest

from cabinrir.geometry import CabinSpec, load_cabin_spec

VEHICLES = Path(__file__).resolve().parents[1] / "configs" / "vehicles"
MINIMAL = VEHICLES.parent / "examples/sedan_envelope.json"


@pytest.fixture
def sedan() -> CabinSpec:
    return load_cabin_spec(MINIMAL)


@pytest.mark.parametrize(
    "path", [*sorted(VEHICLES.glob("*.json")), MINIMAL], ids=lambda path: path.stem
)
def test_vehicle_files_round_trip(path: Path) -> None:
    spec = load_cabin_spec(path)
    assert spec.to_dict() == json.loads(path.read_text(encoding="utf-8"))
    snapshot = spec.to_dict()
    assert CabinSpec.from_dict(snapshot) == spec
    assert snapshot == spec.to_dict()


def test_sedan_baseline(sedan: CabinSpec) -> None:
    complete = load_cabin_spec(VEHICLES / "sedan.json")
    assert set(sedan.to_dict()) == {"body_class", "target_transition_hz", "envelope"}
    assert replace(complete, interior=None, occupants=None, transducers=None) == sedan
    assert sedan.body_class == "sedan"
    assert not sedan.envelope.cargo_coupled
    assert sedan.envelope.cargo_length == 0
    assert sedan.target_transition_hz == 1420
    assert sedan.minimum_feature_size_m() == pytest.approx(0.06038732394366)
    assert sedan.minimum_feature_size_m() > 0.055
    assert sedan.minimum_feature_size_m(c0=340) == pytest.approx(340 / (4 * 1420))


@pytest.mark.parametrize("hz", [710, 1400, 1420, 2800, 2840])
def test_quarter_wavelength(sedan: CabinSpec, hz: int) -> None:
    spec = replace(sedan, target_transition_hz=hz)
    assert spec.minimum_feature_size_m() == pytest.approx(343 / (4 * hz))


def test_coupled_cargo(sedan: CabinSpec) -> None:
    hatch = replace(sedan.envelope, cargo_coupled=True, cargo_length=0.6, rear_glass_rake_deg=50)
    assert replace(sedan, body_class="hatchback", envelope=hatch).envelope.cargo_length == 0.6


def test_pickup_accepts_upper_glass_angle(sedan: CabinSpec) -> None:
    pickup = replace(sedan.envelope, rear_glass_rake_deg=88)
    assert replace(sedan, body_class="pickup", envelope=pickup).envelope.rear_glass_rake_deg == 88


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("cabin_length", 2450, "cabin_length.* m"),
        ("cabin_width_shoulder", 0, "cabin_width_shoulder.* m"),
        ("cabin_width_roof", 1.7, "cabin_width_roof.* m"),
        ("cabin_height", "1.22", "cabin_height.* m"),
        ("windshield_rake_deg", True, "windshield_rake_deg.* deg"),
        ("rear_glass_rake_deg", 89, "rear_glass_rake_deg.* deg"),
        ("roof_arch_height", float("nan"), "roof_arch_height.* m"),
        ("cargo_coupled", 1, "cargo_coupled.*boolean"),
        ("cargo_coupled", True, "cargo_length"),
        ("cargo_length", 0.6, "cargo_length"),
    ],
)
def test_invalid_envelope(sedan: CabinSpec, field: str, value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(sedan.envelope, **{field: value})


def test_roof_cannot_be_wider_than_shoulders(sedan: CabinSpec) -> None:
    with pytest.raises(ValueError, match="cabin_width_roof.*cabin_width_shoulder"):
        replace(sedan.envelope, cabin_width_shoulder=1.30, cabin_width_roof=1.35)


@pytest.mark.parametrize("value", [0, -1, True, float("inf"), float("nan"), 10**400])
def test_invalid_frequency_or_sound_speed(sedan: CabinSpec, value: float) -> None:
    with pytest.raises(ValueError, match="target_transition_hz"):
        replace(sedan, target_transition_hz=value)
    with pytest.raises(ValueError, match="c0"):
        sedan.minimum_feature_size_m(c0=value)


def test_extreme_frequencies(sedan: CabinSpec) -> None:
    assert replace(sedan, target_transition_hz=1e308).minimum_feature_size_m() > 0
    with pytest.raises(ValueError, match="target_transition_hz"):
        replace(sedan, target_transition_hz=1e-308).minimum_feature_size_m()


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("{", "line 1"),
        ("[]", "JSON object"),
        ('{"body_class":"sedan","body_class":"pickup"}', "duplicate field.*body_class"),
        ('{"body_class":"sedan"}', "missing fields.*envelope"),
        ('{"body_class":"sedan","target_transition_hz":1420,"envelope":[]}', "JSON object"),
    ],
)
def test_invalid_json(tmp_path: Path, source: str, message: str) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_cabin_spec(path)


def test_unknown_body_class(sedan: CabinSpec) -> None:
    with pytest.raises(ValueError, match="body_class"):
        replace(sedan, body_class="sedna")


@pytest.mark.parametrize(
    "section, field", [(None, "target_transition_hz"), ("envelope", "cabin_height")]
)
def test_required_and_unknown_fields(
    tmp_path: Path, sedan: CabinSpec, section: str | None, field: str
) -> None:
    data = sedan.to_dict()
    group = data[section] if section else data
    value = group.pop(field)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=f"missing fields.*{field}"):
        load_cabin_spec(path)
    group[field] = value
    group["typo"] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields.*typo"):
        load_cabin_spec(path)


@pytest.mark.parametrize(
    ("field", "width"),
    [
        ("a_pillar_depth", "cabin_width_shoulder"),
        ("b_pillar_depth", "cabin_width_roof"),
        ("rear_pillar_depth", "cabin_width_shoulder"),
    ],
)
def test_optional_pillar_depth(tmp_path: Path, field: str, width: str) -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    assert spec.interior is not None
    data = spec.to_dict()
    assert field not in data["interior"]
    data["interior"][field] = 0.09
    path = tmp_path / "trim.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    restored = load_cabin_spec(path)
    assert restored.to_dict() == data
    assert restored == replace(spec, interior=replace(spec.interior, **{field: 0.09}))

    for depth in (
        False,
        0,
        -0.05,
        "0.10",
        float("inf"),
        float("nan"),
        getattr(spec.envelope, width) / 2,
    ):
        with pytest.raises(ValueError, match=field):
            replace(spec, interior=replace(spec.interior, **{field: depth}))
