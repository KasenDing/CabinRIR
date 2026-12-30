"""Cross-field checks on complete cabin configurations."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from cabinrir.geometry import (
    DeviceSpec,
    InteriorSpec,
    OccupantSpec,
    TransducerSpec,
    load_cabin_spec,
)

VEHICLES = Path(__file__).resolve().parents[1] / "configs" / "vehicles"


@pytest.mark.parametrize(
    "name, rows, cargo, rake",
    [
        ("sedan", None, False, (25, 32)),
        ("hatchback", (2, 3), True, (45, 60)),
        ("suv", (2, 3), True, (60, 75)),
        ("mpv_3row", (2, 3, 3), True, (75, 85)),
        ("pickup", (2, 3), False, (82, 88)),
        ("coupe", (2, 2), False, (20, 26)),
    ],
)
def test_presets(
    name: str, rows: tuple[int, ...] | None, cargo: bool, rake: tuple[int, int], tmp_path: Path
) -> None:
    spec = load_cabin_spec(VEHICLES / f"{name}.json")
    assert spec.body_class == name
    assert spec.envelope.cargo_coupled is cargo
    assert rake[0] <= spec.envelope.rear_glass_rake_deg <= rake[1]
    if rows is None:
        assert set(spec.to_dict()) == {"body_class", "target_transition_hz", "envelope"}
    else:
        assert isinstance(spec.interior, InteriorSpec)
        assert spec.interior.row_sizes == rows
        assert isinstance(spec.occupants, OccupantSpec)
        assert len(spec.occupants.occupant_mask) == sum(rows)
        assert isinstance(spec.transducers, TransducerSpec)
    path = tmp_path / "roundtrip.json"
    path.write_text(json.dumps(spec.to_dict()), encoding="utf-8")
    assert load_cabin_spec(path) == spec


def test_ragged_seating_and_per_seat_values() -> None:
    spec = load_cabin_spec(VEHICLES / "mpv_3row.json")
    assert spec.interior and spec.occupants
    seats = replace(spec.interior, seats_per_row=(2, 2, 3), seatback_recline_deg=(20,) * 7)
    people = replace(spec.occupants, occupant_mask=(True,) * 7)
    assert replace(spec, interior=seats, occupants=people).occupants == people
    with pytest.raises(ValueError, match="occupant_mask"):
        replace(spec, interior=seats)


def test_explicit_channel_layout() -> None:
    spec = load_cabin_spec(VEHICLES / "coupe.json")
    assert spec.transducers
    left, right = spec.transducers.mic_array_layout
    assert isinstance(left, DeviceSpec) and isinstance(right, DeviceSpec)
    assert left.position_m[1] < 0 < right.position_m[1]


@pytest.mark.parametrize(
    "section, field, value, problem",
    [
        ("interior", "num_rows", True, "num_rows"),
        ("interior", "num_rows", 3, "row3_x"),
        ("interior", "row3_x", 2.55, "row3_x"),
        ("interior", "row1_x", 1.9, "row1_x"),
        ("interior", "row2_x", 0.84, "row2_x"),
        ("interior", "row2_x", 2.01, "row2_x"),
        ("interior", "seats_per_row", [2, False], "seats_per_row"),
        ("interior", "seats_per_row", [2], "seats_per_row"),
        ("interior", "seat_fore_aft_offset", [0, 0], "seat_fore_aft_offset"),
        ("interior", "seatback_recline_deg", [22, 22, 22, 22, True], "seatback_recline_deg"),
        ("interior", "headrest_height", float("nan"), "headrest_height"),
        ("interior", "seat_trim_type", "vinyl", "seat_trim_type"),
        ("interior", "dash_depth", 550, "dash_depth"),
        ("occupants", "occupant_mask", [True], "occupant_mask"),
        ("occupants", "occupant_mask", [True, False, False, 1, False], "occupant_mask"),
        ("occupants", "occupant_stature", 171, "occupant_stature"),
        ("occupants", "head_yaw_deg", [1, 2, 3], "head_yaw_deg"),
        ("occupants", "head_pitch_deg", 21, "head_pitch_deg"),
        ("transducers", "mic_array_layout", "12ch", "mic_array_layout"),
        ("transducers", "speaker_layout", "2ch", "speaker_layout"),
        ("transducers", "speaker_layout", [], "speaker_layout"),
        ("transducers", "arbitrary_devices", "4ch", "arbitrary_devices"),
        ("transducers", "arbitrary_devices", [{"position_m": [0, 0, 0]}], "orientation_deg"),
        ("transducers", "typo", 1, "unknown fields.*typo"),
    ],
)
def test_bad_layout(section: str, field: str, value: object, problem: str, tmp_path: Path) -> None:
    data = load_cabin_spec(VEHICLES / "hatchback.json").to_dict()
    data[section][field] = value
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        load_cabin_spec(path)


def test_cross_section_constraints() -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    assert spec.interior
    with pytest.raises(ValueError, match="occupant_mask"):
        replace(spec, interior=None)
    with pytest.raises(ValueError, match="row1_x"):
        replace(
            spec,
            interior=replace(
                spec.interior, row1_x=0.75, dash_depth=0.68, seat_fore_aft_offset=-0.1
            ),
        )
    with pytest.raises(ValueError, match="row2_x"):
        replace(spec, interior=replace(spec.interior, row2_x=1.85, seat_fore_aft_offset=0.1))
    with pytest.raises(ValueError, match="row2_x"):
        replace(spec, envelope=replace(spec.envelope, cabin_length=1.70, cargo_length=0.2))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("position_m", [0.6, 0.1]),
        ("position_m", [0, 0, True]),
        ("position_m", [-0.01, 0, 0]),
        ("position_m", [0.75, 1, 0.6]),
        ("position_m", [0.75, 0, 2.55]),
        ("orientation_deg", [0, 0, 0, 0]),
        ("orientation_deg", [0, 91, 0]),
        ("orientation_deg", [0, 0, float("inf")]),
        ("unknown", 5),
    ],
)
def test_invalid_device(tmp_path: Path, field: str, value: object) -> None:
    data = load_cabin_spec(VEHICLES / "hatchback.json").to_dict()
    data["transducers"]["arbitrary_devices"][0][field] = value
    path = tmp_path / "device.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_cabin_spec(path)


@pytest.mark.parametrize("layout", ["speaker_layout", "mic_array_layout", "arbitrary_devices"])
@pytest.mark.parametrize(
    "bad, suffix, reason",
    [
        (None, "", "must be a JSON object or YAML mapping"),
        ({"position_m": [0, 0, 0]}, "", "missing fields: orientation_deg"),
        ({"position_m": [0, 0, 0], "orientation_deg": [0, 0, 0], "x": 1}, "", "unknown fields: x"),
        ({"position_m": [0, 0], "orientation_deg": [0, 0, 0]}, ".position_m", "three components"),
        (
            {"position_m": [0.52, 1.6, 0.85], "orientation_deg": [0, 0, 0]},
            ".position_m",
            "outside the cabin bounding box in m",
        ),
        (
            {"position_m": [0.52, 0, 0.85], "orientation_deg": [0, 91, 0]},
            ".orientation_deg",
            "between -90 and 90 deg",
        ),
    ],
)
def test_device_error_path(
    tmp_path: Path, layout: str, bad: object, suffix: str, reason: str
) -> None:
    data = load_cabin_spec(VEHICLES / "hatchback.json").to_dict()
    valid = data["transducers"]["arbitrary_devices"][0]
    data["transducers"][layout] = [valid, bad]
    path = tmp_path / "devices.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError) as error:
        load_cabin_spec(path)
    assert f"transducers.{layout}[1]{suffix}" in str(error.value)
    assert reason in str(error.value)
