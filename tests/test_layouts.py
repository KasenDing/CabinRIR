"""Cross-field checks on complete cabin configurations."""

import json
from dataclasses import replace
from math import cos, radians, sin, tan
from pathlib import Path

import pytest

from cabinrir.geometry import (
    DeviceSpec,
    InteriorSpec,
    OccupantSpec,
    TransducerSpec,
    headrest_speakers,
    load_cabin_spec,
    pillar_microphones,
    resolve_transducers,
)

VEHICLES = Path(__file__).resolve().parents[1] / "configs" / "vehicles"


@pytest.mark.parametrize(
    "name, rows, cargo, rake",
    [
        ("sedan", (2, 3), False, (25, 32)),
        ("hatchback", (2, 3), True, (45, 60)),
        ("suv", (2, 3), True, (60, 75)),
        ("mpv_3row", (2, 3, 3), True, (75, 85)),
        ("pickup", (2, 3), False, (82, 88)),
        ("coupe", (2, 2), False, (20, 26)),
    ],
)
def test_presets(
    name: str, rows: tuple[int, ...], cargo: bool, rake: tuple[int, int], tmp_path: Path
) -> None:
    spec = load_cabin_spec(VEHICLES / f"{name}.json")
    assert spec.body_class == name
    assert spec.envelope.cargo_coupled is cargo
    assert rake[0] <= spec.envelope.rear_glass_rake_deg <= rake[1]
    assert isinstance(spec.interior, InteriorSpec)
    assert spec.interior.row_sizes == rows
    assert "seat_center_y" not in spec.to_dict()["interior"]
    assert "headrest_width" not in spec.to_dict()["interior"]
    assert spec.interior.headrest_widths == (0.18,) * sum(rows)
    for size, centers in zip(rows, spec.interior.seat_rows_y, strict=True):
        lane = spec.interior.console_width / 2 + 0.27
        assert centers == pytest.approx((-lane, lane) if size == 2 else (-0.44, 0, 0.44))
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


def test_lateral_seat_order_and_round_trip(tmp_path: Path) -> None:
    spec = load_cabin_spec(VEHICLES / "mpv_3row.json")
    assert spec.interior
    centers = (-0.43, 0.44, -0.45, 0, 0.46, -0.44, 0.01, 0.45)
    layout = replace(spec.interior, seat_center_y=centers)
    assert layout.seat_rows_y == (centers[:2], centers[2:5], centers[5:])
    assert replace(layout, console_width=0.30).seat_rows_y == layout.seat_rows_y
    moved = replace(spec, interior=layout)
    assert resolve_transducers(moved) == resolve_transducers(spec)
    out = tmp_path / "asymmetric.json"
    out.write_text(json.dumps(moved.to_dict()), encoding="utf-8")
    assert load_cabin_spec(out) == moved

    single = replace(spec.interior, seats_per_row=(1, 1, 1))
    assert single.seat_rows_y[0][0] == pytest.approx(-single.console_width / 2 - 0.27)
    assert single.seat_rows_y[1:] == ((0,), (0,))
    moved_single = replace(single, seat_center_y=(0.43, -0.15, 0))
    assert moved_single.seat_rows_y == ((0.43,), (-0.15,), (0,))


def test_explicit_channel_layout() -> None:
    spec = load_cabin_spec(VEHICLES / "coupe.json")
    assert spec.transducers
    left, right = spec.transducers.mic_array_layout
    assert isinstance(left, DeviceSpec) and isinstance(right, DeviceSpec)
    assert left.position_m[1] < 0 < right.position_m[1]


def test_resolve_hatchback_poses_and_roundtrip(tmp_path: Path) -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    before = spec.to_dict()
    devices = resolve_transducers(spec)
    assert spec.transducers and spec.to_dict() == before
    assert devices.arbitrary_devices == spec.transducers.arbitrary_devices
    assert isinstance(devices.speaker_layout, tuple) and len(devices.speaker_layout) == 4
    assert isinstance(devices.mic_array_layout, tuple) and len(devices.mic_array_layout) == 2
    for i, speaker in enumerate(devices.speaker_layout):
        side = -1 if i % 2 == 0 else 1
        assert speaker.position_m == pytest.approx((0.675 if i < 2 else 1.46, side * 0.66, 0.36))
        assert speaker.orientation_deg == (0, 0, -side * 90)
    for mic, y in zip(devices.mic_array_layout, (-0.05, 0.05), strict=True):
        assert mic.position_m == pytest.approx((0.84, y, 1.085))
        assert mic.orientation_deg == (0, 90, 0)
    path = tmp_path / "resolved.json"
    resolved = replace(spec, transducers=devices)
    path.write_text(json.dumps(resolved.to_dict()), encoding="utf-8")
    assert load_cabin_spec(path) == resolved


@pytest.mark.parametrize("name", ["hatchback", "mpv_3row", "sedan"])
def test_larger_layouts_append_mirrored_pairs(name: str) -> None:
    spec = load_cabin_spec(VEHICLES / f"{name}.json")
    assert spec.interior and spec.transducers
    full = replace(spec.transducers, speaker_layout="12ch", mic_array_layout="8ch")
    expanded = replace(spec, transducers=full)
    devices = resolve_transducers(expanded)
    speakers, mics = devices.speaker_layout, devices.mic_array_layout
    assert isinstance(speakers, tuple) and isinstance(mics, tuple)
    assert len(speakers) == 12 and len(mics) == 8
    for group in (speakers, mics):
        for left, right in zip(group[::2], group[1::2], strict=True):
            x, y, z = left.position_m
            assert y < 0 and right.position_m == (x, -y, z)
    for ns, nm in ((4, 2), (6, 4), (8, 6)):
        counts = replace(full, speaker_layout=f"{ns}ch", mic_array_layout=f"{nm}ch")
        subset = resolve_transducers(replace(spec, transducers=counts))
        assert subset.speaker_layout == speakers[:ns]
        assert subset.mic_array_layout == mics[:nm]
    # Upper doors share the lower door stations. The last dash pair sits inboard.
    for lower, upper in ((speakers[0], speakers[6]), (speakers[2], speakers[8])):
        assert upper.position_m[:2] == lower.position_m[:2]
        assert upper.position_m[2] > lower.position_m[2]
    assert speakers[4].position_m[0] == speakers[10].position_m[0] < spec.interior.dash_depth
    assert speakers[4].position_m[1] < speakers[10].position_m[1]
    # Moving seats must not move body-mounted channels.
    moved = replace(spec.interior, seat_fore_aft_offset=0.04)
    assert resolve_transducers(replace(expanded, interior=moved)) == devices
    assert (
        mics[4].position_m[0] < spec.interior.row1_x < mics[2].position_m[0] < spec.interior.row2_x
    )
    if spec.interior.row3_x is None:
        assert mics[6].position_m[1] < mics[0].position_m[1]
    else:
        assert mics[6].position_m[0] > spec.interior.row2_x


def test_explicit_groups_preserve_order_without_interior() -> None:
    coupe = load_cabin_spec(VEHICLES / "coupe.json")
    assert coupe.transducers
    microphones = coupe.transducers.mic_array_layout
    assert isinstance(microphones, tuple)
    assert resolve_transducers(coupe).mic_array_layout == microphones
    speakers = tuple(
        DeviceSpec(position_m=(1.1, y, 0.6), orientation_deg=(5, 10, 30)) for y in (0.4, -0.4)
    )
    explicit = replace(coupe.transducers, speaker_layout=speakers)
    mixed = replace(explicit, mic_array_layout="2ch")
    assert resolve_transducers(replace(coupe, transducers=mixed)).speaker_layout == speakers
    bare = load_cabin_spec(VEHICLES.parent / "examples/sedan_envelope.json")
    assert resolve_transducers(replace(bare, transducers=explicit)) == explicit
    with pytest.raises(ValueError, match="transducers"):
        resolve_transducers(bare)
    for layout in (mixed, coupe.transducers):
        with pytest.raises(ValueError, match="interior"):
            resolve_transducers(replace(bare, transducers=layout))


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
        ("interior", "seat_center_y", 0.4, "one coordinate per seat"),
        ("interior", "seat_center_y", [-0.4, 0.4], "one coordinate per seat"),
        ("interior", "seat_center_y", [0.4, -0.4, -0.45, 0, 0.45], "increase within row 1"),
        ("interior", "seat_center_y", [-0.4, 0.4, -0.45, 0, 0], "increase within row 2"),
        ("interior", "seat_center_y", [-0.4, 0.4, -0.45, False, 0.45], "finite number"),
        ("interior", "seat_center_y", [-0.4, 0.4, -0.45, float("nan"), 0.45], "finite number"),
        ("interior", "seat_center_y", [-1, 0.4, -0.45, 0, 0.45], "shoulder width"),
        ("interior", "seat_fore_aft_offset", [0, 0], "seat_fore_aft_offset"),
        ("interior", "headrest_width", [0.20, 0.22], "one value per seat"),
        ("interior", "headrest_width", True, "headrest_width"),
        ("interior", "headrest_width", float("inf"), "headrest_width"),
        ("interior", "headrest_width", 0.0, "headrest_width"),
        ("interior", "headrest_width", -0.1, "headrest_width"),
        ("interior", "headrest_width", 0.36, "headrest_width"),
        ("interior", "headrest_width", [0.2, 0.2, 0.2, 0.4, 0.2], "headrest_width for seat 4"),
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


def test_pillar_microphones_follow_the_windshield_edges() -> None:
    spec = load_cabin_spec(VEHICLES / "sedan.json")
    env = spec.envelope
    left, right = pillar_microphones(spec)
    x, y, z = left.position_m
    assert y < 0
    assert right.position_m == (x, -y, z)
    assert left.orientation_deg == (0, 0, 90)
    assert right.orientation_deg == (0, 0, -90)
    assert 2 * z == pytest.approx(env.sill_height + env.cabin_height - env.roof_arch_height)
    angle = radians(env.windshield_rake_deg)
    assert x * sin(angle) - (z - env.sill_height) * cos(angle) == pytest.approx(0.06)
    taper = (z - env.sill_height) / (env.cabin_height - env.sill_height)
    width = (1 - taper) * env.cabin_width_shoulder + taper * env.cabin_width_roof
    assert width / 2 + y == pytest.approx(0.06)
    steeper = replace(env, windshield_rake_deg=env.windshield_rake_deg + 1)
    assert pillar_microphones(replace(spec, envelope=steeper))[0].position_m[0] < x


def test_headrest_speakers_follow_only_the_selected_seat(tmp_path: Path) -> None:
    base = load_cabin_spec(VEHICLES / "mpv_3row.json")
    assert base.interior and base.transducers
    centers = (-0.43, 0.44, -0.39, 0.40, -0.42, 0.01, 0.45)
    layout = replace(
        base.interior,
        seats_per_row=(2, 2, 3),
        seat_center_y=centers,
        seat_fore_aft_offset=0,
        seatback_recline_deg=20,
    )
    spec = replace(base, interior=layout, occupants=None)
    moved = replace(
        spec,
        interior=replace(
            layout,
            seat_fore_aft_offset=(0, 0, 0, 0.04, 0, 0, 0),
            seatback_recline_deg=(20, 20, 20, 30, 20, 20, 20),
        ),
    )
    for index, y in enumerate(centers):
        pair = headrest_speakers(spec, seat_index=index)
        updated = headrest_speakers(moved, seat_index=index)
        assert [p.position_m[1] for p in pair] == pytest.approx([y - 0.065, y + 0.065])
        assert all(p.orientation_deg == (0, 0, 180) for p in pair)
        if index != 3:
            assert updated == pair
            continue
        rise = 0.34 * base.envelope.cabin_height
        dx = 0.04 + rise * (tan(radians(30)) - tan(radians(20)))
        for before, after in zip(pair, updated, strict=True):
            x, y0, z = before.position_m
            assert after.position_m == pytest.approx((x + dx, y0, z))
    assert pillar_microphones(spec) == pillar_microphones(moved)
    devices = replace(
        base.transducers,
        speaker_layout=headrest_speakers(moved, seat_index=3),
        mic_array_layout=pillar_microphones(moved),
    )
    explicit = replace(moved, transducers=devices)
    path = tmp_path / "local-pair.json"
    path.write_text(json.dumps(explicit.to_dict()), encoding="utf-8")
    assert resolve_transducers(load_cabin_spec(path)) == devices
    assert devices.arbitrary_devices == base.transducers.arbitrary_devices


def test_headrest_width_and_fixed_speaker_spacing(tmp_path: Path) -> None:
    spec = load_cabin_spec(VEHICLES / "sedan.json")
    assert spec.interior is not None
    shared = replace(spec.interior, headrest_width=0.2)
    assert shared.headrest_widths == (0.2,) * 5
    assert replace(spec, interior=shared).to_dict()["interior"]["headrest_width"] == 0.2
    widths = (0.18, 0.18, 0.13, 0.12, 0.20)
    varied = replace(spec, interior=replace(shared, headrest_width=widths))
    data = varied.to_dict()
    assert data["interior"]["headrest_width"] == list(widths)
    path = tmp_path / "headrests.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_cabin_spec(path) == varied
    for i in (2, 4):
        assert headrest_speakers(varied, seat_index=i) == headrest_speakers(spec, seat_index=i)
    with pytest.raises(ValueError, match="headrest_width.*seat_index 3"):
        headrest_speakers(varied, seat_index=3)


def test_headrest_requires_a_valid_seat() -> None:
    spec = load_cabin_spec(VEHICLES / "hatchback.json")
    for index in (-1, 5, True, 0.0, "1"):
        with pytest.raises(ValueError, match="seat_index"):
            headrest_speakers(spec, seat_index=index)
    bare = load_cabin_spec(VEHICLES.parent / "examples/sedan_envelope.json")
    with pytest.raises(ValueError, match="interior"):
        headrest_speakers(bare, seat_index=0)
