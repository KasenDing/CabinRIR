"""Synthetic point placements for vehicle transducers and portable devices."""

from math import radians, sin, tan
from typing import Literal

from ._seat_frame import FRONT, back_rise, cushion_height, headrest_front
from .spec import CabinSpec, DeviceSpec, TransducerSpec, _seat_values


def _pair(
    x: float, y: float, z: float, *, inward: bool = False, down: bool = False
) -> tuple[DeviceSpec, ...]:
    """Left then right, with local +X as the acoustic axis."""
    return tuple(
        DeviceSpec(
            position_m=(x, side * y, z),
            orientation_deg=(0, 90 if down else 0, -90 * side if inward else 0),
        )
        for side in (-1, 1)
    )


def _channels(preset: str, *pairs: tuple[DeviceSpec, ...]) -> tuple[DeviceSpec, ...]:
    count = int(preset.removesuffix("ch"))
    return tuple(pose for pair in pairs[: count // 2] for pose in pair)


def resolve_transducers(spec: CabinSpec) -> TransducerSpec:
    """Expand channel counts to ordered poses, leaving explicit device groups unchanged.

    Fixed mounting points follow the nominal row references, independent of
    seat travel and occupancy. The solver checks clearance on the built mesh.
    """
    if not isinstance(spec, CabinSpec) or spec.transducers is None:
        raise ValueError("expected a CabinSpec with transducers")
    devices = spec.transducers
    speakers, mics = devices.speaker_layout, devices.mic_array_layout
    if not isinstance(speakers, str) and not isinstance(mics, str):
        return devices

    env, layout = spec.envelope, spec.interior
    if layout is None:
        raise ValueError("channel-count presets require an interior layout")
    if isinstance(speakers, str):
        front = (layout.dash_depth + layout.row1_x) / 2
        rear = layout.row2_x - 0.22
        side = env.cabin_width_shoulder / 2 - 0.05
        sill = env.sill_height
        dash = layout.dash_depth - 0.10
        speakers = _channels(
            speakers,
            _pair(front, side, 0.36, inward=True),
            _pair(rear, side, 0.36, inward=True),
            _pair(dash, env.cabin_width_shoulder / 4, sill + 0.08),
            _pair(front, side, sill - 0.07, inward=True),
            _pair(rear, side, sill - 0.07, inward=True),
            _pair(dash, 0.10, sill + 0.08),
        )
    if isinstance(mics, str):
        eave = env.cabin_height - env.roof_arch_height
        between = (layout.row1_x + layout.row2_x) / 2
        mics = _channels(
            mics,
            _pair(layout.row1_x, 0.05, eave - 0.08, down=True),
            _pair(between, 0.05, eave - 0.10, down=True),
            _pair(layout.dash_depth + 0.06, 0.05, 0.76 * env.cabin_height),
            _pair(layout.row3_x, 0.05, eave - 0.08, down=True)
            if layout.row3_x is not None
            else _pair(layout.row1_x, 0.16, eave - 0.08, down=True),
        )

    result = TransducerSpec(
        speaker_layout=speakers, mic_array_layout=mics, arbitrary_devices=devices.arbitrary_devices
    )
    result.check_positions(env)
    return result


def pillar_microphones(spec: CabinSpec) -> tuple[DeviceSpec, ...]:
    """Point microphones near the front glass edges, vehicle left then right."""
    if not isinstance(spec, CabinSpec):
        raise ValueError("expected a CabinSpec")
    env = spec.envelope
    eave = env.cabin_height - env.roof_arch_height
    z = (env.sill_height + eave) / 2
    taper = (z - env.sill_height) / (env.cabin_height - env.sill_height)
    width = env.cabin_width_shoulder + taper * (env.cabin_width_roof - env.cabin_width_shoulder)
    rake = radians(env.windshield_rake_deg)
    x = (z - env.sill_height) / tan(rake) + 0.06 / sin(rake)
    pair = _pair(x, width / 2 - 0.06, z, inward=True)
    for mic in pair:
        mic.check_position(env)
    return pair


def headrest_speakers(spec: CabinSpec, *, seat_index: int) -> tuple[DeviceSpec, ...]:
    """Forward-facing stereo pair on one seat, in zero-based occupant mask order."""
    if not isinstance(spec, CabinSpec) or spec.interior is None:
        raise ValueError("headrest speakers require a cabin with an interior")
    env, layout = spec.envelope, spec.interior
    count = sum(layout.row_sizes)
    if type(seat_index) is not int or not 0 <= seat_index < count:
        raise ValueError(f"seat_index must be an integer in [0, {count})")
    offset = 0.065
    if layout.headrest_widths[seat_index] < 2 * offset:
        raise ValueError(f"headrest_width at seat_index {seat_index} cannot fit the 0.13 m pair")
    slides = _seat_values("seat_fore_aft_offset", layout.seat_fore_aft_offset, count)
    angles = _seat_values("seatback_recline_deg", layout.seatback_recline_deg, count)
    index = seat_index
    for row, centers in enumerate(layout.seat_rows_y, start=1):
        if index < len(centers):
            break
        index -= len(centers)
    reference = getattr(layout, f"row{row}_x")
    rise = back_rise(env, reference)
    if rise <= 0:
        raise ValueError("insufficient space for a backrest under the rear glass")
    front = headrest_front(reference + slides[seat_index], rise, angles[seat_index])
    z = cushion_height(env) + rise + layout.headrest_height / 2
    pair = tuple(
        DeviceSpec(position_m=(front - 0.05, centers[index] + dy, z), orientation_deg=(0, 0, 180))
        for dy in (-offset, offset)
    )
    for speaker in pair:
        speaker.check_position(env)
    return pair


def front_phone_pose(
    spec: CabinSpec,
    *,
    seat_index: int,
    placement: Literal["dashboard", "handheld", "lap"],
) -> DeviceSpec:
    """Place one phone by the zero-based front seat, ordered from left to right.

    The dashboard mount stays fixed as the seat slides. The handheld position
    follows the seat. The lap proxy sits between the dash and the cushion edge
    because the occupant model has no legs. Check each microphone against the
    built cabin before simulating the selected placement.
    """
    if not isinstance(spec, CabinSpec) or spec.interior is None:
        raise ValueError("expected a CabinSpec with an interior layout")
    env, layout = spec.envelope, spec.interior
    centers = layout.seat_rows_y[0]
    if type(seat_index) is not int or not 0 <= seat_index < len(centers):
        raise ValueError("seat_index must identify a seat in the front row")
    if not isinstance(placement, str) or placement not in ("dashboard", "handheld", "lap"):
        raise ValueError("placement must be dashboard, handheld or lap")

    slides = _seat_values(
        "seat_fore_aft_offset", layout.seat_fore_aft_offset, sum(layout.row_sizes)
    )
    x, y = layout.row1_x + slides[seat_index], centers[seat_index]
    dash = layout.dash_depth
    if placement == "dashboard":
        position = (dash - 0.04, 0.5 * y, env.sill_height + 0.11)
        angles = (90, 0, 90)
    elif placement == "handheld":
        position = (x - 0.24, 0.45 * y, env.sill_height + 0.06)
        angles = (0, -65, 180)
    else:
        position = ((dash + x + FRONT) / 2, y, cushion_height(env) + 0.14)
        angles = (0, 0, 90)
    pose = DeviceSpec(position_m=position, orientation_deg=angles)
    pose.check_position(env)
    return pose
