"""Synthetic, body-fixed point transducers for the channel-count presets."""

from .spec import CabinSpec, DeviceSpec, TransducerSpec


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
