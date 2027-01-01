"""Validate cabin inputs before handing them to a geometry backend."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import MISSING, asdict, dataclass, fields
from itertools import pairwise
from pathlib import Path
from sys import float_info
from typing import Any, Literal, get_args

from .._config import unique_fields

BodyClass = Literal["sedan", "hatchback", "suv", "mpv_3row", "pickup", "coupe"]
SeatValues = float | tuple[float, ...]
SEAT_WIDTH_M = 0.36
HEADREST_WIDTH_M = SEAT_WIDTH_M / 2


def _check_number(name: str, value: float, unit: str) -> None:
    # Exclude booleans and check the range before converting arbitrary JSON integers.
    if type(value) not in (int, float) or not -float_info.max <= value <= float_info.max:
        raise ValueError(f"{name} must be a finite number in {unit}")


def _check_range(name: str, value: float, low: float, high: float, unit: str) -> None:
    _check_number(name, value, unit)
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high} {unit}, got {value}")


def _seat_values(name: str, value: SeatValues, count: int) -> tuple[float, ...]:
    if isinstance(value, tuple):
        if len(value) != count:
            raise ValueError(f"{name} requires one value per seat ({count})")
        return value
    return (value,) * count


@dataclass(frozen=True, kw_only=True)
class CabinEnvelope:
    """Inside dimensions of the cabin, including any coupled cargo space."""

    cabin_length: float
    cabin_width_shoulder: float
    cabin_width_roof: float
    cabin_height: float
    windshield_rake_deg: float
    rear_glass_rake_deg: float
    roof_arch_height: float
    cargo_coupled: bool
    cargo_length: float

    def __post_init__(self) -> None:
        for name, value, low, high, unit in (
            ("cabin_length", self.cabin_length, 1.70, 3.40, "m"),
            ("cabin_width_shoulder", self.cabin_width_shoulder, 1.30, 1.65, "m"),
            ("cabin_width_roof", self.cabin_width_roof, 1.05, 1.40, "m"),
            ("cabin_height", self.cabin_height, 1.08, 1.45, "m"),
            ("windshield_rake_deg", self.windshield_rake_deg, 25, 42, "deg"),
            ("rear_glass_rake_deg", self.rear_glass_rake_deg, 20, 88, "deg"),
            ("roof_arch_height", self.roof_arch_height, 0.02, 0.08, "m"),
            ("cargo_length", self.cargo_length, 0, 1.10, "m"),
        ):
            _check_range(f"envelope.{name}", value, low, high, unit)

        if self.cabin_width_roof > self.cabin_width_shoulder:
            raise ValueError("envelope.cabin_width_roof cannot exceed cabin_width_shoulder")
        if not isinstance(self.cargo_coupled, bool):
            raise ValueError("envelope.cargo_coupled must be a boolean")
        if self.cargo_coupled != (self.cargo_length > 0):
            raise ValueError("envelope.cargo_length must be positive if coupled and 0 m otherwise")

    @property
    def sill_height(self) -> float:
        """Height of the glass base and dashboard top in meters."""
        return 0.55 * self.cabin_height


@dataclass(frozen=True, kw_only=True)
class InteriorSpec:
    """Rows run front to rear. Within each row seats run from vehicle left to right."""

    num_rows: int
    row1_x: float
    row2_x: float
    row3_x: float | None = None
    seats_per_row: tuple[int, ...] | None = None
    seat_center_y: tuple[float, ...] | None = None
    seat_fore_aft_offset: SeatValues
    seatback_recline_deg: SeatValues
    headrest_height: float
    headrest_width: SeatValues | None = None
    seat_trim_type: Literal["fabric", "leather"]
    dash_depth: float
    console_width: float
    console_height: float
    pillar_width: float
    a_pillar_depth: float | None = None
    b_pillar_depth: float | None = None
    rear_pillar_depth: float | None = None

    @property
    def row_sizes(self) -> tuple[int, ...]:
        if self.seats_per_row is not None:
            return self.seats_per_row
        return (2, 3) if self.num_rows == 2 else (2, 3, 3)

    @property
    def headrest_widths(self) -> tuple[float, ...]:
        """Resolved widths in meters, including vacant seats in occupant mask order."""
        width = HEADREST_WIDTH_M if self.headrest_width is None else self.headrest_width
        return _seat_values("interior.headrest_width", width, sum(self.row_sizes))

    @property
    def seat_rows_y(self) -> tuple[tuple[float, ...], ...]:
        """Seat centers in meters, grouped by row in occupant mask order."""
        rows: list[tuple[float, ...]] = []
        lane = self.console_width / 2 + SEAT_WIDTH_M / 2 + 0.09
        start = 0
        for row, size in enumerate(self.row_sizes):
            if self.seat_center_y is not None:
                rows.append(self.seat_center_y[start : start + size])
            elif size == 1:
                rows.append((-lane if row == 0 else 0.0,))
            elif size == 2:
                rows.append((-lane, lane))
            else:
                rows.append((-0.44, 0.0, 0.44))
            start += size
        return tuple(rows)

    def __post_init__(self) -> None:
        if type(self.num_rows) is not int or self.num_rows not in (2, 3):
            raise ValueError("interior.num_rows must be 2 or 3")
        if (self.num_rows == 3) != (self.row3_x is not None):
            raise ValueError("interior.row3_x is required only for three rows")
        if (
            not isinstance(self.row_sizes, tuple)
            or len(self.row_sizes) != self.num_rows
            or any(type(n) is not int or not 1 <= n <= 3 for n in self.row_sizes)
        ):
            raise ValueError("interior.seats_per_row requires 1 to 3 seats for each row")
        if self.seat_trim_type not in ("fabric", "leather"):
            raise ValueError("interior.seat_trim_type must be fabric or leather")
        for name, low, high in (
            ("row1_x", 0.75, 1.05),
            ("row2_x", 1.60, 2.05),
            ("headrest_height", 0.18, 0.28),
            ("dash_depth", 0.45, 0.70),
            ("console_width", 0.18, 0.32),
            ("console_height", 0.25, 0.45),
            ("pillar_width", 0.08, 0.14),
        ):
            _check_range(f"interior.{name}", getattr(self, name), low, high, "m")
        for name in ("a_pillar_depth", "b_pillar_depth", "rear_pillar_depth"):
            depth = getattr(self, name)
            if depth is not None:
                _check_number(f"interior.{name}", depth, "m")
                if depth <= 0:
                    raise ValueError(f"interior.{name} must be positive in m")
        if self.row3_x is not None:
            _check_range("interior.row3_x", self.row3_x, 2.40, 2.85, "m")
        for index, width in enumerate(self.headrest_widths, start=1):
            name = f"interior.headrest_width for seat {index}"
            _check_number(name, width, "m")
            if not 0 < width < SEAT_WIDTH_M:
                raise ValueError(f"{name} must be positive and below {SEAT_WIDTH_M} m")
        if self.seat_center_y is not None:
            if not isinstance(self.seat_center_y, tuple) or len(self.seat_center_y) != sum(
                self.row_sizes
            ):
                raise ValueError("interior.seat_center_y requires one coordinate per seat")
            for y in self.seat_center_y:
                _check_number("interior.seat_center_y", y, "m")
            for row, centers in enumerate(self.seat_rows_y, start=1):
                if any(left >= right for left, right in pairwise(centers)):
                    raise ValueError(f"interior.seat_center_y must increase within row {row}")
        for name, values, low, high, unit in (
            ("seat_fore_aft_offset", self.seat_fore_aft_offset, -0.12, 0.12, "m"),
            ("seatback_recline_deg", self.seatback_recline_deg, 18, 32, "deg"),
        ):
            for item in _seat_values(name, values, sum(self.row_sizes)):
                _check_range(f"interior.{name}", item, low, high, unit)

    def check_clearance(self, envelope: CabinEnvelope) -> None:
        """Check reference points and actual seat slides against the passenger space."""
        for name in ("a_pillar_depth", "rear_pillar_depth"):
            depth = getattr(self, name)
            if depth is not None and depth >= envelope.cabin_width_shoulder / 2:
                raise ValueError(f"interior.{name} must be less than half the shoulder width")
        if self.b_pillar_depth is not None and self.b_pillar_depth >= envelope.cabin_width_roof / 2:
            raise ValueError("interior.b_pillar_depth must be less than half the roof width")
        if self.seat_center_y is not None and any(
            abs(y) >= envelope.cabin_width_shoulder / 2 for y in self.seat_center_y
        ):
            raise ValueError("interior.seat_center_y must lie strictly inside the shoulder width")
        limit = envelope.cabin_length - envelope.cargo_length
        offsets = iter(
            _seat_values("seat_fore_aft_offset", self.seat_fore_aft_offset, sum(self.row_sizes))
        )
        previous = self.dash_depth
        for row, count in enumerate(self.row_sizes, start=1):
            reference = getattr(self, f"row{row}_x")
            positions = [reference] + [reference + next(offsets) for _ in range(count)]
            if min(positions) <= previous or max(positions) >= limit:
                raise ValueError(
                    f"interior.row{row}_x including seat offsets must lie "
                    f"strictly between {previous:g} and {limit:g} m"
                )
            previous = max(positions)


@dataclass(frozen=True, kw_only=True)
class OccupantSpec:
    """Occupancy and poses in the same order as the seats."""

    occupant_mask: tuple[bool, ...]
    occupant_stature: SeatValues
    head_yaw_deg: SeatValues
    head_pitch_deg: SeatValues

    def __post_init__(self) -> None:
        if (
            not isinstance(self.occupant_mask, tuple)
            or not self.occupant_mask
            or any(type(flag) is not bool for flag in self.occupant_mask)
        ):
            raise ValueError("occupants.occupant_mask must be a nonempty array of booleans")
        for name, values, low, high, unit in (
            ("occupant_stature", self.occupant_stature, 1.55, 1.90, "m"),
            ("head_yaw_deg", self.head_yaw_deg, -45, 45, "deg"),
            ("head_pitch_deg", self.head_pitch_deg, -20, 20, "deg"),
        ):
            for item in _seat_values(name, values, len(self.occupant_mask)):
                _check_range(f"occupants.{name}", item, low, high, unit)


@dataclass(frozen=True, kw_only=True)
class DeviceSpec:
    """Cabin-frame XYZ coordinates and roll, pitch, yaw in degrees."""

    position_m: tuple[float, float, float]
    orientation_deg: tuple[float, float, float]

    def __post_init__(self) -> None:
        for name, vector in (
            ("position_m", self.position_m),
            ("orientation_deg", self.orientation_deg),
        ):
            if not isinstance(vector, tuple) or len(vector) != 3:
                raise ValueError(f"device.{name} must have three components")
        for value in self.position_m:
            _check_number("device.position_m", value, "m")
        for angle, limit in zip(self.orientation_deg, (180, 90, 180), strict=True):
            _check_range("device.orientation_deg", angle, -limit, limit, "deg")

    def check_position(self, envelope: CabinEnvelope) -> None:
        x, y, z = self.position_m
        if not (
            0 <= x <= envelope.cabin_length
            and abs(y) <= envelope.cabin_width_shoulder / 2
            and 0 <= z <= envelope.cabin_height
        ):
            raise ValueError("device.position_m is outside the cabin bounding box in m")


@contextmanager
def _device_context(layout: str, index: int) -> Iterator[None]:
    """Keep the same list path during construction and later cabin clearance checks."""
    try:
        yield
    except ValueError as exc:
        path = f"transducers.{layout}[{index}]"
        message = str(exc)
        if message.startswith("device."):
            message = f"{path}.{message.removeprefix('device.')}"
        else:
            message = f"{path}: {message}"
        raise ValueError(message) from exc


@dataclass(frozen=True, kw_only=True)
class TransducerSpec:
    """Preset channel counts or explicit poses for each group of devices."""

    speaker_layout: str | tuple[DeviceSpec, ...]
    mic_array_layout: str | tuple[DeviceSpec, ...]
    arbitrary_devices: tuple[DeviceSpec, ...] = ()

    def __post_init__(self) -> None:
        for name, layout, presets in (
            ("speaker_layout", self.speaker_layout, ("4ch", "6ch", "8ch", "12ch")),
            ("mic_array_layout", self.mic_array_layout, ("2ch", "4ch", "6ch", "8ch")),
            ("arbitrary_devices", self.arbitrary_devices, ()),
        ):
            if isinstance(layout, str) and layout in presets:
                continue
            if (
                not isinstance(layout, tuple)
                or (presets and not layout)
                or any(not isinstance(device, DeviceSpec) for device in layout)
            ):
                raise ValueError(f"invalid transducers.{name} preset or device list")

    def check_positions(self, envelope: CabinEnvelope) -> None:
        for name in ("speaker_layout", "mic_array_layout", "arbitrary_devices"):
            layout = getattr(self, name)
            if isinstance(layout, tuple):
                for index, device in enumerate(layout):
                    with _device_context(name, index):
                        device.check_position(envelope)


@dataclass(frozen=True, kw_only=True)
class CabinSpec:
    """Validated cabin inputs, with optional seat, occupant and device layouts."""

    body_class: BodyClass
    envelope: CabinEnvelope
    target_transition_hz: float
    interior: InteriorSpec | None = None
    occupants: OccupantSpec | None = None
    transducers: TransducerSpec | None = None

    def __post_init__(self) -> None:
        if self.body_class not in get_args(BodyClass):
            raise ValueError(f"body_class must be one of {', '.join(get_args(BodyClass))}")
        _check_number("target_transition_hz", self.target_transition_hz, "Hz")
        if self.target_transition_hz <= 0:
            raise ValueError("target_transition_hz must be positive in Hz")
        for name, model in _SECTIONS.items():
            section = getattr(self, name)
            if section is None and name != "envelope":
                continue
            if not isinstance(section, model):
                raise ValueError(f"{name} must be a {model.__name__}")
        if self.interior is not None:
            self.interior.check_clearance(self.envelope)
        if self.occupants is not None:
            if self.interior is None or len(self.occupants.occupant_mask) != sum(
                self.interior.row_sizes
            ):
                raise ValueError("occupants.occupant_mask requires one boolean per interior seat")
        if self.transducers is not None:
            self.transducers.check_positions(self.envelope)

    @staticmethod
    def from_dict(raw: object) -> "CabinSpec":
        """Validate a decoded configuration, including a saved cabin snapshot."""
        data = _checked_fields(raw, CabinSpec)
        for name, model in _SECTIONS.items():
            if name not in data:
                continue
            section = _checked_fields(data[name], model)
            if model is TransducerSpec:
                for key, layout in section.items():
                    if isinstance(layout, tuple):
                        devices = []
                        for index, entry in enumerate(layout):
                            with _device_context(key, index):
                                devices.append(DeviceSpec(**_checked_fields(entry, DeviceSpec)))
                        section[key] = tuple(devices)
            data[name] = model(**section)
        return CabinSpec(**data)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible fields, omitting absent sections and optional row data."""
        return asdict(
            self,
            dict_factory=lambda pairs: {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in pairs
                if value is not None
            },
        )

    def minimum_feature_size_m(self, *, c0: float = 343.0) -> float:
        """Return a quarter wavelength at the transition frequency for c0 in m/s."""
        _check_number("c0", c0, "m/s")
        if c0 <= 0:
            raise ValueError("c0 must be positive in m/s")
        size = (c0 / 4) / self.target_transition_hz
        if not 0 < size <= float_info.max:
            raise ValueError("c0 and target_transition_hz must give a finite, positive size in m")
        return size


_SECTIONS = {
    "envelope": CabinEnvelope,
    "interior": InteriorSpec,
    "occupants": OccupantSpec,
    "transducers": TransducerSpec,
}


def _checked_fields(data: object, model: type) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{model.__name__} must be a JSON object or YAML mapping")
    expected = {field.name: field for field in fields(model)}
    if unknown := data.keys() - expected.keys():
        raise ValueError(f"{model.__name__} has unknown fields: {', '.join(sorted(unknown))}")
    required = {
        name
        for name, field in expected.items()
        if field.default is MISSING and field.default_factory is MISSING
    }
    if missing := required - data.keys():
        raise ValueError(f"{model.__name__} is missing fields: {', '.join(sorted(missing))}")
    return {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}


def _read_yaml(source: str) -> object:
    try:
        import yaml
    except ImportError as exc:
        raise ValueError('YAML input requires python -m pip install -e ".[yaml]"') from exc

    class UniqueLoader(yaml.SafeLoader):
        def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[str, Any]:
            self.flatten_mapping(node)
            return unique_fields(self.construct_pairs(node, deep=deep))

    try:
        return yaml.load(source, Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML: {exc}") from exc


def load_cabin_spec(path: str | Path) -> CabinSpec:
    """Read UTF-8 JSON or optional YAML. Both formats share the same schema."""
    path = Path(path)
    source = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        raw = _read_yaml(source)
    else:
        raw = json.loads(source, object_pairs_hook=unique_fields)
    return CabinSpec.from_dict(raw)
