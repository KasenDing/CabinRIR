"""Validate cabin inputs before handing them to a geometry backend."""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from sys import float_info
from typing import Any, Literal, get_args

BodyClass = Literal["sedan", "hatchback", "suv", "mpv_3row", "pickup", "coupe"]


def _check_number(name: str, value: float, unit: str) -> None:
    # Exclude booleans and check the range before converting arbitrary JSON integers.
    if type(value) not in (int, float) or not -float_info.max <= value <= float_info.max:
        raise ValueError(f"{name} must be a finite number in {unit}")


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
            _check_number(f"envelope.{name}", value, unit)
            if not low <= value <= high:
                raise ValueError(
                    f"envelope.{name} must be between {low} and {high} {unit}, got {value}"
                )

        if self.cabin_width_roof > self.cabin_width_shoulder:
            raise ValueError("envelope.cabin_width_roof cannot exceed cabin_width_shoulder")
        if not isinstance(self.cargo_coupled, bool):
            raise ValueError("envelope.cargo_coupled must be a boolean")
        if self.cargo_coupled != (self.cargo_length > 0):
            raise ValueError("envelope.cargo_length must be positive if coupled and 0 m otherwise")


@dataclass(frozen=True, kw_only=True)
class CabinSpec:
    """Validated inputs for a cabin envelope. Interior geometry is still planned."""

    body_class: BodyClass
    envelope: CabinEnvelope
    target_transition_hz: float

    def __post_init__(self) -> None:
        if self.body_class not in get_args(BodyClass):
            raise ValueError(f"body_class must be one of {', '.join(get_args(BodyClass))}")
        if not isinstance(self.envelope, CabinEnvelope):
            raise ValueError("envelope must be a CabinEnvelope")
        _check_number("target_transition_hz", self.target_transition_hz, "Hz")
        if self.target_transition_hz <= 0:
            raise ValueError("target_transition_hz must be positive in Hz")

    def minimum_feature_size_m(self, *, c0: float = 343.0) -> float:
        """Return a quarter wavelength at the transition frequency for c0 in m/s."""
        _check_number("c0", c0, "m/s")
        if c0 <= 0:
            raise ValueError("c0 must be positive in m/s")
        size = (c0 / 4) / self.target_transition_hz
        if not 0 < size <= float_info.max:
            raise ValueError("c0 and target_transition_hz must give a finite, positive size in m")
        return size


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate field: {name}")
        result[name] = value
    return result


def _check_fields(data: object, model: type[CabinSpec] | type[CabinEnvelope]) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{model.__name__} must be a JSON object")
    expected = {field.name for field in fields(model)}
    if unknown := data.keys() - expected:
        raise ValueError(f"{model.__name__} has unknown fields: {', '.join(sorted(unknown))}")
    if missing := expected - data.keys():
        raise ValueError(f"{model.__name__} is missing fields: {', '.join(sorted(missing))}")


def load_cabin_spec(path: str | Path) -> CabinSpec:
    """Read a UTF-8 JSON file. Invalid inputs raise ValueError, file errors raise OSError."""
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    _check_fields(data, CabinSpec)
    _check_fields(data["envelope"], CabinEnvelope)
    data["envelope"] = CabinEnvelope(**data["envelope"])
    return CabinSpec(**data)
