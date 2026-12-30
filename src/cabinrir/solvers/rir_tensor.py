"""HDF5 v1 impulse responses. Requires the optional rir extra."""

import json
from dataclasses import dataclass
from pathlib import Path
from sys import float_info
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from .._config import unique_fields

_SCHEMA = "cabinrir.rir.v1"


def _number(value: Any) -> bool:
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _positions(value: Any, name: str, count: int) -> None:
    if (
        not isinstance(value, list)
        or len(value) != count
        or any(
            not isinstance(xyz, list) or len(xyz) != 3 or not all(map(_number, xyz))
            for xyz in value
        )
    ):
        raise ValueError(f"{name} must contain {count} finite XYZ triples in meters")


def _metadata_json(data: dict[str, Any], rate: int, sources: int, receivers: int) -> str:
    if not isinstance(data, dict):
        raise ValueError("metadata must be a JSON object")
    for name in ("cabin_spec", "material_spec"):
        if not isinstance(data.get(name), dict) or not data[name]:
            raise ValueError(f"{name} must be a nonempty JSON object")
    if type(data.get("seed")) is not int:
        raise ValueError("seed must be an integer")
    if not isinstance(data.get("solver_version"), str) or not data["solver_version"].strip():
        raise ValueError("solver_version must be a nonempty string")
    if data.get("direction") not in ("forward", "reciprocal"):
        raise ValueError("direction must be forward or reciprocal")
    if not _number(data.get("c0")) or data["c0"] <= 0:
        raise ValueError("c0 must be positive and finite in m/s")
    if "crossover_hz" not in data:
        raise ValueError("crossover_hz is required, use null for a single-band solver")
    crossover = data["crossover_hz"]
    if crossover is not None and (not _number(crossover) or not 0 < crossover < rate / 2):
        raise ValueError("crossover_hz must be positive and below Nyquist or null")
    _positions(data.get("source_positions"), "source_positions", sources)
    _positions(data.get("receiver_positions"), "receiver_positions", receivers)
    if "descriptors" in data and not isinstance(data["descriptors"], dict):
        raise ValueError("descriptors must be a JSON object")

    try:
        text = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata must contain only finite JSON values") from exc
    # JSON silently converts tuples to lists and numeric keys to strings.
    if json.loads(text) != data:
        raise ValueError("metadata requires JSON lists and string keys")
    return text


@dataclass(frozen=True, eq=False)
class RIRTensor:
    """Physical source × receiver × time, including for reciprocal solver passes."""

    rirs: NDArray[np.float32]
    sample_rate_hz: int
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> str:
        if type(self.sample_rate_hz) is not int or self.sample_rate_hz not in (16000, 48000):
            raise ValueError("sample_rate_hz must be 16000 or 48000")
        if (
            not isinstance(self.rirs, np.ndarray)
            or self.rirs.dtype.type is not np.float32
            or np.ma.isMaskedArray(self.rirs)
        ):
            raise ValueError("rirs must be an unmasked float32 array")
        if self.rirs.ndim != 3 or not self.rirs.size:
            raise ValueError("rirs must have nonempty [sources, receivers, samples] axes")
        if not np.isfinite(self.rirs).all():
            raise ValueError("rirs must contain finite samples")
        sources, receivers, _ = self.rirs.shape
        return _metadata_json(self.metadata, self.sample_rate_hz, sources, receivers)


def save_hdf5(path: str | Path, tensor: RIRTensor) -> None:
    """Create a new HDF5 file. Recheck mutable samples and metadata before opening it."""
    metadata = tensor._validate()
    with h5py.File(path, "x") as file:
        file.attrs["schema"] = _SCHEMA
        file.attrs["sample_rate_hz"] = tensor.sample_rate_hz
        file.create_dataset("rirs", data=tensor.rirs)
        file.create_dataset("metadata", data=metadata, dtype=h5py.string_dtype("utf-8"))


def load_hdf5(path: str | Path) -> RIRTensor:
    """Read one HDF5 v1 tensor without changing sample values or channel order."""
    with h5py.File(path, "r") as file:
        schema = file.attrs.get("schema")
        if not isinstance(schema, str) or schema != _SCHEMA:
            raise ValueError("missing or unsupported RIRTensor schema")
        rate = file.attrs.get("sample_rate_hz")
        if not isinstance(rate, (int, np.integer)):
            raise ValueError("sample_rate_hz must be an integer attribute")
        metadata = file.get("metadata")
        if not isinstance(metadata, h5py.Dataset) or metadata.shape != ():
            raise ValueError("metadata must be a scalar dataset")
        info = h5py.check_string_dtype(metadata.dtype)
        if info is None or info.encoding != "utf-8":
            raise ValueError("metadata must contain UTF-8 JSON")
        try:
            data = json.loads(metadata.asstr()[()], object_pairs_hook=unique_fields)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("metadata must contain UTF-8 JSON") from exc
        rirs = file.get("rirs")
        if (
            not isinstance(rirs, h5py.Dataset)
            or rirs.ndim != 3
            or rirs.dtype.type is not np.float32
        ):
            raise ValueError("rirs must be a three-dimensional float32 dataset")
        return RIRTensor(rirs[...], int(rate), data)
