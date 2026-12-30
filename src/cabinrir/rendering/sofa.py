"""Single-radius, on-axis-referenced SOFA transfer functions for known bearings."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..solvers._arrays import finite_numbers

Role = Literal["source", "receiver"]
_TOL = 1e-8  # chord distance on a unit sphere


def _row(directions: NDArray[np.float64], bearing: ArrayLike) -> int:
    vector = finite_numbers(bearing, "bearing_xyz")
    if vector.shape != (3,) or not np.isclose(np.linalg.norm(vector), 1, rtol=0, atol=_TOL):
        raise ValueError("bearing_xyz must be a local unit vector")
    matches = np.flatnonzero(np.linalg.norm(directions - vector, axis=1) <= _TOL)
    if matches.size != 1:
        raise ValueError("expected exactly one measured direction at this bearing")
    return int(matches[0])


@dataclass(frozen=True, eq=False)
class SofaDirectivity:
    """Complex pressure ratios relative to local +X at the measured frequencies."""

    role: Role
    frequencies_hz: NDArray[np.float64]
    directions_xyz: NDArray[np.float64]
    _ratios: NDArray[np.complex128]

    def __post_init__(self) -> None:
        # Check the lookup axes even for a pattern assembled outside the file reader.
        f, xyz = self.frequencies_hz, self.directions_xyz
        if (
            self.role not in ("source", "receiver")
            or not all(isinstance(a, np.ndarray) for a in (f, xyz, self._ratios))
            or f.ndim != 1
            or not f.size
            or xyz.ndim != 2
            or not xyz.size
            or xyz.shape[1] != 3
            or self._ratios.shape != (len(xyz), len(f))
        ):
            raise ValueError("expected SOFA ratios indexed by direction and frequency")

    def gain(self, bearing_xyz: ArrayLike, frequencies_hz: ArrayLike) -> NDArray[np.complex128]:
        """Look up one measured local bearing and exact bins in the requested order."""
        row = _row(self.directions_xyz, bearing_xyz)
        f = finite_numbers(frequencies_hz, "frequencies_hz")
        if f.ndim != 1 or f.size == 0:
            raise ValueError("frequencies_hz must be a nonempty vector")
        indices = np.searchsorted(self.frequencies_hz, f)
        if np.any(indices == self.frequencies_hz.size) or not np.array_equal(
            self.frequencies_hz[indices], f
        ):
            raise ValueError("requested frequency is absent from the SOFA file")
        return self._ratios[row, indices]


def _attrs(item: h5py.File | h5py.Dataset, **expected: str) -> None:
    for key, value in expected.items():
        actual = item.attrs.get(key)
        if isinstance(actual, bytes):
            actual = actual.decode("utf-8")
        if not isinstance(actual, str) or actual != value:
            raise ValueError(f"expected {key}={value!r} on {item.name}")


def _read(file: h5py.File, name: str, axes: str, **attrs: str) -> NDArray[np.float64]:
    item = file.get(name)
    if not isinstance(item, h5py.Dataset) or item.ndim != len(axes) or item.dtype.kind != "f":
        raise ValueError(f"expected real SOFA variable {name} with axes {axes}")
    _attrs(item, **attrs)
    for i, axis in enumerate(axes):
        scale = file.get(axis)
        if not isinstance(scale, h5py.Dataset) or scale.shape != (item.shape[i],):
            raise ValueError(f"incorrect size of {axis} in {name}")
        if name != axis and (len(item.dims[i]) != 1 or item.dims[i][0] != scale):
            raise ValueError(f"unexpected dimension order for {name}")
    if any(key in item.attrs for key in ("scale_factor", "add_offset")):
        raise ValueError(f"packed SOFA variable {name} is unsupported")
    values = item[...].astype(np.float64, copy=False)
    if (
        not values.size
        or not np.isfinite(values).all()
        or np.any(values == 9.969209968386869e36)  # netCDF default float/double fill
        or any(
            np.any(values == item.attrs[key])
            for key in ("_FillValue", "missing_value")
            if key in item.attrs
        )
    ):
        raise ValueError(f"missing or invalid values in {name}")
    return values


def _positions(file: h5py.File, source: bool) -> NDArray[np.float64]:
    xyz = dict(Type="cartesian", Units="metre")
    fixed, moving, axis = ("Source", "Receiver", "R") if source else ("Receiver", "Source", "M")
    for name, axes in (("Listener", "IC"), ("Emitter", "EC"), (fixed, "IC")):
        position = _read(file, name + "Position", axes, **xyz)
        if position.shape != (1, 3) or position.any():
            raise ValueError(f"{name} must be at the origin")
    for name in ("Source", "Listener"):
        if source or name + "View" in file or name + "Up" in file:
            view = _read(file, name + "View", "IC", **xyz)
            up = _read(file, name + "Up", "IC")
            if not np.array_equal(view, [[1, 0, 0]]) or not np.array_equal(up, [[0, 0, 1]]):
                raise ValueError(f"expected canonical {name} axes")
    spherical = _read(
        file, moving + "Position", axis + "C", Type="spherical", Units="degree, degree, metre"
    )
    az, el, radius = spherical.T
    if np.any(abs(el) > 90) or radius[0] <= 0 or not np.all(radius == radius[0]):
        raise ValueError("expected valid elevations at a single positive radius")
    a, e = np.deg2rad(az), np.deg2rad(el)
    directions = np.column_stack((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)))
    if np.any(cKDTree(directions).query(directions, k=2)[0][:, 1] <= 2 * _TOL):
        raise ValueError("duplicate or indistinguishable SOFA directions")
    return directions


def load_sofa_directivity(path: str | Path | BinaryIO, *, role: Role) -> SofaDirectivity:
    """Read a canonical FreeFieldDirectivityTF source or GeneralTF microphone.

    The caller confirms a common free-field reference at all bearings and
    a fixed device with local +X forward and +Z up. No spatial interpolation.
    """
    if role not in ("source", "receiver"):
        raise ValueError("role must be source or receiver")
    source = role == "source"
    with h5py.File(path, "r") as file:
        _attrs(
            file,
            Conventions="SOFA",
            Version="2.1",
            DataType="TF",
            RoomType="free field",
            SOFAConventions="FreeFieldDirectivityTF" if source else "GeneralTF",
            SOFAConventionsVersion="1.1" if source else "2.0",
        )
        if any(
            name in file
            for name in ("Data.Delay", "ReceiverView", "ReceiverUp", "EmitterView", "EmitterUp")
        ):
            raise ValueError("separate delays and additional device rotations are unsupported")
        directions = _positions(file, source)
        frequencies = _read(file, "N", "N", Units="hertz")
        if frequencies[0] <= 0 or np.any(np.diff(frequencies) <= 0):
            raise ValueError("expected strictly increasing positive frequencies")
        real = _read(file, "Data.Real", "MRN")
        imag = _read(file, "Data.Imag", "MRN")

    shape = (1, len(directions)) if source else (len(directions), 1)
    if real.shape[:2] != shape:
        raise ValueError("expected one transfer function per direction")
    responses = (real + 1j * imag).reshape(len(directions), -1)
    reference = responses[_row(directions, [1, 0, 0])]
    if np.any(reference == 0):
        raise ValueError("on-axis response is zero")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ratios = responses / reference
    if not np.isfinite(ratios).all():
        raise ValueError("nonfinite on-axis normalization")
    for values in (frequencies, directions, ratios):
        values.flags.writeable = False
    return SofaDirectivity(role, frequencies, directions, ratios)
