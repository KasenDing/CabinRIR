"""Single-radius SOFA pressure ratios with optional interpolation on elevation rings."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..solvers._arrays import finite_numbers

Role = Literal["source", "receiver"]
RingAxis = Literal["x", "z"]
_TOL = 1e-8  # chord distance on a unit sphere
_ANGLE_TOL = 1e-12  # radians, for matching ring coordinates at roundoff


def _bracket(offsets: NDArray[np.float64], *, azimuth: bool) -> list[tuple[int, float]]:
    """Find the nearest signed offsets on either side and their linear weights."""
    exact = np.flatnonzero(abs(offsets) <= _ANGLE_TOL)
    if exact.size:
        return [(int(exact[0]), 1.0)]
    left, right = np.flatnonzero(offsets < 0), np.flatnonzero(offsets > 0)
    if not left.size or not right.size:
        raise ValueError("SOFA directions do not bracket the requested bearing")
    lo = int(left[offsets[left].argmax()])
    hi = int(right[offsets[right].argmin()])
    span = offsets[hi] - offsets[lo]
    if azimuth and span >= np.pi - _ANGLE_TOL:
        raise ValueError("SOFA azimuth gap must be less than 180 degrees")
    return [(lo, offsets[hi] / span), (hi, -offsets[lo] / span)]


def _weights(
    directions: NDArray[np.float64],
    bearing: ArrayLike,
    max_angle_deg: float | None = None,
    ring_axis: RingAxis = "z",
) -> list[tuple[int, float]]:
    """Use one exact sample or up to two neighbors on each bracketing ring."""
    vector = finite_numbers(bearing, "bearing_xyz")
    if vector.shape != (3,) or not np.isclose(np.linalg.norm(vector), 1, rtol=0, atol=_TOL):
        raise ValueError("bearing_xyz must be a local unit vector")
    matches = np.flatnonzero(np.linalg.norm(directions - vector, axis=1) <= _TOL)
    if matches.size == 1:
        return [(int(matches[0]), 1.0)]
    if matches.size or max_angle_deg is None:
        raise ValueError("expected exactly one measured direction at this bearing")

    vector = vector / np.linalg.norm(vector)
    if ring_axis == "x":
        # Front-pole rings use atan2(y, z) around +X and elevation asin(x).
        # Permute only the lookup coordinates. Distances and indices are unchanged.
        directions = directions[:, ::-1]
        vector = vector[::-1]
    az = np.arctan2(vector[1], vector[0])
    el = np.arctan2(vector[2], np.hypot(*vector[:2]))
    x, y, z = directions.T
    elevations = np.arctan2(z, np.hypot(x, y))
    limit = 2 * np.sin(np.deg2rad(max_angle_deg) / 2)
    weights = []
    for i, vertical in _bracket(elevations - el, azimuth=False):
        if abs(elevations[i]) >= np.pi / 2 - _ANGLE_TOL:
            # At a measured pole every azimuth denotes the same point.
            weights.append((i, vertical))
            continue
        ring = np.flatnonzero(abs(elevations - elevations[i]) <= _ANGLE_TOL)
        offsets = (np.arctan2(y[ring], x[ring]) - az + np.pi) % (2 * np.pi) - np.pi
        for j, horizontal in _bracket(offsets, azimuth=True):
            weights.append((int(ring[j]), vertical * horizontal))
    # Check the great-circle distance to every contributing sample via its chord.
    if any(np.linalg.norm(directions[k] - vector) > limit + 1e-14 for k, _ in weights):
        raise ValueError(f"SOFA interpolation exceeds max_angle_deg={max_angle_deg}")
    return weights


@dataclass(frozen=True)
class SofaPhaseCenter:
    """Offset from the pattern origin in local meters and measurement sound speed in m/s."""

    offset_m: tuple[float, float, float]
    c0: float = 343.0

    def __post_init__(self) -> None:
        offset = finite_numbers(self.offset_m, "offset_m")
        speed = finite_numbers(self.c0, "c0")
        if offset.shape != (3,):
            raise ValueError("offset_m must be one local XYZ triple")
        if speed.ndim or speed <= 0:
            raise ValueError("measurement c0 must be a positive scalar")
        object.__setattr__(self, "offset_m", tuple(offset.tolist()))
        object.__setattr__(self, "c0", float(speed))


@dataclass(frozen=True, eq=False)
class SofaDirectivity:
    """Complex pressure ratios relative to local +X at the measured frequencies."""

    role: Role
    frequencies_hz: NDArray[np.float64]
    directions_xyz: NDArray[np.float64]
    _ratios: NDArray[np.complex128]
    max_angle_deg: float | None = None
    phase_center: SofaPhaseCenter | None = None
    ring_axis: RingAxis = "z"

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
        if self.max_angle_deg is not None:
            angle = finite_numbers(self.max_angle_deg, "max_angle_deg")
            if angle.ndim or not 0 < angle < 90:
                raise ValueError("max_angle_deg must be a scalar strictly between 0 and 90")
            object.__setattr__(self, "max_angle_deg", float(angle))
        if not isinstance(self.ring_axis, str) or self.ring_axis not in ("x", "z"):
            raise ValueError("ring_axis must be x or z")
        if self.ring_axis == "x" and self.max_angle_deg is None:
            raise ValueError("front-pole interpolation requires max_angle_deg")
        if self.phase_center is not None:
            if not isinstance(self.phase_center, SofaPhaseCenter):
                raise ValueError("phase_center must be a SofaPhaseCenter")
            if self.max_angle_deg is None:
                raise ValueError("phase_center requires max_angle_deg for interpolation")
        points = finite_numbers(xyz, "directions_xyz")
        if not np.allclose(np.linalg.norm(points, axis=1), 1, rtol=0, atol=_TOL):
            raise ValueError("expected SOFA unit directions")
        if np.any(cKDTree(points).query(points, k=2)[0][:, 1] <= 2 * _TOL):
            raise ValueError("duplicate or indistinguishable SOFA directions")

    def _lookup(
        self, bearing_xyz: ArrayLike, frequencies_hz: ArrayLike
    ) -> tuple[list[tuple[int, float]], NDArray[np.float64], NDArray[np.intp]]:
        """Share angular support and exact frequency checks between both lookups."""
        weights = _weights(self.directions_xyz, bearing_xyz, self.max_angle_deg, self.ring_axis)
        f = finite_numbers(frequencies_hz, "frequencies_hz")
        if f.ndim != 1 or f.size == 0:
            raise ValueError("frequencies_hz must be a nonempty vector")
        indices = np.searchsorted(self.frequencies_hz, f)
        absent = self.frequencies_hz[indices.clip(max=self.frequencies_hz.size - 1)] != f
        if np.any(absent):
            missing = f[absent][0]
            raise ValueError(f"requested frequency is absent from the SOFA file ({missing} Hz)")
        return weights, f, indices

    def interpolated_magnitude(
        self, bearing_xyz: ArrayLike, frequencies_hz: ArrayLike
    ) -> NDArray[np.float64]:
        """Average pressure magnitudes for ray launch, discarding phase before interpolation."""
        weights, _, indices = self._lookup(bearing_xyz, frequencies_hz)
        terms = [w * abs(self._ratios[i, indices]) for i, w in weights]
        return np.sum(terms, axis=0)

    def gain(self, bearing_xyz: ArrayLike, frequencies_hz: ArrayLike) -> NDArray[np.complex128]:
        """Use a measured bearing if available. Frequencies must always match exactly."""
        weights, f, indices = self._lookup(bearing_xyz, frequencies_hz)
        if len(weights) == 1:
            return self._ratios[weights[0][0], indices]
        terms = np.stack([w * self._ratios[i, indices] for i, w in weights])
        if self.phase_center is None:
            return np.sum(terms, axis=0)

        # Both bearings point away from the local origin. Remove each sample's
        # plane-wave advance and restore the advance at the requested direction.
        query = np.asarray(bearing_xyz, dtype=float)
        query = query / np.linalg.norm(query)
        delta = query - self.directions_xyz[[i for i, _ in weights]]
        try:
            with np.errstate(over="raise", invalid="raise"):
                advance = (delta @ self.phase_center.offset_m) / self.phase_center.c0
                return np.sum(terms * np.exp(2j * np.pi * advance[:, None] * f), axis=0)
        except FloatingPointError as exc:
            raise ValueError("nonfinite SOFA phase center calculation") from exc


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
    return np.column_stack((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)))


def load_sofa_directivity(
    path: str | Path | BinaryIO,
    *,
    role: Role,
    max_angle_deg: float | None = None,
    phase_center: SofaPhaseCenter | None = None,
    ring_axis: RingAxis = "z",
) -> SofaDirectivity:
    """Read a canonical FreeFieldDirectivityTF source or GeneralTF microphone.

    The caller confirms a common free-field reference at all bearings and
    a fixed device with local +X forward and +Z up. Supply max_angle_deg to
    interpolate complex ratios within this angular distance. Use ring_axis="x"
    for front-pole measurements or the default "z" for horizontal rings.
    A known phase_center aligns only the interpolation, without moving the device.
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
    # Never synthesize the normalization reference, even with interpolation enabled.
    [(front, _)] = _weights(directions, [1, 0, 0])
    reference = responses[front]
    if np.any(reference == 0):
        raise ValueError("on-axis response is zero")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ratios = responses / reference
    if not np.isfinite(ratios).all():
        raise ValueError("nonfinite on-axis normalization")
    for values in (frequencies, directions, ratios):
        values.flags.writeable = False
    return SofaDirectivity(
        role, frequencies, directions, ratios, max_angle_deg, phase_center, ring_axis
    )
