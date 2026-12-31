"""Resolve device-local acoustic points in the right-handed cabin frame."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from ..geometry import DeviceSpec
from ..solvers._arrays import xyz_rows


def _rotation(device: DeviceSpec) -> Rotation:
    if not isinstance(device, DeviceSpec):
        raise ValueError("expected a DeviceSpec")
    # Extrinsic XYZ on column vectors gives Rz(yaw) Ry(pitch) Rx(roll).
    return Rotation.from_euler("xyz", device.orientation_deg, degrees=True)


def device_positions(device: DeviceSpec, offsets_m: ArrayLike) -> NDArray[np.float64]:
    """Return ordered XYZ positions in meters for local [channel, 3] offsets.

    Roll, pitch and yaw rotate the offsets, then the cabin-frame device
    position translates them. The receiving solver checks air clearance.
    Device rotation does not supply an acoustic directivity pattern.
    """
    rotation = _rotation(device)
    offsets = xyz_rows(offsets_m, "offsets_m")
    with np.errstate(over="ignore", invalid="ignore"):
        positions = rotation.apply(offsets) + device.position_m
    if not np.isfinite(positions).all():
        raise ValueError("device positions must be finite in cabin coordinates")
    return positions


def device_axis(device: DeviceSpec) -> NDArray[np.float64]:
    """Return local +X as a cabin-frame unit vector, independent of translation."""
    return _rotation(device).apply([1.0, 0.0, 0.0])
