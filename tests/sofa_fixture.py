"""Minimal synthetic TF writer shared by file and solver tests."""

from pathlib import Path

import h5py
import numpy as np


def write_sofa(
    folder: Path, role: str, frequencies: np.ndarray, directions: np.ndarray, data: np.ndarray
) -> Path:
    source = role == "source"
    path = folder / f"{role}.sofa"
    data = data[None, :, :] if source else data[:, None, :]
    with h5py.File(path, "w") as f:
        f.attrs.update(
            Conventions=np.bytes_("SOFA"),
            Version="2.1",
            DataType="TF",
            RoomType="free field",
            SOFAConventions="FreeFieldDirectivityTF" if source else "GeneralTF",
            SOFAConventionsVersion="1.1" if source else "2.0",
        )
        for key, size in zip("ICEMRN", (1, 3, 1, *data.shape)):
            values = frequencies if key == "N" else np.zeros(size)
            f.create_dataset(key, data=values).make_scale(key)
        f["N"].attrs.update(LongName="frequency", Units=np.bytes_("hertz"))

        def field(name: str, dims: str, values: object) -> None:
            var = f.create_dataset(name, data=values, dtype="f8")
            for axis, dim in enumerate(dims):
                var.dims[axis].attach_scale(f[dim])
            if values is directions:
                var.attrs.update(Type="spherical", Units=np.bytes_("degree, degree, metre"))
            elif name.endswith(("Position", "View")):
                var.attrs.update(Type="cartesian", Units="metre")

        origin = [[0, 0, 0]]
        field("ListenerPosition", "IC", origin)
        field("EmitterPosition", "EC", origin)
        field("SourcePosition", "IC" if source else "MC", origin if source else directions)
        field("ReceiverPosition", "RC" if source else "IC", directions if source else origin)
        if source:
            for label in ("Source", "Listener"):
                field(label + "View", "IC", [[1, 0, 0]])
                field(label + "Up", "IC", [[0, 0, 1]])
        field("Data.Real", "MRN", data.real)
        field("Data.Imag", "MRN", data.imag)
    return path


def front_rings(points: np.ndarray) -> np.ndarray:
    """Encode rings around +X in ordinary SOFA azimuth, elevation and radius."""
    phi, elevation = np.deg2rad(points[:, :2]).T
    x = np.sin(elevation)
    y = np.cos(elevation) * np.sin(phi)
    z = np.cos(elevation) * np.cos(phi)
    return np.column_stack([np.rad2deg(np.arctan2(y, x)), np.rad2deg(np.arcsin(z)), points[:, 2]])


def ray_file(
    folder: Path,
    *,
    unity: bool = False,
    omit: int = 0,
    front: bool = False,
    pole_delay_s: float = 0.00025,
) -> Path:
    # Linear in elevation. The lower pole is silent, the upper one inverts,
    # delays and halves the pressure. All equatorial directions have unit gain.
    points = np.array(
        [(a, e, 1.0) for e in (-45, 0, 45) for a in range(0, 360, 45)]
        + [(0, -90, 1.0), (0, 90, 1.0)]
    )
    f = np.r_[125, np.arange(200.0, 7001), 8000, 16000]
    f = f[f != omit]
    z = points[:, 1, None] / 90
    data = 1 - abs(z) - 0.5 * np.maximum(z, 0) * np.exp(-2j * np.pi * f * pole_delay_s)
    if front:
        points = front_rings(points)
        data = (1 + z) / 2 * np.ones_like(f)
    if unity:
        data[:] = 1
    return write_sofa(folder, "source", f, points, data)
