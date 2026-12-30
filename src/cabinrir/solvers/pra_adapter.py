"""Forward, omnidirectional CPU ray tracing. Requires the optional solvers-cpu extra."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from sys import float_info
from threading import Lock

import numpy as np
import pyroomacoustics as pra
import trimesh
from numpy.typing import ArrayLike, NDArray

from ..materials import Air, MaterialProfile
from ..surfaces import SURFACE_TAGS
from .energy_bands import octave_centers, resolve_profile_bands
from .rir_tensor import RIRTensor

_PRA_LOCK = Lock()
_SETTINGS = {
    "num_threads": 1,
    "rir_hpf_enable": False,
    "frac_delay_length": 81,
    "octave_bands_base_freq": 125.0,
    "octave_bands_n_fft": 512,
}
_HIST_BIN_S = 0.002


@contextmanager
def _seeded_engine(seed: int) -> Iterator[None]:
    # PRA seeds both its global Generator and the C++ worker streams.
    with _PRA_LOCK:
        previous = {key: pra.constants.get(key) for key in _SETTINGS}
        try:
            for key, value in _SETTINGS.items():
                pra.constants.set(key, value)
            pra.seed(seed)
            yield
        finally:
            for key, value in previous.items():
                pra.constants.set(key, value)


def _numbers(data: ArrayLike, name: str) -> NDArray[np.float64]:
    values = np.asarray(data)
    # Mixed Python lists silently promote booleans to 0 or 1.
    if not isinstance(data, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(data, dtype=object).flat
    ):
        raise ValueError(f"{name} must contain numbers, not booleans")
    if np.ma.isMaskedArray(data) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return values.astype(np.float64, copy=False)


def _xyz(data: ArrayLike, name: str) -> NDArray[np.float64]:
    points = _numbers(data, name)
    if points.ndim != 2 or points.shape[1] != 3 or not points.size:
        raise ValueError(f"{name} must be a nonempty array of XYZ triples in meters")
    return points


def _mesh(xyz: NDArray[np.float64], faces: ArrayLike) -> trimesh.Trimesh:
    indices = np.asarray(faces)
    if (
        indices.ndim != 2
        or indices.shape[1] != 3
        or len(indices) < 4
        or indices.dtype.kind not in "iu"
        or np.ma.isMaskedArray(faces)
        or (
            not isinstance(faces, np.ndarray)
            and any(
                isinstance(index, (bool, np.bool_))
                for index in np.asarray(faces, dtype=object).flat
            )
        )
        or indices.min() < 0
        or indices.max() >= len(xyz)
    ):
        raise ValueError("faces must be triangles with valid integer vertex indices")
    # Check at the precision used by libroom, without welding or repairing the input.
    mesh = trimesh.Trimesh(xyz.astype(np.float32), indices, process=False)
    if not np.isfinite(mesh.vertices).all() or not mesh.nondegenerate_faces().all():
        raise ValueError("vertices must define nondegenerate triangles at float32 precision")
    if not mesh.is_watertight or mesh.body_count != 1 or mesh.euler_number != 2:
        raise ValueError("expected one closed manifold cabin mesh")
    if not mesh.is_winding_consistent or mesh.volume >= 0:
        raise ValueError("faces must be consistently wound inward")
    return mesh


def _materials(
    tags: Sequence[str],
    table: Mapping[str, Mapping[str, ArrayLike]],
    n_bands: int,
) -> dict[str, dict[str, list[float]]]:
    if not isinstance(table, Mapping) or not set(tags) <= table.keys():
        raise ValueError("materials must cover every face tag")
    result = {}
    for tag, row in table.items():
        if (
            tag not in SURFACE_TAGS
            or not isinstance(row, Mapping)
            or set(row) != {"absorption", "scattering"}
        ):
            raise ValueError(f"expected absorption and scattering for a known surface tag: {tag}")
        bands = {}
        for key, lower in (("absorption", 0.0), ("scattering", 0.1)):
            values = _numbers(row[key], f"{tag}.{key}")
            if key == "scattering" and values.ndim == 0:
                values = np.full(n_bands, values.item())
            if values.shape != (n_bands,) or not np.all((lower <= values) & (values <= 1)):
                raise ValueError(f"{tag}.{key} requires {n_bands} values in [{lower}, 1]")
            bands[key] = values.tolist()
        result[tag] = bands
    return result


def simulate_rir(
    vertices: ArrayLike,
    faces: ArrayLike,
    tags: Sequence[str],
    materials: MaterialProfile | Mapping[str, Mapping[str, ArrayLike]],
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    *,
    seed: int,
    sample_rate_hz: int = 16000,
    c0: float = 343.0,
    n_rays: int = 2048,
    duration_s: float = 0.12,
    receiver_radius_m: float = 0.08,
) -> RIRTensor:
    """Trace from source to receiver using inward triangles and native octave energy bands.

    Positions and vertices are rows of XYZ coordinates in meters. Supply a material
    profile or a complete energy table from 125 Hz to 8 kHz (16 kHz at a 48 kHz rate).
    See docs/specs/cpu_ray_tracing.md for timing, random state and limitations.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    centers = octave_centers(sample_rate_hz)
    if type(n_rays) is not int or n_rays <= 0:
        raise ValueError("n_rays must be a positive integer")
    for name, value in (
        ("duration_s", duration_s),
        ("c0", c0),
        ("receiver_radius_m", receiver_radius_m),
    ):
        if type(value) not in (float, int) or not 0 < value <= float_info.max:
            raise ValueError(f"{name} must be positive and finite")

    xyz = _xyz(vertices, "vertices")
    mesh = _mesh(xyz, faces)
    if np.shape(tags) != (len(mesh.faces),) or not all(
        isinstance(t, str) and t in SURFACE_TAGS for t in tags
    ):
        raise ValueError("expected one known surface tag per triangle")
    material_spec: dict[str, object] = {"center_frequencies_hz": centers}
    if isinstance(materials, MaterialProfile):
        air = Air(c0=c0)
        table = resolve_profile_bands(materials, tags, sample_rate_hz, air=air)
        material_spec.update(
            profile=materials.to_dict(), air=asdict(air), evaluation="normal_incidence_at_centers"
        )
    else:
        table = _materials(tags, materials, len(centers))
    material_spec["surfaces"] = table
    sources = _xyz(source_positions, "source_positions")
    receivers = _xyz(receiver_positions, "receiver_positions")
    distances = np.linalg.norm(sources[:, None, :] - receivers[None, :, :], axis=2)
    if np.any(distances <= receiver_radius_m):
        raise ValueError("sources must lie outside every receiver sphere")
    arrivals = distances * sample_rate_hz / c0
    samples = round(duration_s * sample_rate_hz)
    if duration_s < _HIST_BIN_S or samples <= np.ceil(arrivals.max()):
        raise ValueError("duration_s must cover a histogram bin and all direct arrivals")

    options = {
        "n_rays": n_rays,
        "receiver_radius": receiver_radius_m,
        "time_thres": duration_s,
        "hist_bin_size": _HIST_BIN_S,
        "energy_thres": 1e-7,
    }
    with _seeded_engine(seed):
        # PRA expects outward normals. Reverse the corners, preserving face/tag order.
        walls = [
            pra.Wall(triangle[::-1].T, **table[tag], name=f"{tag}_{i}")
            for i, (triangle, tag) in enumerate(zip(mesh.triangles, tags, strict=True))
        ]
        # Only line of sight uses the image method. Coplanar triangles must not
        # create duplicate image sources for a single reflecting plane.
        room = pra.Room(walls, fs=sample_rate_hz, max_order=0)
        room.set_sound_speed(c0)
        room.set_ray_tracing(**options)
        for point in np.vstack((sources, receivers)).astype(np.float32):
            if not room.is_inside(point, include_borders=False):
                raise ValueError("source and receiver positions must lie strictly inside the cabin")
        # Check one receiver at a time to bound the temporary point/face arrays.
        for receiver in receivers.astype(np.float32):
            _, gap, _ = trimesh.proximity.closest_point_naive(mesh, receiver[None, :])
            if gap[0] < receiver_radius_m:
                raise ValueError("receiver sphere intersects a cabin surface")
        # libroom represents image sources in float32. Match this precision at
        # both endpoints so exchanging them preserves the direct-path distance.
        for source in sources.astype(np.float32):
            room.add_source(source)
        room.add_microphone_array(receivers.astype(np.float32).T)
        room.compute_rir()

    # Remove the common fractional-delay latency. Suppress acausal filter
    # pre-ringing before the first possible sample, including on occluded paths.
    delay = _SETTINGS["frac_delay_length"] // 2
    rirs = np.zeros((*distances.shape, samples), dtype=np.float32)
    for i, j in np.ndindex(distances.shape):
        channel = room.rir[j][i][delay : delay + samples]
        start = int(arrivals[i, j])
        rirs[i, j, start : len(channel)] = channel[start:]

    return RIRTensor(
        rirs,
        sample_rate_hz,
        {
            "cabin_spec": {
                "vertices": xyz.tolist(),
                "faces": mesh.faces.tolist(),
                "tags": list(tags),
            },
            "material_spec": material_spec,
            "source_positions": sources.tolist(),
            "receiver_positions": receivers.tolist(),
            "direction": "forward",
            "solver_version": f"pyroomacoustics {pra.__version__}",
            "seed": seed,
            "c0": c0,
            "crossover_hz": None,
            "ray_tracing": {**options, **_SETTINGS, "max_order": 0, "removed_delay_samples": delay},
        },
    )
