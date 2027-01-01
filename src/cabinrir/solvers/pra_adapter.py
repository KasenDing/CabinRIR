"""Forward CPU ray tracing with first-order or SOFA source directivity."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from sys import float_info
from threading import Lock
from typing import Literal, cast

import numpy as np
import pyroomacoustics as pra
import trimesh
from numpy.typing import ArrayLike, NDArray
from pyroomacoustics.directivities import CardioidFamily, DirectionVector

from ..geometry import DeviceSpec
from ..materials import Air, MaterialProfile
from ..rendering import _early_signal as signal
from ..rendering._patterns import (
    PatternFiles,
    PhaseCenters,
    RingAxes,
    load_patterns,
    pattern_metadata,
)
from ..surfaces import SURFACE_TAGS
from ._arrays import finite_numbers, xyz_rows
from ._directivity import FirstOrderDirectivity, pattern_weights
from ._sofa_rays import RayLaunch
from .energy_bands import octave_centers, resolve_profile_bands
from .rir_tensor import RIRTensor

_PRA_LOCK = Lock()
_SETTINGS = {
    "num_threads": 1,
    "rir_hpf_enable": False,
    "frac_delay_length": 81,
    "sinc_lut_granularity": 20,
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
            values = finite_numbers(row[key], f"{tag}.{key}")
            if key == "scattering" and values.ndim == 0:
                values = np.full(n_bands, values.item())
            if values.shape != (n_bands,) or not np.all((lower <= values) & (values <= 1)):
                raise ValueError(f"{tag}.{key} requires {n_bands} values in [{lower}, 1]")
            bands[key] = values.tolist()
        result[tag] = bands
    return result


def _source_patterns(
    sources: NDArray[np.float64],
    orientations_deg: ArrayLike | None,
    alpha: Sequence[float | None] | None,
    sofa: PatternFiles | None,
    max_angle_deg: float | None,
    phase_centers: PhaseCenters | None,
    ring_axes: RingAxes | None,
    rate: int,
    n_rays: int,
    interpolate_magnitude: bool,
) -> tuple[list[CardioidFamily | RayLaunch | None], dict[str, object]]:
    """Resolve the physical axes once for every scattering pass."""
    patterns, ids = load_patterns(
        sofa, alpha, len(sources), "source", max_angle_deg, phase_centers, ring_axes
    )
    if max_angle_deg is not None and not any(ids):
        raise ValueError("sofa_max_angle_deg requires at least one SOFA file")
    if orientations_deg is None:
        if any(ids):
            raise ValueError("source_sofa requires source_orientations_deg")
        if alpha is not None:
            raise ValueError("source_alpha requires source_orientations_deg")
        return [None] * len(sources), {}

    angles = finite_numbers(orientations_deg, "source_orientations_deg")
    if angles.shape != sources.shape:
        raise ValueError("source_orientations_deg requires one roll, pitch, yaw row per source")
    poses = angles.tolist()
    metadata: dict[str, object] = {
        "source_orientations_deg": poses,
        "directivity": "omnidirectional",
    }
    devices = [
        DeviceSpec(position_m=tuple(point), orientation_deg=tuple(pose))
        for point, pose in zip(sources.tolist(), poses, strict=True)
    ]
    gains: list[CardioidFamily | RayLaunch | None] = []
    if any(ids):
        metadata.update(
            directivity="sofa_local_+X",
            source_sofa_sha256=ids,
            time_origin="digital_drive_start",
            latency_samples=round(signal.LATENCY_S * rate),
            design_band_hz=list(signal.DESIGN_BAND_HZ),
            passband_hz=list(signal.passband_hz(signal.DESIGN_BAND_HZ)),
            **pattern_metadata(patterns, max_angle_deg),
        )
        for i, device in enumerate(devices):
            try:
                gains.append(
                    RayLaunch(
                        device,
                        patterns[i],
                        rate,
                        n_rays,
                        interpolate_magnitude=interpolate_magnitude,
                    )
                )
            except ValueError as exc:
                raise ValueError(f"source {i}: {exc}") from exc
        return gains, metadata

    # With no file digests, load_patterns returned only ideal or omni sources.
    weights = pattern_weights(cast(list[FirstOrderDirectivity | None], patterns))
    if weights is not None:
        metadata.update(directivity="first_order_local_+X", source_alpha=weights.tolist())

    for i, device in enumerate(devices):
        if weights is None or weights[i] == 1:
            gains.append(None)
        else:
            # Roll leaves local +X fixed. Positive pitch turns it toward -Z.
            _, pitch, yaw = device.orientation_deg
            axis = DirectionVector(azimuth=yaw, colatitude=90 + pitch)
            gains.append(CardioidFamily(axis, p=float(weights[i])))
    return gains, metadata


def _scattering_groups(
    tags: Sequence[str], table: Mapping[str, Mapping[str, list[float]]]
) -> list[list[int]]:
    """Octaves can share ray directions only when every exposed surface agrees."""
    rows = [table[tag]["scattering"] for tag in sorted(set(tags))]
    groups: dict[tuple[float, ...], list[int]] = {}
    for band, signature in enumerate(zip(*rows, strict=True)):
        groups.setdefault(signature, []).append(band)
    return list(groups.values())


def _copy_octaves(target: pra.Room, source: pra.Room, bands: list[int]) -> None:
    """Replace energy rows before PRA synthesizes pressure. Histogram tails can differ."""
    for mic, other in zip(target.rt_histograms, source.rt_histograms, strict=True):
        for directions, incoming in zip(mic, other, strict=True):
            # Each omnidirectional receiver has one bin per source, regardless of launch pattern.
            (current,), (values,) = directions, incoming
            length = values.shape[1]
            if length > current.shape[1]:
                current = np.pad(current, ((0, 0), (0, length - current.shape[1])))
                directions[0] = current
            current[bands, :length] = values[bands]
            current[bands, length:] = 0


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
    source_normalization: Literal["pra", "green"] = "pra",
    source_orientations_deg: ArrayLike | None = None,
    source_alpha: Sequence[float | None] | None = None,
    source_sofa: PatternFiles | None = None,
    sofa_max_angle_deg: float | None = None,
    source_phase_centers: PhaseCenters | None = None,
    source_ring_axes: RingAxes | None = None,
    path_duration_s: float = signal.OUTPUT_S,
    sofa_ray_interpolation: Literal["pressure", "magnitude"] = "pressure",
) -> RIRTensor:
    """Trace from source to receiver using inward triangles and native octave energy bands.

    Positions and vertices are rows of XYZ coordinates in meters. Supply a material
    profile or a complete energy table from 125 Hz to 8 kHz (16 kHz at a 48 kHz rate).
    Each distinct combination of octave scattering fractions takes one ray pass.
    Default "pra" retains 1/r spreading. Select "green" to scale the entire
    pressure response by 1/(4π), matching the early direct-path convention.
    For directional sources supply roll, pitch, yaw rows in degrees and one
    alpha per source (0 dipole, 0.5 cardioid, 1 or None omni). The local +X
    pattern weights direct pressure and its square weights ray energy.
    Supplying a SOFA file on any source selects the 400–6000 Hz response
    with 15 ms of common filter latency for the entire physical array.
    Use "x" in source_ring_axes for front-pole rings (default "z").
    With sofa_max_angle_deg, choose sofa_ray_interpolation="magnitude" to
    interpolate pressure magnitudes before squaring for reflected rays only.
    Direct paths always retain complex pressure.
    For longer direct filters, extend path_duration_s from 0.08 and
    provide enough duration_s to capture the full direct response.
    See docs/specs/cpu_ray_tracing.md for timing, random state and limitations.
    """
    if not isinstance(source_normalization, str) or source_normalization not in ("pra", "green"):
        raise ValueError("source_normalization must be 'pra' or 'green'")
    if not isinstance(sofa_ray_interpolation, str) or sofa_ray_interpolation not in (
        "pressure",
        "magnitude",
    ):
        raise ValueError("sofa_ray_interpolation must be 'pressure' or 'magnitude'")
    interpolate_magnitude = sofa_ray_interpolation == "magnitude"
    if interpolate_magnitude and sofa_max_angle_deg is None:
        raise ValueError("magnitude interpolation requires sofa_max_angle_deg")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    centers = octave_centers(sample_rate_hz)
    direct_samples = signal.path_samples(path_duration_s, sample_rate_hz)
    if type(n_rays) is not int or n_rays <= 0:
        raise ValueError("n_rays must be a positive integer")
    for name, value in (
        ("duration_s", duration_s),
        ("c0", c0),
        ("receiver_radius_m", receiver_radius_m),
    ):
        if type(value) not in (float, int) or not 0 < value <= float_info.max:
            raise ValueError(f"{name} must be positive and finite")

    xyz = xyz_rows(vertices, "vertices")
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
    sources = xyz_rows(source_positions, "source_positions")
    receivers = xyz_rows(receiver_positions, "receiver_positions")
    patterns, directivity = _source_patterns(
        sources,
        source_orientations_deg,
        source_alpha,
        source_sofa,
        sofa_max_angle_deg,
        source_phase_centers,
        source_ring_axes,
        sample_rate_hz,
        n_rays,
        interpolate_magnitude,
    )
    distances = np.linalg.norm(sources[:, None, :] - receivers[None, :, :], axis=2)
    if np.any(distances <= receiver_radius_m):
        raise ValueError("sources must lie outside every receiver sphere")
    arrivals = distances * sample_rate_hz / c0
    samples = round(duration_s * sample_rate_hz)
    if "source_sofa_sha256" in directivity:
        if samples < direct_samples:
            raise ValueError(
                f"duration_s must cover path_duration_s ({1000 * direct_samples / sample_rate_hz:g} ms)"
            )
        if path_duration_s != signal.OUTPUT_S:
            directivity["path_duration_s"] = path_duration_s
    elif path_duration_s != signal.OUTPUT_S:
        raise ValueError("extended path_duration_s requires a SOFA source for ray tracing")
    if duration_s < _HIST_BIN_S or samples <= np.ceil(arrivals.max()):
        raise ValueError("duration_s must cover a histogram bin and all direct arrivals")

    options = {
        "n_rays": n_rays,
        "receiver_radius": receiver_radius_m,
        "time_thres": duration_s,
        "hist_bin_size": _HIST_BIN_S,
        "energy_thres": 1e-7,
    }
    groups = _scattering_groups(tags, table)

    def make_room(band: int) -> pra.Room:
        # The engine chooses one outgoing direction from the wall's mean scattering.
        # Use this group's fraction at every octave, keeping the full absorption table.
        # PRA expects outward normals. Reverse the corners, preserving face/tag order.
        walls = [
            pra.Wall(
                triangle[::-1].T,
                absorption=table[tag]["absorption"],
                scattering=[table[tag]["scattering"][band]] * len(centers),
                name=f"{tag}_{i}",
            )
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
        # libroom represents image sources in float32. Match this precision at
        # both endpoints so exchanging them preserves the direct-path distance.
        for source, pattern in zip(sources.astype(np.float32), patterns, strict=True):
            # add_source accepts just the built-in directivity classes.
            room.add(pra.SoundSource(source, directivity=pattern))
        room.add_microphone_array(receivers.astype(np.float32).T)
        return room

    with _seeded_engine(seed):
        room = make_room(0)
        # Check one receiver at a time to bound the temporary point/face arrays.
        for receiver in receivers.astype(np.float32):
            _, gap, _ = trimesh.proximity.closest_point_naive(mesh, receiver[None, :])
            if gap[0] < receiver_radius_m:
                raise ValueError("receiver sphere intersects a cabin surface")
        if len(groups) > 1:
            # Reproduce each flat-scattering control, including the RNG draws in
            # is_inside. Leave the image method until after the last reseed.
            room.ray_tracing()
            for bands in groups[1:]:
                pra.seed(seed)
                other = make_room(bands[0])
                other.ray_tracing()
                _copy_octaves(room, other, bands)
        # One line of sight and one stochastic pressure synthesis for the combined energy.
        room.compute_rir()

    # Remove the common fractional-delay latency. Suppress acausal filter
    # pre-ringing before the first possible sample, including on occluded paths.
    delay = _SETTINGS["frac_delay_length"] // 2
    rirs = np.zeros((*distances.shape, samples), dtype=np.float32)
    for i, j in np.ndindex(distances.shape):
        channel = room.rir[j][i][delay : delay + samples]
        start = int(arrivals[i, j])
        rirs[i, j, start : len(channel)] = channel[start:]
        launch = patterns[i]
        if isinstance(launch, RayLaunch):
            receiver = DeviceSpec(
                position_m=tuple(receivers[j].tolist()), orientation_deg=(0, 0, 0)
            )
            try:
                rirs[i, j] = launch.render(
                    rirs[i, j], receiver, bool(room.visibility[i][j].any()), c0, path_duration_s
                )
            except ValueError as exc:
                raise ValueError(f"source {i}, receiver {j}: {exc}") from exc

    # Keep the direct-to-reverberant ratio and interchannel levels intact.
    if source_normalization == "green":
        rirs *= 1 / (4 * np.pi)

    tracing: dict[str, object] = {
        **options,
        **_SETTINGS,
        "max_order": 0,
        "removed_delay_samples": delay,
    }
    if "source_sofa_sha256" in directivity:
        tracing["source_energy"] = (
            "squared_interpolated_magnitude_at_octave_centers"
            if interpolate_magnitude
            else "squared_pressure_ratio_at_octave_centers"
        )
    if len(groups) > 1:
        tracing["scattering_groups_hz"] = [[centers[b] for b in group] for group in groups]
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
            **directivity,
            "direction": "forward",
            "source_normalization": source_normalization,
            "solver_version": f"pyroomacoustics {pra.__version__}",
            "seed": seed,
            "c0": c0,
            "crossover_hz": None,
            "ray_tracing": tracing,
        },
    )
