"""Deterministic omnidirectional image-source reference for the measured comparisons."""

from numbers import Real

import numpy as np
import pyroomacoustics as pra

from cabinrir.solvers._arrays import finite_numbers, xyz_rows

_RATE = 16000


def _paths(
    lengths: np.ndarray,
    sources: np.ndarray,
    microphones: np.ndarray,
    c0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return direct image indices, ranges [source, image, mic] in m and image gains."""
    lengths = finite_numbers(lengths, "lengths")
    if lengths.shape != (3,) or not np.all((0 < lengths) & (lengths <= np.finfo(np.float32).max)):
        raise ValueError("expected three positive box lengths in meters")
    if isinstance(c0, bool) or not isinstance(c0, Real) or not 0 < c0 < np.inf:
        raise ValueError("c0 must be finite and positive in m/s")
    sources = xyz_rows(sources, "sources")
    microphones = xyz_rows(microphones, "microphones")
    shift = np.array([0.0, lengths[1] / 2, 0.0])
    # Reject points that round onto a wall or each other in the engine.
    with np.errstate(over="ignore"):
        points = (np.vstack((sources, microphones)) + shift).astype(np.float32)
    if not np.all((points > 0) & (points < lengths.astype(np.float32))):
        raise ValueError("points must lie strictly inside the box at float32 precision")
    src, mic = np.split(points, [len(sources)])
    if np.any(np.all(src[:, None] == mic, axis=-1)):
        raise ValueError("coincident source and microphone")

    # Illustrative absorption 0.3 and scattering 0.2 leave 0.56 specular energy.
    # PRA's damping already includes its square root for each reflection.
    room = pra.ShoeBox(
        lengths,
        fs=_RATE,
        max_order=2,
        materials=pra.Material(energy_absorption=0.44),
        air_absorption=False,
        ray_tracing=False,
        use_rand_ism=False,
    )
    room.set_sound_speed(float(c0))
    for position in src:
        room.add_source(position)
    room.add_microphone_array(mic.T)
    room.image_source_model()

    first = np.empty(len(src), dtype=int)
    distances = np.empty((len(src), 25, len(mic)))
    gains = np.empty((len(src), 25))
    for i, source in enumerate(room.sources):
        if (
            not np.array_equal(np.bincount(source.orders), [1, 6, 18])
            or not room.visibility[i].all()
        ):
            raise ValueError("expected all 25 shoebox images at every microphone")
        first[i] = np.flatnonzero(source.orders == 0)[0]
        if not np.array_equal(source.images[:, first[i]], src[i]):
            raise ValueError("unexpected direct image position")
        images = source.images.T.astype(np.float64) - shift
        # Preserve the original direct geometry exactly across all baselines.
        images[first[i]] = sources[i]
        distances[i] = np.linalg.norm(images[:, None] - microphones, axis=-1)
        gains[i] = source.damping[0]
    return first, distances, gains


def _pressure(
    distances: np.ndarray, gains: np.ndarray, frequencies: np.ndarray, c0: float
) -> np.ndarray:
    r = distances[..., None]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return gains[..., None] * np.exp(-2j * np.pi * frequencies * (r / c0)) / (4 * np.pi * r)


def steering(
    lengths: np.ndarray,
    sources: np.ndarray,
    microphones: np.ndarray,
    frequencies: np.ndarray,
    c0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return direct and total pressure through order two, indexed by source, mic and Hz.

    Lengths and points use meters. The cabin origin is at the front floor center.
    PRA supplies the images and pressure gains. Evaluate propagation analytically
    to retain the phase of each path without fractional-delay filters.
    """
    frequencies = finite_numbers(frequencies, "frequencies")
    if (
        frequencies.ndim != 1
        or not frequencies.size
        or np.any((frequencies < 0) | (frequencies > _RATE / 2))
    ):
        raise ValueError("expected a nonempty frequency vector from 0 to 8000 Hz")
    first, distances, gains = _paths(lengths, sources, microphones, c0)
    direct = np.empty((len(first), distances.shape[2], len(frequencies)), dtype=np.complex128)
    total = np.empty_like(direct)
    for i, index in enumerate(first):
        paths = _pressure(distances[i], gains[i, :, None], frequencies, c0)
        direct[i] = paths[index]
        total[i] = paths.sum(axis=0)
    if not np.isfinite(total).all():
        raise ValueError("nonfinite pressure in shoebox reference")
    return direct, total


def impulses(
    lengths: np.ndarray, sources: np.ndarray, microphones: np.ndarray, c0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return direct and total forward impulses through order two [source, mic, sample].

    Both 80 ms records use the cabin model's 16 kHz clock and 15 ms filter latency.
    """
    from cabinrir.rendering import _early_signal as signal

    first, distances, gains = _paths(lengths, sources, microphones, c0)
    frequencies = signal.frequencies_hz()
    direct = np.empty((len(first), distances.shape[2], round(_RATE * signal.OUTPUT_S)))
    total = np.empty_like(direct)
    for i, j in np.ndindex(direct.shape[:2]):
        ranges = distances[i, :, j]
        paths = _pressure(ranges, gains[i], frequencies, c0)
        weights = np.stack(
            [
                signal.synthesize(path, r / c0, r, _RATE)
                for path, r in zip(paths, ranges, strict=True)
            ]
        )
        direct[i, j] = weights[first[i]]
        total[i, j] = weights.sum(axis=0)
    return direct, total
