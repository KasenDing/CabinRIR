"""Local plane-wave pressure reflection errors before scattering."""

from heapq import heappop, heappush

import numpy as np
from numpy.typing import NDArray

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def covering_radius(x: ComplexArray, y: ComplexArray, z: ComplexArray) -> RealArray:
    """Smallest disk containing three pressure reflections at each frequency."""
    a, b, c = np.sort([np.abs(x - y), np.abs(y - z), np.abs(z - x)], axis=0)
    # For largest angle C >= 90 degrees, the longest side is a diameter.
    # Otherwise the radius is c / (2 sin C), with 60 <= C < 90 degrees.
    # Scale before squaring, including when all three coincide. Factoring
    # b² - c² avoids subtracting two nearly equal squares.
    scale = np.where(c > 0, c, 1.0)
    a, b = a / scale, b / scale
    numerator = a * a - (1 - b) * (1 + b)
    denominator = 2 * a * b
    cosine = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(c),
        where=(numerator > 0) & (denominator > 0),
    )
    return 0.5 * c / np.sqrt(1 - cosine**2)


def oblique_radius(
    x: ComplexArray, y: ComplexArray, z: ComplexArray
) -> tuple[RealArray, RealArray]:
    """Check the interior three-point extremum for normalized admittances.

    The caller also checks normal incidence and all three pairwise maxima.
    Zero radius marks frequencies without an interior candidate.
    """
    # Compute the circle power P = |center|² - radius² using scaled edge
    # differences. Start at the smallest admittance: subtracting the largest
    # from both smaller points can erase the separation between them.
    points = np.stack((x, y, z))
    order = np.argsort(np.abs(points), axis=0)
    a, b, c = np.take_along_axis(points, order, axis=0)
    scale = np.abs(c)
    v, w = (b - a) / scale, (c - a) / scale
    a = a / scale
    area = (v.conj() * w).imag
    offset = np.abs(v) ** 2 * (a.conj() * w).imag + np.abs(w) ** 2 * (v.conj() * a).imag
    # Under r = (u - y)/(u + y) the circumradius is stationary only at
    # u² = P in the original scale. Collinear triples need no extra test.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        power = np.abs(a) ** 2 + offset / area
        u = scale * np.sqrt(power)
    interior = (area != 0) & (u > 0) & (u < 1)
    u = np.where(interior, u, 1.0)
    # Score the actual reflections: an obtuse triangle uses its diameter
    # instead of the circumcircle, and even a rounded u gives a valid bound.
    radius = covering_radius((u - x) / (u + x), (u - y) / (u + y), (u - z) / (u + z))
    return np.where(interior, radius, 0.0), u


def plane_errors(
    measured: ComplexArray, predicted: ComplexArray, phase_radius: RealArray
) -> RealArray:
    """Worst pressure reflection error as the measured phase varies by ±phase_radius."""
    # Once opposite phases are reachable, further rotation cannot increase the error.
    phase = np.abs(np.angle(measured) - np.angle(predicted))
    separation = np.minimum(phase, 2 * np.pi - phase)
    theta = np.minimum(np.pi, separation + phase_radius)
    a, b = np.abs(measured), np.abs(predicted)
    # Half-angle form avoids cancellation for nearly equal reflections.
    chord = np.hypot(a - b, 2 * np.sqrt(a) * np.sqrt(b) * np.sin(theta / 2))
    worst = np.where(theta == np.pi, a + b, chord)
    return np.maximum(worst, np.abs(measured - predicted))


def shared_plane_bounds(
    measured: ComplexArray,
    predicted: ComplexArray,
    phase_radius: RealArray,
    *,
    disk_radius: RealArray | None = None,
) -> tuple[float, float, float]:
    """Bound the best common shift against predicted reflections or disks around them.

    Return a lower bound, tested peak and signed fraction of the plane tolerance.
    """

    def peak_error(distances: RealArray) -> float:
        # Each frequency can choose its own passive load, but all share the
        # shift. Subtract each radius before taking the largest distance.
        if disk_radius is not None:
            distances = distances - disk_radius
        return max(0.0, float(distances.max()))

    a, b = np.abs(measured), np.abs(predicted)
    difference = a - b
    scale = 2 * np.sqrt(a) * np.sqrt(b)
    target = np.angle(predicted)
    tolerance = 1e-7
    roundoff = 64 * np.finfo(float).eps
    margin = roundoff * (1 + float(phase_radius.max()))
    best, shift = peak_error(np.abs(measured - predicted)), 0.0
    if margin >= tolerance:
        # Phase at the endpoints is poorly resolved. Magnitudes still apply.
        return max(0.0, peak_error(np.abs(difference)) - roundoff), best, shift

    queue: list[tuple[float, float, float]] = []

    def check(center: float, radius: float) -> None:
        nonlocal best, shift
        rotated = measured * np.exp(1j * center * phase_radius)
        peak = peak_error(np.abs(rotated - predicted))
        if peak < best:
            best, shift = peak, center
        if radius:
            # Each bin can close its own phase separation by at most the
            # half-arc. Their best errors bound any one common displacement.
            phase = np.abs(np.angle(rotated) - target)
            separation = np.minimum(phase, 2 * np.pi - phase)
            theta = np.maximum(0.0, separation - radius * phase_radius)
            chord = np.hypot(difference, scale * np.sin(theta / 2))
            lower = max(0.0, peak_error(chord) - margin)
            heappush(queue, (lower, center, radius))

    check(-1.0, 0.0)
    check(1.0, 0.0)
    check(0.0, 1.0)
    # Limit work on long sweeps and many wraps. The remaining intervals
    # still cover every shift, so an early stop only widens the bounds.
    for _ in range(min(4096, 2_000_000 // len(phase_radius))):
        if best - queue[0][0] <= tolerance:
            break
        _, center, radius = heappop(queue)
        half = radius / 2
        check(center - half, half)
        check(center + half, half)
    return min(queue[0][0], best), best, shift


def angular_peak(target: ComplexArray, actual: ComplexArray) -> tuple[RealArray, RealArray]:
    """Maximize the absolute reflection difference at each frequency over 0 < u <= 1."""
    a, b = np.abs(target), np.abs(actual)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and (a > 0).all() and (b > 0).all()):
        raise ValueError("expected finite nonzero admittances")
    # The error is proportional to u / (|u + target| |u + actual|). Its
    # logarithmic slope decreases through zero between the two magnitudes.
    # Bisect in log cosine to resolve peaks arbitrarily close to grazing.
    lo = np.log(np.minimum(1, np.minimum(a, b)))
    hi = np.log(np.minimum(1, np.maximum(a, b)))
    for _ in range(48):
        mid = (lo + hi) / 2
        u = np.exp(mid)
        rising = (u / (u + target) + u / (u + actual)).real < 1
        lo, hi = np.where(rising, mid, lo), np.where(rising, hi, mid)
    u = np.exp(hi)
    error = np.abs((u - actual) / (u + actual) - (u - target) / (u + target))
    return error, u


def reflection_errors(
    reference: ComplexArray, prediction: ComplexArray, z0: float, *, all_angles: bool
) -> tuple[RealArray, RealArray]:
    """Compare two SI impedance spectra. Return absolute errors and incidence cosines."""
    if all_angles:
        return angular_peak(z0 / reference, z0 / prediction)
    ref = (reference - z0) / (reference + z0)
    pred = (prediction - z0) / (prediction + z0)
    errors = np.abs(pred - ref)
    return errors, np.ones_like(errors)
