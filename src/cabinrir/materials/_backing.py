"""Reflection from fixed front layers with an unknown passive backing."""

from heapq import heappop, heappush

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .models import (
    Air,
    AirLayer,
    InternalSheet,
    LimpSheet,
    PorousLayer,
    ResistiveSheet,
    StackLayer,
    _frequencies,
    _incidence_cosine,
    _integrate_diffuse,
    _positive,
)

Layers = tuple[StackLayer, ...]
ROUND_OFF = 1e-12
GAP_TOLERANCE = 1e-7


def _transfer(
    layers: Layers, f: NDArray[np.float64], air: Air, *, cosine: float = 1.0, extended: bool = False
) -> NDArray[np.complex128]:
    if not layers or not isinstance(layers[0], (PorousLayer, ResistiveSheet)):
        raise ValueError("expected a porous first layer or a resistive facing")
    # The rows convert (p, Z0 u) at the exposed face to reflected and incident
    # pressure up to a common factor. Only extended reaction changes propagation.
    transfer = np.broadcast_to(np.array([[cosine, -1], [cosine, 1]], complex), (len(f), 2, 2))
    internal = cosine if extended else 1.0
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        for layer in layers:
            matrix = np.empty_like(transfer)
            if isinstance(layer, InternalSheet):
                matrix[:, 0, 0] = matrix[:, 1, 1] = 1
                matrix[:, 0, 1] = layer._normalized_jump(f, air)
                matrix[:, 1, 0] = 0
            elif isinstance(layer, AirLayer):
                c, upper, lower = layer._transfer(f, air, internal)
                matrix[:, 0, 0] = matrix[:, 1, 1] = c
                matrix[:, 0, 1] = upper
                matrix[:, 1, 0] = lower
            else:
                zc, k = layer._normal_waves(f, air, internal)
                z = zc / air.z0
                # Scale by exp(−jkh) as in PorousStack to avoid growing exponentials.
                js = -0.5 * np.expm1(-2j * k * layer.thickness)
                matrix[:, 0, 0] = matrix[:, 1, 1] = 1 - js
                matrix[:, 0, 1] = js * z
                matrix[:, 1, 0] = js / z
            transfer = transfer @ matrix
            transfer /= np.max(np.abs(transfer), axis=(1, 2), keepdims=True)
    return transfer


def reflection_disk(
    layers: Layers, f_hz: ArrayLike, *, air: Air, cosine: float = 1.0, extended: bool = False
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Map passive rear loads to a disk of front pressure reflections at each frequency."""
    # A mass shifts reactance and air rotates reflection at the free load.
    # Keep resistive sheets. They raise the minimum load resistance.
    while layers and isinstance(layers[-1], (LimpSheet, AirLayer)):
        layers = layers[:-1]
    f = _frequencies(f_hz)
    transfer = _transfer(layers, f, air, cosine=_incidence_cosine(cosine), extended=extended)
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        # R = (a L + b)/(c L + d) with Re(L) >= 0, including the rigid limit.
        a, b, c, d = transfer.reshape(-1, 4).T
        scale = 2 * (c * d.conj()).real
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("expected a bounded reflection disk for the fixed layers")
        center = (a * d.conj() + b * c.conj()) / scale
        radius = np.abs(a * d - b * c) / scale
        if not np.all(np.abs(center) + radius <= 1 + ROUND_OFF):
            raise ValueError("fixed layers do not map passive loads to passive reflections")
    return center, radius


def absorption_limits(
    layers: Layers, f_hz: ArrayLike, *, air: Air, incidence: str
) -> NDArray[np.float64]:
    """Bound absorbed power per frequency, allowing a separate passive load at every angle."""
    if incidence not in ("normal", "diffuse", "extended-diffuse"):
        raise ValueError("expected normal, diffuse or extended-diffuse incidence")
    f = _frequencies(f_hz)

    def limits(grid: NDArray[np.float64], cosine: float) -> NDArray[np.float64]:
        center, radius = reflection_disk(
            layers, grid, air=air, cosine=cosine, extended=incidence == "extended-diffuse"
        )
        far = np.minimum(1, np.abs(center) + radius)
        near = np.maximum(0, np.abs(center) - radius)
        return np.column_stack((1 - far**2, 1 - near**2))

    if incidence == "normal":
        return limits(f, 1.0)

    # |center| can turn sharply near a zero even for a smooth saved response.
    return _integrate_diffuse(f, limits, columns=2, max_panels=256)


def backing_errors(
    layers: Layers, f_hz: ArrayLike, target: NDArray[np.complex128], *, air: Air
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Passive magnitude and complex errors, then complex error for a rigid-backed air gap."""
    return disk_errors(*reflection_disk(layers, f_hz, air=air), target)


def disk_errors(
    center: NDArray[np.complex128], radius: NDArray[np.float64], target: NDArray[np.complex128]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Measure the nominal errors against the same disks used for plane shifts."""
    if target.shape != center.shape or not np.isfinite(target).all():
        raise ValueError("expected one finite pressure reflection per frequency")
    # With phase discarded, the target can take the phase of the disk center.
    magnitude = np.abs(np.abs(target) - np.abs(center)) - radius
    distance = np.abs(target - center) - radius
    # A lossless air gap against a rigid wall sweeps the circle.
    # A target inside the disk still has to reach that circle.
    gap = np.abs(distance)
    return (
        np.where(magnitude > ROUND_OFF, magnitude, 0.0),
        np.where(distance > ROUND_OFF, distance, 0.0),
        np.where(gap > ROUND_OFF, gap, 0.0),
    )


def _extrema(
    numerator: NDArray[np.complex128],
    denominator: NDArray[np.complex128],
    period_count: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Maximum and minimum of |N x| / |D x| and the corresponding angles modulo π."""
    # x = (cos θ, sin θ). Represent a complex output by its two real components.
    # With y = D x the ratio becomes |N D⁻¹ y| / |y|. Its extrema occur along
    # the right singular vectors. Map both directions back to the air gap.
    n = np.stack((numerator.real, numerator.imag), axis=1)
    d = np.stack((denominator.real, denominator.imag), axis=1)
    try:
        # Narrow resonances amplify phase error. Reserve two decimal orders
        # for roundoff in the matrix operations and in reducing h modulo period.
        scale = np.linalg.cond(d) * np.maximum(1, period_count)
        if not np.all(scale * np.finfo(float).eps <= GAP_TOLERANCE / 100):
            raise ValueError("ill-conditioned shared air gap calculation")
        inverse = np.linalg.inv(d)
        _, values, vectors = np.linalg.svd(n @ inverse)
    except np.linalg.LinAlgError as exc:
        raise ValueError("could not resolve the rigid-backed air gap extrema") from exc
    axes = vectors @ inverse.swapaxes(1, 2)
    return values, np.arctan2(axes[:, :, 1], axes[:, :, 0]) % np.pi


def shared_gap_bounds(
    layers: Layers,
    f_hz: ArrayLike,
    gap_range_m: tuple[float, float],
    *,
    air: Air,
    reflection: NDArray[np.complex128] | None = None,
    magnitude: NDArray[np.float64] | None = None,
) -> tuple[float, float, float]:
    """Bound the minimum peak error for one gap. Return lower, achieved error and depth."""
    left, right = (_positive("--gap-range-m", x, allow_zero=True) for x in gap_range_m)
    if left > right:
        raise ValueError("--gap-range-m requires MIN <= MAX")
    f = _frequencies(f_hz)
    # A gap of depth h presents (p, Z0 u) = (cos(kh), j sin(kh)).
    # Unlike the independent disk, retain any final sheet or air layer.
    transfer = _transfer(layers, f, air)
    transfer[:, :, 1] *= 1j
    n, d = transfer[:, 0], transfer[:, 1]
    if reflection is not None and magnitude is None:
        if reflection.shape != f.shape or not np.isfinite(reflection).all():
            raise ValueError("expected one finite pressure reflection per frequency")
        n = n - reflection[:, None] * d
        low = high = np.zeros_like(f)
    elif magnitude is not None and reflection is None:
        if magnitude.shape != (len(f), 2) or not np.isfinite(magnitude).all():
            raise ValueError("expected one finite magnitude interval per frequency")
        low, high = magnitude.T
        if not np.all((0 <= low) & (low <= high) & (high <= 1)):
            raise ValueError("expected ordered magnitude intervals in [0, 1]")
    else:
        raise ValueError("supply either reflection or magnitude intervals")

    period = air.c0 / (2 * f)
    extrema, angles = _extrema(n, d, right / period)
    depths = angles / np.pi * period[:, None]

    def evaluate(h: float) -> NDArray[np.float64]:
        theta = np.pi * (h % period) / period
        x, y = np.cos(theta), np.sin(theta)
        return np.abs((n[:, 0] * x + n[:, 1] * y) / (d[:, 0] * x + d[:, 1] * y))

    def error(minimum: NDArray[np.float64], maximum: NDArray[np.float64]) -> float:
        return max(0.0, float(np.max(np.maximum(minimum - high, low - maximum))))

    def bound(a: float, b: float, x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
        # Each frequency is continuous. Its range on [a, b] is set by the
        # endpoints and any interior extrema, even over multiple periods.
        inside = (depths - a) % period[:, None] <= b - a
        maximum = np.where(inside[:, 0], extrema[:, 0], np.maximum(x, y))
        minimum = np.where(inside[:, 1], extrema[:, 1], np.minimum(x, y))
        return error(minimum, maximum)

    x, y = evaluate(left), evaluate(right)
    best, depth = min((error(x, x), left), (error(y, y), right))
    # Refine the interval with the lowest possible peak first. Store only
    # scalar bounds in the heap so long sweeps do not multiply memory use.
    queue = [(bound(left, right, x, y), left, right)]
    for _ in range(4096):
        lower, a, b = heappop(queue)
        # Keep a numerical margin on the lower bound, including at exact matches.
        lower = max(0.0, lower - GAP_TOLERANCE / 100)
        if best - lower <= GAP_TOLERANCE:
            return min(lower, best), best, depth
        mid = a + (b - a) / 2
        z = evaluate(mid)
        best, depth = min((best, depth), (error(z, z), mid))
        heappush(queue, (bound(a, mid, evaluate(a), z), a, mid))
        heappush(queue, (bound(mid, b, z, evaluate(b)), mid, b))
    raise ValueError("could not resolve one shared gap, narrow --gap-range-m")


def shared_gap_report(
    layers: Layers,
    grid: list[float],
    gap_range_m: tuple[float, float],
    *,
    air: Air,
    reflection: NDArray[np.complex128] | None = None,
    magnitude: NDArray[np.float64] | None = None,
) -> str:
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        lower, upper, depth = shared_gap_bounds(
            layers, grid, gap_range_m, air=air, reflection=reflection, magnitude=magnitude
        )
    left, right = (str(x).removesuffix(".0") for x in gap_range_m)
    metric = "distance to magnitude intervals" if magnitude is not None else "|ΔR|"
    return (
        f"One rigid-backed air gap | [{left}, {right}] m | Peak |ΔR| lower bound {lower} "
        f"| At {depth} m | Peak {metric} {upper}"
    )
