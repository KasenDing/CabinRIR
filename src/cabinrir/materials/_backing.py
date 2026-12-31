"""Normal-incidence reflection from fixed front layers with an unknown passive backing."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .models import Air, AirLayer, LimpSheet, PorousLayer, StackLayer, _frequencies

Layers = tuple[StackLayer, ...]
ROUND_OFF = 1e-12


def reflection_disk(
    layers: Layers, f_hz: ArrayLike, *, air: Air
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Map passive rear loads to a disk of front pressure reflections at each frequency."""
    if not layers or not isinstance(layers[0], PorousLayer):
        raise ValueError("expected a porous first layer")
    # At the free load a sheet shifts reactance and air rotates reflection.
    # Both leave the set of passive loads unchanged at each frequency.
    while isinstance(layers[-1], (LimpSheet, AirLayer)):
        layers = layers[:-1]
    f = _frequencies(f_hz)
    # The rows convert (p, Z0 u) at the exposed face to reflected and incident
    # pressure up to a common factor. Append each layer on the right.
    transfer = np.broadcast_to(np.array([[1, -1], [1, 1]], complex), (len(f), 2, 2))
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        for layer in layers:
            matrix = np.empty_like(transfer)
            if isinstance(layer, LimpSheet):
                matrix[:, 0, 0] = matrix[:, 1, 1] = 1
                matrix[:, 0, 1] = 2j * np.pi * f * (layer.surface_mass / air.z0)
                matrix[:, 1, 0] = 0
            elif isinstance(layer, AirLayer):
                c, upper, lower = layer._transfer(f, air, 1.0)
                matrix[:, 0, 0] = matrix[:, 1, 1] = c
                matrix[:, 0, 1] = upper
                matrix[:, 1, 0] = lower
            else:
                zc, k = layer._waves(f, air)
                z = zc / air.z0
                # Scale by exp(−jkh) as in PorousStack to avoid growing exponentials.
                js = -0.5 * np.expm1(-2j * k * layer.thickness)
                matrix[:, 0, 0] = matrix[:, 1, 1] = 1 - js
                matrix[:, 0, 1] = js * z
                matrix[:, 1, 0] = js / z
            transfer = transfer @ matrix
            transfer /= np.max(np.abs(transfer), axis=(1, 2), keepdims=True)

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


def backing_errors(
    layers: Layers, f_hz: ArrayLike, target: NDArray[np.complex128], *, air: Air
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Passive magnitude and complex errors, then complex error for a rigid-backed air gap."""
    center, radius = reflection_disk(layers, f_hz, air=air)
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
