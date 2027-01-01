"""First-order pressure patterns shared by early, hybrid and CPU ray responses."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isclose
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._arrays import finite_numbers


@dataclass(frozen=True)
class FirstOrderDirectivity:
    """Ideal plane-wave pressure pattern about a device's local +X axis."""

    alpha: float = 0.5

    def __post_init__(self) -> None:
        weight = finite_numbers(self.alpha, "alpha")
        if weight.ndim or not 0 <= weight <= 1:
            raise ValueError("alpha must be a scalar between zero and one")
        object.__setattr__(self, "alpha", float(weight))

    def gain(self, bearing_xyz: ArrayLike, frequencies_hz: ArrayLike) -> float:
        """Return a signed, frequency-independent pressure gain for one local bearing."""
        vector = finite_numbers(bearing_xyz, "bearing_xyz")
        if vector.shape != (3,) or not isclose(length := hypot(*vector), 1, abs_tol=1e-8):
            raise ValueError("bearing_xyz must be a local unit vector")
        f = finite_numbers(frequencies_hz, "frequencies_hz")
        if f.ndim != 1 or not f.size or np.any(f <= 0):
            raise ValueError("frequencies_hz must be a nonempty vector of positive frequencies")
        cosine = float(vector[0]) / length
        return self.alpha + (1 - self.alpha) * cosine


def first_order_patterns(
    alpha: Sequence[float | None] | None, count: int, role: Literal["source", "receiver"]
) -> list[FirstOrderDirectivity | None]:
    if alpha is None:
        return [None] * count
    if isinstance(alpha, (str, bytes)) or not isinstance(alpha, Sequence) or len(alpha) != count:
        raise ValueError(f"expected one alpha or None per {role}")
    return [None if weight is None else FirstOrderDirectivity(weight) for weight in alpha]


def pattern_weights(patterns: Sequence[FirstOrderDirectivity | None]) -> NDArray[np.float64] | None:
    """Only expand a side whose response depends on its orientation."""
    if all(p is None or p.alpha == 1 for p in patterns):
        return None
    return np.array([1.0 if p is None else p.alpha for p in patterns])
