"""Finite digital impulse responses grouped by specular reflection order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from . import _early_signal as signal
from .direct import DirectPath
from .early import _check_settings, _evaluate_pair

if TYPE_CHECKING:
    from ..geometry.shell import CabinShell


@dataclass(frozen=True, eq=False)
class EarlyBandResponse:
    """Pressure weights [source, receiver, order, sample] and visible path counts."""

    by_order: NDArray[np.float64]
    path_counts: NDArray[np.int64]
    sample_rate_hz: int
    latency_s: ClassVar[float] = signal.LATENCY_S
    passband_hz: ClassVar[tuple[int, int]] = signal.PASSBAND_HZ
    direction: ClassVar[str] = "forward"

    @property
    def samples(self) -> NDArray[np.float64]:
        """Sum pressure over orders, preserving [source, receiver, sample] order."""
        return self.by_order.sum(axis=2)


def early_impulses(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    profile: MaterialProfile,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    sample_rate_hz: int,
    air: Air = Air(),
    max_order: int = 1,
) -> EarlyBandResponse:
    """Render 80 ms of early sound for omnidirectional points at 16 or 48 kHz.

    Positions are rows of XYZ coordinates in meters. The 400–6000 Hz passband
    includes 15 ms of common latency. Each reflection requires its material
    model to cover 200–7000 Hz. Missing paths have zero weight and zero count.
    """
    from ..solvers._cavity import verify_points

    _check_settings(profile, air, max_order)
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    sources, receivers = verify_points(shell, spec, source_positions, receiver_positions, air.c0)
    counts = np.zeros((len(sources), len(receivers), max_order + 1), dtype=np.int64)
    weights = np.zeros((*counts.shape, round(signal.OUTPUT_S * sample_rate_hz)))
    f = signal.frequencies_hz()

    def point(xyz: NDArray[np.float64]) -> DeviceSpec:
        return DeviceSpec(position_m=tuple(xyz.tolist()), orientation_deg=(0, 0, 0))

    for i, source in enumerate(sources):
        for j, receiver in enumerate(receivers):
            pair = DirectPath(point(source), point(receiver), c0=air.c0)
            response = _evaluate_pair(shell, pair, profile, air, max_order, f)
            for path in response.paths:
                order = len(path.reflections)
                weights[i, j, order] += signal.synthesize(
                    path.transfer, path.delay_s, path.distance_m, sample_rate_hz
                )
                counts[i, j, order] += 1

    counts.flags.writeable = weights.flags.writeable = False
    return EarlyBandResponse(weights, counts, sample_rate_hz)
