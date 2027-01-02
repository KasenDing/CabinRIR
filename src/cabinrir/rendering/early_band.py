"""Finite digital impulse responses grouped by specular reflection order."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..geometry import CabinSpec, DeviceSpec
from ..materials import Air, MaterialProfile
from ..solvers._arrays import xyz_rows
from . import _early_signal as signal
from .direct import DirectPath
from .early import FirstOrderDirectivity, Gain, MaterialPatch, _check_settings, _evaluate_pair
from .sofa import Role, SofaDirectivity

if TYPE_CHECKING:
    from ..geometry.shell import CabinShell

Pattern = SofaDirectivity | FirstOrderDirectivity | None


@dataclass(eq=False)
class _PathError(ValueError):
    """A failed finite impulse in the current excitation order."""

    source: int
    mic: int
    tags: tuple[str, ...]
    distance_m: float
    detail: str

    def __str__(self) -> str:
        route = " -> ".join(self.tags) or "direct"
        pair = f"S{self.source + 1}/M{self.mic + 1}"
        return f"{pair} | {route} | {self.distance_m:.6g} m | {self.detail}"

    def reversed(self) -> _PathError:
        return _PathError(self.mic, self.source, self.tags[::-1], self.distance_m, self.detail)


@dataclass(frozen=True, eq=False)
class EarlyBandResponse:
    """Pressure weights [source, receiver, order, sample] and visible path counts.

    Each requested surface_by_order entry has the same axes as by_order.
    A path can contribute to several entries. Never sum across material tags.
    """

    by_order: NDArray[np.float64]
    path_counts: NDArray[np.int64]
    sample_rate_hz: int
    latency_s: ClassVar[float] = signal.LATENCY_S
    design_band_hz: tuple[int, int] = signal.DESIGN_BAND_HZ
    surface_path_counts: Mapping[str, NDArray[np.int64]] = field(default_factory=dict)
    patch_path_counts: NDArray[np.int64] | None = None
    surface_by_order: Mapping[str, NDArray[np.float64]] = field(default_factory=dict)
    direction: ClassVar[str] = "forward"

    @property
    def passband_hz(self) -> tuple[int, int]:
        return signal.passband_hz(self.design_band_hz)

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
    extended_reaction_tags: Sequence[str] = (),
    material_patch: MaterialPatch | None = None,
    design_band_hz: tuple[int, int] = signal.DESIGN_BAND_HZ,
    path_duration_s: float = signal.OUTPUT_S,
    surface_pressure_tags: Sequence[str] = (),
) -> EarlyBandResponse:
    """Render early sound for omnidirectional points at 16 or 48 kHz (default 80 ms).

    Positions are rows of XYZ coordinates in meters. The default 200–7000 Hz
    design interval gives a 400–6000 Hz passband. Each reflection requires
    coverage over the design interval. Missing paths have zero weight and zero count.
    Use surface_pressure_tags to retain signed contributions as in directional_impulses.
    """

    def points(positions: ArrayLike, name: str) -> list[DeviceSpec]:
        return [
            DeviceSpec(position_m=tuple(xyz.tolist()), orientation_deg=(0, 0, 0))
            for xyz in xyz_rows(positions, name)
        ]

    return directional_impulses(
        shell,
        spec=spec,
        profile=profile,
        sources=points(source_positions, "source_positions"),
        receivers=points(receiver_positions, "receiver_positions"),
        sample_rate_hz=sample_rate_hz,
        air=air,
        max_order=max_order,
        extended_reaction_tags=extended_reaction_tags,
        material_patch=material_patch,
        design_band_hz=design_band_hz,
        path_duration_s=path_duration_s,
        surface_pressure_tags=surface_pressure_tags,
    )


def _sofa_gain(pattern: SofaDirectivity, index: int) -> Gain:
    """Identify the physical channel and local bearing when a path lacks coverage."""

    def gain(bearing: ArrayLike, frequencies: ArrayLike) -> ArrayLike:
        try:
            return pattern.gain(bearing, frequencies)
        except ValueError as exc:
            xyz = np.asarray(bearing).tolist()
            raise ValueError(f"{pattern.role} {index} SOFA at local XYZ {xyz}: {exc}") from exc

    return gain


def _gains(
    devices: Sequence[DeviceSpec], patterns: Sequence[Pattern] | None, role: Role
) -> list[Gain | None]:
    if (
        not isinstance(devices, Sequence)
        or not devices
        or any(not isinstance(d, DeviceSpec) for d in devices)
    ):
        raise ValueError(f"{role}s must be a nonempty sequence of DeviceSpec poses")
    if patterns is None:
        return [None] * len(devices)
    if not isinstance(patterns, Sequence) or len(patterns) != len(devices):
        raise ValueError(f"expected one {role}_patterns entry per {role}")
    gains: list[Gain | None] = []
    for i, pattern in enumerate(patterns):
        if pattern is None or isinstance(pattern, FirstOrderDirectivity):
            gains.append(pattern.gain if pattern is not None else None)
        elif isinstance(pattern, SofaDirectivity) and pattern.role == role:
            gains.append(_sofa_gain(pattern, i))
        else:
            raise ValueError(
                f"{role}_patterns[{i}] must be a {role} SOFA pattern, FirstOrderDirectivity or None"
            )
    return gains


def directional_impulses(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    profile: MaterialProfile,
    sources: Sequence[DeviceSpec],
    receivers: Sequence[DeviceSpec],
    sample_rate_hz: int,
    source_patterns: Sequence[Pattern] | None = None,
    receiver_patterns: Sequence[Pattern] | None = None,
    air: Air = Air(),
    max_order: int = 1,
    extended_reaction_tags: Sequence[str] = (),
    material_patch: MaterialPatch | None = None,
    design_band_hz: tuple[int, int] = signal.DESIGN_BAND_HZ,
    path_duration_s: float = signal.OUTPUT_S,
    surface_pressure_tags: Sequence[str] = (),
) -> EarlyBandResponse:
    """Render early sound forward from ordered source poses to receiver poses.

    Supply FirstOrderDirectivity or a role-matched SOFA pattern per device in
    physical channel order. None selects omnidirectional gain for a channel or
    a whole group. SOFA requires every integer Hz in design_band_hz and defaults to exact bearings.
    The record starts at the digital drive and includes 15 ms of latency.
    Increase path_duration_s from 0.08 for longer filters. The passband starts 200 Hz
    above the lower edge and ends 200 Hz below the upper edge or at 6000 Hz,
    whichever is lower.

    For each tag in surface_pressure_tags, retain one extra array of pressure
    weights for paths using that material after any patch. Repeated hits count
    once per path, preserving all reflection gains. Direct sound stays separate.
    """
    from ..solvers._cavity import verify_points

    tags = _check_settings(profile, air, max_order, extended_reaction_tags, material_patch)
    if type(sample_rate_hz) is not int or sample_rate_hz not in (16000, 48000):
        raise ValueError("sample_rate_hz must be 16000 or 48000")
    if isinstance(surface_pressure_tags, (str, bytes)) or not isinstance(
        surface_pressure_tags, Sequence
    ):
        raise ValueError("surface_pressure_tags must be a sequence of surface tags")
    tracked = profile.exposed_tags(surface_pressure_tags) if surface_pressure_tags else []
    if len(tracked) != len(surface_pressure_tags):
        raise ValueError("duplicate surface in surface_pressure_tags")
    samples = signal.path_samples(path_duration_s, sample_rate_hz)
    f = signal.frequencies_hz(design_band_hz)
    source_gains = _gains(sources, source_patterns, "source")
    receiver_gains = _gains(receivers, receiver_patterns, "receiver")
    verify_points(
        shell, spec, [s.position_m for s in sources], [r.position_m for r in receivers], air.c0
    )
    counts = np.zeros((len(sources), len(receivers), max_order + 1), dtype=np.int64)
    by_surface = {tag: np.zeros_like(counts) for tag in sorted(profile.surfaces)}
    patched = np.zeros_like(counts) if material_patch is not None else None
    weights = np.zeros((*counts.shape, samples))
    pressure = {tag: np.zeros_like(weights) for tag in tracked}

    for i, source in enumerate(sources):
        for j, receiver in enumerate(receivers):
            pair = DirectPath(source, receiver, c0=air.c0)
            response = _evaluate_pair(
                shell,
                pair,
                profile,
                air,
                max_order,
                f,
                source_gains[i],
                receiver_gains[j],
                extended_reaction_tags=tags,
                material_patch=material_patch,
            )
            for path in response.paths:
                order = len(path.reflections)
                try:
                    impulse = signal.synthesize(
                        path.transfer,
                        path.delay_s,
                        path.distance_m,
                        sample_rate_hz,
                        design_band_hz,
                        path_duration_s=path_duration_s,
                    )
                except ValueError as exc:
                    route = tuple(hit.tag for hit in path.reflections)
                    raise _PathError(i, j, route, path.distance_m, str(exc)) from exc
                weights[i, j, order] += impulse
                counts[i, j, order] += 1
                # Count visible paths, even at a directional null. A path may
                # meet the same material several times, e.g. on opposite windows.
                for tag in set(path.material_tags):
                    by_surface[tag][i, j, order] += 1
                    if tag in pressure:
                        pressure[tag][i, j, order] += impulse
                if patched is not None and path.patch_hits:
                    patched[i, j, order] += 1

    counts.flags.writeable = weights.flags.writeable = False
    for values in (*by_surface.values(), *pressure.values()):
        values.flags.writeable = False
    if patched is not None:
        patched.flags.writeable = False
    return EarlyBandResponse(
        weights,
        counts,
        sample_rate_hz,
        design_band_hz,
        surface_path_counts=by_surface,
        patch_path_counts=patched,
        surface_by_order=pressure,
    )
