"""Physical endpoint pressure gradients on the Cartesian CPU wave grid."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..materials import MaterialProfile
from . import _wave_signal as wave
from ._arrays import xyz_rows
from ._pffdtd_cpu import C0, FMAX, PPW_VALUES
from .pffdtd_adapter import Precision, WaveBandResponse, simulate_wave_band

if TYPE_CHECKING:
    from ..geometry import CabinSpec
    from ..geometry.shell import CabinShell

Endpoint = Literal["source", "receiver"]
_Scalar = TypeVar("_Scalar", np.float64, np.complex128)


@dataclass(frozen=True)
class WaveGradientResponse:
    """Pressure and its spatial derivative at one physical endpoint.

    native_gradient is in pressure-response units per meter, indexed by
    [source, receiver, XYZ, sample] on the pressure clock. Energy fractions
    in pressure retain actual excitation order, including any offset drives.
    """

    pressure: WaveBandResponse
    native_gradient: NDArray[np.float64]
    endpoint: Endpoint
    step_m: float

    def gradient_at_rate(self, sample_rate_hz: int) -> NDArray[np.float64]:
        """Return 80 ms at 16 or 48 kHz with the same 15 ms latency as pressure."""
        cutoff = (
            4000.0
            if self.pressure.design_band_hz[1] <= 3500
            else min(float(self.pressure.design_band_hz[1]) + 1000.0, 0.45 * sample_rate_hz)
        )
        return wave.resample(
            self.native_gradient,
            self.pressure.native_time_step_s,
            sample_rate_hz,
            cutoff_hz=cutoff,
            duration_s=self.pressure.duration_s,
        )


@dataclass(frozen=True)
class WaveGradientPair:
    """Pressure and spatial derivatives at both physical endpoints.

    The two first derivatives have axes [source, receiver, XYZ, sample]
    and units of pressure response per meter. The mixed derivative has
    axes [source, receiver, source XYZ, receiver XYZ, sample] and units
    of pressure response per square meter. All share the native clock.
    """

    pressure: WaveBandResponse
    native_source_gradient: NDArray[np.float64]
    native_receiver_gradient: NDArray[np.float64]
    native_mixed_gradient: NDArray[np.float64]
    step_m: float


def _step_m(ppw: int, *, fmax_hz: int = FMAX) -> float:
    wave.validate_fmax_hz(fmax_hz)
    if type(ppw) is not int or ppw not in PPW_VALUES:
        raise ValueError("expected 8, 10 or 12 PPW")
    return C0 / (fmax_hz * ppw)


def _probes(points: NDArray[np.float64], step_m: float) -> NDArray[np.float64]:
    """Group center, +X, -X, +Y, -Y, +Z, -Z for each point."""
    axes = step_m * np.eye(3)
    offsets = np.vstack((np.zeros(3), np.stack((axes, -axes), axis=1).reshape(6, 3)))
    return (points[:, None, :] + offsets).reshape(-1, 3)


def _centered_gradient(values: NDArray[_Scalar], step_m: float) -> NDArray[_Scalar]:
    """Differentiate the seven probes on the penultimate axis."""
    return (values[..., 1::2, :] - values[..., 2::2, :]) / (2 * step_m)


def _paired_gradients(
    values: NDArray[_Scalar], step_m: float
) -> tuple[NDArray[_Scalar], NDArray[_Scalar], NDArray[_Scalar]]:
    """Differentiate [S, M, 7, 7, T] in physical source then receiver order."""
    source = _centered_gradient(values[..., 0, :], step_m)
    receiver = _centered_gradient(values, step_m)
    mixed = _centered_gradient(receiver.swapaxes(-3, -2), step_m).swapaxes(-3, -2)
    return source, receiver[..., 0, :, :].copy(), mixed


def simulate_wave_gradient(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    profile: MaterialProfile,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    python_executable: str | Path,
    pffdtd_root: str | Path,
    endpoint: Endpoint = "receiver",
    direction: Literal["auto", "forward", "reciprocal"] = "auto",
    ppw: int = 8,
    all_angles: bool = False,
    design_band_hz: tuple[int, int] = wave.DESIGN_BAND_HZ,
    compiled_executable: str | Path | None = None,
    precision: Precision = "double",
    cuda_device: int | str | None = None,
    max_branches: int = 8,
    fmax_hz: int = FMAX,
    duration_s: float = wave.OUTPUT_S,
) -> WaveGradientResponse:
    """Run one Cartesian wave-band batch with a one-cell centered difference.

    The differentiated endpoint expands to seven points before auto chooses
    the smaller excitation set. Every offset must pass the usual point checks.
    Reversing excitation preserves the physical endpoint and derivative sign.
    All probes use the same design_band_hz and all_angles check as simulate_wave_band.
    """
    if not isinstance(endpoint, str) or endpoint not in ("source", "receiver"):
        raise ValueError("endpoint must be source or receiver")
    step_m = _step_m(ppw, fmax_hz=fmax_hz)
    sources = xyz_rows(source_positions, "source_positions")
    receivers = xyz_rows(receiver_positions, "receiver_positions")
    ns, nr = len(sources), len(receivers)
    if endpoint == "source":
        sources = _probes(sources, step_m)
    else:
        receivers = _probes(receivers, step_m)

    extra: dict[str, object] = {}
    if compiled_executable is not None:
        extra["compiled_executable"] = compiled_executable
        extra["precision"] = precision
        if cuda_device is not None:
            extra["cuda_device"] = cuda_device
    elif precision != "double" or cuda_device is not None:
        extra["precision"] = precision
        extra["cuda_device"] = cuda_device
    if max_branches != 8:
        extra["max_branches"] = max_branches
    if fmax_hz != FMAX:
        extra["fmax_hz"] = fmax_hz
    if duration_s != wave.OUTPUT_S:
        extra["duration_s"] = duration_s

    batch = simulate_wave_band(
        shell,
        spec=spec,
        profile=profile,
        source_positions=sources,
        receiver_positions=receivers,
        python_executable=python_executable,
        pffdtd_root=pffdtd_root,
        direction=direction,
        ppw=ppw,
        fcc=False,
        all_angles=all_angles,
        design_band_hz=design_band_hz,
        **extra,
    )
    # The adapter has already restored physical channel order for either direction.
    if endpoint == "source":
        values = batch.native_samples.reshape(ns, 7, nr, -1).swapaxes(1, 2)
    else:
        values = batch.native_samples.reshape(ns, nr, 7, -1)
    center = replace(batch, native_samples=values[:, :, 0].copy())
    return WaveGradientResponse(center, _centered_gradient(values, step_m), endpoint, step_m)


def simulate_wave_gradient_pair(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    profile: MaterialProfile,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    python_executable: str | Path,
    pffdtd_root: str | Path,
    direction: Literal["auto", "forward", "reciprocal"] = "auto",
    ppw: int = 8,
    all_angles: bool = False,
    design_band_hz: tuple[int, int] = wave.DESIGN_BAND_HZ,
    compiled_executable: str | Path | None = None,
    precision: Precision = "double",
    cuda_device: int | str | None = None,
    max_branches: int = 8,
    fmax_hz: int = FMAX,
    duration_s: float = wave.OUTPUT_S,
) -> WaveGradientPair:
    """Capture both first derivatives and their mixed terms in one Cartesian batch.

    Each physical pair needs 49 scalar traces. Auto excites seven points per
    device on the smaller side, sources on ties. Use simulate_wave_gradient
    when only one side is directional. All probes share design_band_hz.
    """
    step_m = _step_m(ppw, fmax_hz=fmax_hz)
    sources = xyz_rows(source_positions, "source_positions")
    receivers = xyz_rows(receiver_positions, "receiver_positions")
    extra: dict[str, object] = {}
    if compiled_executable is not None:
        extra["compiled_executable"] = compiled_executable
        extra["precision"] = precision
        if cuda_device is not None:
            extra["cuda_device"] = cuda_device
    elif precision != "double" or cuda_device is not None:
        extra["precision"] = precision
        extra["cuda_device"] = cuda_device
    if max_branches != 8:
        extra["max_branches"] = max_branches
    if fmax_hz != FMAX:
        extra["fmax_hz"] = fmax_hz
    if duration_s != wave.OUTPUT_S:
        extra["duration_s"] = duration_s

    batch = simulate_wave_band(
        shell,
        spec=spec,
        profile=profile,
        source_positions=_probes(sources, step_m),
        receiver_positions=_probes(receivers, step_m),
        python_executable=python_executable,
        pffdtd_root=pffdtd_root,
        direction=direction,
        ppw=ppw,
        fcc=False,
        all_angles=all_angles,
        design_band_hz=design_band_hz,
        **extra,
    )
    values = batch.native_samples.reshape(len(sources), 7, len(receivers), 7, -1).swapaxes(1, 2)
    center = replace(batch, native_samples=values[:, :, 0, 0].copy())
    return WaveGradientPair(center, *_paired_gradients(values, step_m), step_m)
