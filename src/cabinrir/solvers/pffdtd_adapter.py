"""Omnidirectional PFFDTD point responses on verified cabins (CPU or compiled CUDA)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..materials import Air, MaterialProfile
from . import _pffdtd_cpu as cpu
from . import _wave_signal as wave
from ._arrays import xyz_rows
from ._pffdtd_cpu import BAND, C0, DURATION, ERROR_LIMIT, FMAX, grid_folder
from .pffdtd_boundary import BoundaryFit, fit_profile
from .pffdtd_cuda import cuda_device_spec, detect_engine_label

if TYPE_CHECKING:
    from ..geometry import CabinSpec
    from ..geometry.shell import CabinShell

Precision = Literal["double", "single"]


def _use_reciprocity(direction: str, sources: int, receivers: int) -> bool:
    """Choose one excitation order for all branches, preferring forward on ties."""
    if not isinstance(direction, str) or direction not in ("auto", "forward", "reciprocal"):
        raise ValueError("expected auto, forward or reciprocal direction")
    return direction == "reciprocal" or (direction == "auto" and receivers < sources)


def required_clearance_m(ppw: int, *, fcc: bool, fmax_hz: int = FMAX) -> float:
    """Exclusive minimum wall gap for the interpolation cube and its neighbor links."""
    wave.validate_fmax_hz(fmax_hz)
    if type(ppw) is not int or ppw not in cpu.PPW_VALUES or type(fcc) is not bool:
        raise ValueError("expected 8, 10 or 12 PPW and a boolean fcc flag")
    if fcc:
        return float((2 * np.sqrt(3) + np.sqrt(2)) * C0 / (fmax_hz * ppw))
    # Use the same physical step as the probes. A Cartesian corner is at
    # most one step away on each axis and a link extends only one axis.
    h = C0 / (fmax_hz * ppw)
    return hypot(2 * h, h, h)


@dataclass(frozen=True)
class PointClearance:
    """Nearest surface distance in meters, indexed in physical channel order."""

    role: Literal["source", "receiver"]
    index: int
    gap_m: float

    def supported_ppw(self, *, fcc: bool, fmax_hz: int = FMAX) -> tuple[int, ...]:
        """Resolutions passing the wall check alone, before voxelization."""
        return tuple(
            p
            for p in cpu.PPW_VALUES
            if self.gap_m > required_clearance_m(p, fcc=fcc, fmax_hz=fmax_hz)
        )


def _measure_clearance(
    shell: CabinShell, sources: NDArray[np.float64], receivers: NDArray[np.float64]
) -> tuple[PointClearance, ...]:
    """Measure points already checked by verify_points or export_scene."""
    import trimesh

    points = np.vstack((sources, receivers))
    _, gaps, _ = trimesh.proximity.closest_point_naive(shell.mesh, points)
    if not np.isfinite(gaps).all():
        raise ValueError("expected finite wall clearance at every point")
    return tuple(
        PointClearance("source", i, float(gap))
        if i < len(sources)
        else PointClearance("receiver", i - len(sources), float(gap))
        for i, gap in enumerate(gaps)
    )


def wave_clearance(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
) -> tuple[PointClearance, ...]:
    """Inspect physical sources then receivers without an external solver or materials.

    Build the cabin with c0=343.2 m/s. The actual voxelized stencils and any
    shared nodes must still be checked by the PFFDTD worker.
    """
    from ._cavity import verify_points

    sources, receivers = verify_points(shell, spec, source_positions, receiver_positions, C0)
    return _measure_clearance(shell, sources, receivers)


@dataclass(frozen=True)
class BurstResponse:
    """Native [source, receiver, sample] traces and per-excitation energy diagnostics."""

    samples: NDArray[np.float64]
    time_step_s: float
    direction: Literal["forward", "reciprocal"]
    energy_fraction: NDArray[np.float64] | None
    engine: str = "PFFDTD CPU"
    monitor_energy_fraction: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class WaveBandResponse:
    """Scalar point responses for a delayed, band-limited digital impulse.

    Native traces include the resampler lookahead. Both clocks keep physical
    [source, receiver, sample] order. Energy fractions use excitation order.
    Global grid energy_fraction is populated for the Python CPU engine and is
    None for compiled C/CUDA binaries (which export monitor_energy_fraction).
    Boundary fits are the normalized DEF branches sent to the native solver.
    """

    native_samples: NDArray[np.float64]
    native_time_step_s: float
    direction: Literal["forward", "reciprocal"]
    energy_fraction: NDArray[np.float64] | None
    boundary_fits: dict[str, BoundaryFit] = field(default_factory=dict, repr=False)
    design_band_hz: tuple[int, int] = BAND
    fmax_hz: int = FMAX
    engine: str = "PFFDTD CPU"
    monitor_energy_fraction: NDArray[np.float64] | None = None
    duration_s: float = wave.OUTPUT_S
    latency_s: ClassVar[float] = wave.LATENCY_S
    passband_hz: tuple[int, int] = field(init=False, default=wave.PASSBAND_HZ)

    def __post_init__(self) -> None:
        wave.validate_duration_s(self.duration_s)
        object.__setattr__(
            self, "passband_hz", wave.passband_hz(self.design_band_hz, fmax_hz=self.fmax_hz)
        )
        if any(
            fit.frequency_range_hz != self.design_band_hz for fit in self.boundary_fits.values()
        ):
            raise ValueError("boundary fit does not match design_band_hz")

    def at_rate(self, sample_rate_hz: int) -> NDArray[np.float64]:
        """Return impulse weights at 16 or 48 kHz for duration_s, including 15 ms latency."""
        cutoff = (
            4000.0
            if self.design_band_hz[1] <= 3500
            else min(float(self.design_band_hz[1]) + 1000.0, 0.45 * sample_rate_hz)
        )
        return wave.resample(
            self.native_samples,
            self.native_time_step_s,
            sample_rate_hz,
            cutoff_hz=cutoff,
            duration_s=self.duration_s,
        )


def _write_materials(
    root: Path,
    profile: MaterialProfile,
    tags: Iterable[str],
    clocks: list[tuple[int, bool]],
    *,
    all_angles: bool = False,
    design_band_hz: tuple[int, int] = BAND,
    max_branches: int = 8,
    fmax_hz: int = FMAX,
) -> dict[Path, dict[str, BoundaryFit]]:
    """Fit the exposed surfaces on each requested clock before writing any files."""
    tags = tuple(tags)
    air = Air(c0=C0)
    grids = {}
    for ppw, fcc in clocks:
        courant = 0.999 if fcc else 0.999 / np.sqrt(3)
        grids[grid_folder(root, ppw, fcc)] = fit_profile(
            profile,
            tags,
            air=air,
            time_step_s=courant / (fmax_hz * ppw),
            frequency_range_hz=design_band_hz,
            max_reflection_error=ERROR_LIMIT,
            max_branches=max_branches,
            all_angles=all_angles,
        )

    root.mkdir()
    checksums = {}
    for folder, fits in grids.items():
        folder.mkdir()
        for tag, fit in fits.items():
            path = folder / f"{tag}.h5"
            fit.save(path)
            checksums[path.relative_to(root).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    # Write last so the reader cannot treat a partial export as complete.
    manifest = {"profile": profile.to_dict(), "air": asdict(air), "sha256": checksums}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return grids


def _read_response(
    path: Path,
    sources: NDArray[np.float64],
    receivers: NDArray[np.float64],
    ppw: int,
    fcc: bool,
    reciprocal: bool,
    *,
    wave_band: tuple[int, int] | None = None,
    fmax_hz: int = FMAX,
    compiled: bool = False,
    engine: str = "PFFDTD CPU",
    output_duration_s: float = wave.OUTPUT_S,
) -> BurstResponse:
    duration_s = output_duration_s + wave.LOOKAHEAD_S if wave_band is not None else DURATION
    with np.load(path, allow_pickle=False) as data:
        if wave_band is not None and (
            "design_band_hz" not in data or not np.array_equal(data["design_band_hz"], wave_band)
        ):
            raise ValueError("worker response does not match design_band_hz")
        if (
            not np.array_equal(data["sources"], sources)
            or not np.array_equal(data["receivers"], receivers)
            or not np.array_equal(data["reciprocal"], reciprocal)
        ):
            raise ValueError("point order or excitation direction changed")
        dt = float(data["time_step_s"].item())
        samples = data["samples"]
        fractions = data["energy_fraction"] if not compiled else None
        monitor = data["monitor_energy_fraction"] if compiled else None
    expected = (0.999 if fcc else 0.999 / np.sqrt(3)) / (fmax_hz * ppw)
    if not np.isclose(dt, expected, atol=0, rtol=1e-12):
        raise ValueError("incorrect native time step")
    count = len(receivers) if reciprocal else len(sources)
    checked = monitor if compiled else fractions
    if (
        checked is None
        or checked.shape != (count,)
        or checked.dtype != np.float64
        or not np.all((0 <= checked) & (checked < 1))
    ):
        raise ValueError("invalid per-excitation energy fractions")
    if samples.ndim != 3:
        raise ValueError("expected three point response axes")
    if reciprocal:
        samples = samples.swapaxes(0, 1)
    if (
        samples.shape != (len(sources), len(receivers), int(np.ceil(duration_s / dt)))
        or samples.dtype != np.float64
        or not np.isfinite(samples).all()
        or not np.any(samples, axis=-1).all()
    ):
        raise ValueError("missing, silent or invalid point response")
    return BurstResponse(
        samples,
        dt,
        "reciprocal" if reciprocal else "forward",
        fractions,
        engine=engine,
        monitor_energy_fraction=monitor,
    )


def simulate_burst(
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
    fcc: bool = False,
    all_angles: bool = False,
    compiled_executable: str | Path | None = None,
    precision: Precision = "double",
    cuda_device: int | str | None = None,
    max_branches: int = 8,
    fmax_hz: int = FMAX,
) -> BurstResponse:
    """Run the 1 kHz PFFDTD experiment for omnidirectional points at 343.2 m/s.

    Supply a trusted interpreter and PFFDTD checkout. Both run outside the
    calling environment. Auto excites the smaller endpoint set, sources on
    ties. Output uses the native grid clock and includes the drive waveform.
    Set all_angles to check boundary fits over incidence angle before launch.
    Supply compiled_executable (e.g. fdtd_main_gpu_double.x) to run the
    compiled CUDA/C engine instead of Python CPU.
    """
    response, _ = _simulate(
        shell,
        spec=spec,
        profile=profile,
        source_positions=source_positions,
        receiver_positions=receiver_positions,
        python_executable=python_executable,
        pffdtd_root=pffdtd_root,
        direction=direction,
        ppw=ppw,
        fcc=fcc,
        all_angles=all_angles,
        wave_band=None,
        compiled_executable=compiled_executable,
        precision=precision,
        cuda_device=cuda_device,
        max_branches=max_branches,
        fmax_hz=fmax_hz,
    )
    return response


def simulate_wave_band(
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
    fcc: bool = False,
    all_angles: bool = False,
    design_band_hz: tuple[int, int] = BAND,
    compiled_executable: str | Path | None = None,
    precision: Precision = "double",
    cuda_device: int | str | None = None,
    max_branches: int = 8,
    fmax_hz: int = FMAX,
    duration_s: float = wave.OUTPUT_S,
) -> WaveBandResponse:
    """Run the isolated PFFDTD solver at 343.2 m/s, default passband 400–1800 Hz.

    Fit the exposed surfaces over design_band_hz inside 200–fmax_hz Hz (default
    200–2000 Hz). Reserve 200 Hz at each end for the drive transitions. The
    drive has unit digital gain in the passband and 15 ms latency. This is a
    finite scalar response, without absolute pressure calibration. Points,
    execution direction, compiled CUDA/C binary and the optional all_angles
    boundary check follow simulate_burst.
    """
    wave.validate_fmax_hz(fmax_hz)
    duration_s = wave.validate_duration_s(duration_s)
    wave.passband_hz(design_band_hz, fmax_hz=fmax_hz)
    native, fits = _simulate(
        shell,
        spec=spec,
        profile=profile,
        source_positions=source_positions,
        receiver_positions=receiver_positions,
        python_executable=python_executable,
        pffdtd_root=pffdtd_root,
        direction=direction,
        ppw=ppw,
        fcc=fcc,
        all_angles=all_angles,
        wave_band=design_band_hz,
        compiled_executable=compiled_executable,
        precision=precision,
        cuda_device=cuda_device,
        max_branches=max_branches,
        fmax_hz=fmax_hz,
        output_duration_s=duration_s,
    )
    return WaveBandResponse(
        native.samples,
        native.time_step_s,
        native.direction,
        native.energy_fraction,
        fits,
        design_band_hz=design_band_hz,
        fmax_hz=fmax_hz,
        engine=native.engine,
        monitor_energy_fraction=native.monitor_energy_fraction,
        duration_s=duration_s,
    )


def _validate_compiled_options(
    compiled_executable: str | Path | None,
    precision: Precision,
    cuda_device: int | str | None,
    max_branches: int,
) -> tuple[Path | None, str | None, str]:
    if type(max_branches) is not int or not 1 <= max_branches <= 12:
        raise ValueError("max_branches must be an integer from 1 to 12")
    if not isinstance(precision, str) or precision not in ("double", "single"):
        raise ValueError("precision must be 'double' or 'single'")
    if compiled_executable is None:
        if precision != "double":
            raise ValueError("precision='single' requires compiled_executable")
        if cuda_device is not None:
            raise ValueError("cuda_device requires compiled_executable")
        return None, None, "PFFDTD CPU"
    exe = Path(compiled_executable).resolve()
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f"compiled_executable must be an executable file: {exe}")
    device = cuda_device_spec(cuda_device) if cuda_device is not None else None
    return exe, device, detect_engine_label(exe, precision)


def _simulate(
    shell: CabinShell,
    *,
    spec: CabinSpec,
    profile: MaterialProfile,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    python_executable: str | Path,
    pffdtd_root: str | Path,
    direction: Literal["auto", "forward", "reciprocal"],
    ppw: int,
    fcc: bool,
    all_angles: bool,
    wave_band: tuple[int, int] | None,
    compiled_executable: str | Path | None = None,
    precision: Precision = "double",
    cuda_device: int | str | None = None,
    max_branches: int = 8,
    fmax_hz: int = FMAX,
    output_duration_s: float = wave.OUTPUT_S,
) -> tuple[BurstResponse, dict[str, BoundaryFit]]:
    from .pffdtd_scene import export_scene

    exe, device, engine_label = _validate_compiled_options(
        compiled_executable, precision, cuda_device, max_branches
    )
    required = required_clearance_m(ppw, fcc=fcc, fmax_hz=fmax_hz)
    sources = xyz_rows(source_positions, "source_positions")
    receivers = xyz_rows(receiver_positions, "receiver_positions")
    reciprocal = _use_reciprocity(direction, len(sources), len(receivers))
    upstream = Path(pffdtd_root).resolve() / "python"
    if not (upstream / "fdtd/sim_fdtd.py").is_file():
        raise ValueError("pffdtd_root must point to the upstream checkout")
    # Preserve the venv interpreter symlink. Resolving it selects the system Python.
    command = [str(Path(python_executable).absolute()), "-B", cpu.__file__, "--ppw", str(ppw)]
    if fmax_hz != FMAX:
        command.extend(["--fmax", str(fmax_hz)])
    if wave_band is not None and output_duration_s != wave.OUTPUT_S:
        command.extend(["--duration-s", str(output_duration_s)])
    if wave_band is not None:
        command.extend(["--wave-band", *map(str, wave_band)])
    if fcc:
        command.append("--fcc")
    if reciprocal:
        command.append("--reciprocal")
    if exe is not None:
        command.extend(["--compiled", str(exe), "--precision", precision])
        if device is not None:
            command.extend(["--cuda-device", device])

    with TemporaryDirectory() as folder:
        root = Path(folder)
        export_scene(
            root / "scene.json",
            shell,
            spec=spec,
            source_positions=sources,
            receiver_positions=receivers,
            c0=C0,
        )
        failures = [
            f"{point.role}[{point.index}] gap {point.gap_m} m, "
            f"PPW passing this wall check {point.supported_ppw(fcc=fcc, fmax_hz=fmax_hz) or 'none'}"
            for point in _measure_clearance(shell, sources, receivers)
            if point.gap_m <= required
        ]
        if failures:
            grid = "FCC" if fcc else "Cartesian"
            raise ValueError(
                f"insufficient wall clearance for {grid} at {ppw} PPW, "
                f"each gap must exceed {required} m\n" + "\n".join(failures)
            )
        grids = _write_materials(
            root / "fits",
            profile,
            shell.tags,
            [(ppw, fcc)],
            all_angles=all_angles,
            design_band_hz=wave_band or (BAND[0], fmax_hz),
            max_branches=max_branches,
            fmax_hz=fmax_hz,
        )
        # Keep upstream progress output out of the caller's terminal, retaining failures.
        with (root / "engine.log").open("w+b") as log:
            try:
                subprocess.run(
                    command,
                    cwd=root,
                    env={**os.environ, "PYTHONPATH": str(upstream)},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                log.seek(max(0, log.tell() - 2048))
                detail = log.read().decode(errors="replace").strip()
                raise RuntimeError(
                    f"PFFDTD worker failed (exit {exc.returncode})\n{detail}"
                ) from exc
        response = _read_response(
            root / "response.npz",
            sources,
            receivers,
            ppw,
            fcc,
            reciprocal,
            wave_band=wave_band,
            fmax_hz=fmax_hz,
            compiled=exe is not None,
            engine=engine_label,
            output_duration_s=output_duration_s,
        )
        return response, grids[grid_folder(root / "fits", ppw, fcc)]
