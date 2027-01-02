"""Omnidirectional PFFDTD point responses on verified cabins using a separate CPU environment."""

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

if TYPE_CHECKING:
    from ..geometry import CabinSpec
    from ..geometry.shell import CabinShell


def _use_reciprocity(direction: str, sources: int, receivers: int) -> bool:
    """Choose one excitation order for all branches, preferring forward on ties."""
    if not isinstance(direction, str) or direction not in ("auto", "forward", "reciprocal"):
        raise ValueError("expected auto, forward or reciprocal direction")
    return direction == "reciprocal" or (direction == "auto" and receivers < sources)


def required_clearance_m(ppw: int, *, fcc: bool) -> float:
    """Exclusive minimum wall gap for the interpolation cube and its neighbor links."""
    if type(ppw) is not int or ppw not in cpu.PPW_VALUES or type(fcc) is not bool:
        raise ValueError("expected 8, 10 or 12 PPW and a boolean fcc flag")
    if fcc:
        return float((2 * np.sqrt(3) + np.sqrt(2)) * C0 / (FMAX * ppw))
    # Use the same physical step as the probes. A Cartesian corner is at
    # most one step away on each axis and a link extends only one axis.
    h = C0 / (FMAX * ppw)
    return hypot(2 * h, h, h)


@dataclass(frozen=True)
class PointClearance:
    """Nearest surface distance in meters, indexed in physical channel order."""

    role: Literal["source", "receiver"]
    index: int
    gap_m: float

    def supported_ppw(self, *, fcc: bool) -> tuple[int, ...]:
        """Resolutions passing the wall check alone, before voxelization."""
        return tuple(p for p in cpu.PPW_VALUES if self.gap_m > required_clearance_m(p, fcc=fcc))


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
    shared nodes must still be checked by the CPU worker.
    """
    from ._cavity import verify_points

    sources, receivers = verify_points(shell, spec, source_positions, receiver_positions, C0)
    return _measure_clearance(shell, sources, receivers)


@dataclass(frozen=True)
class BurstResponse:
    """Native [source, receiver, sample] traces and final energy fraction per excitation."""

    samples: NDArray[np.float64]
    time_step_s: float
    direction: Literal["forward", "reciprocal"]
    energy_fraction: NDArray[np.float64]


@dataclass(frozen=True)
class WaveBandResponse:
    """Scalar point responses for a delayed, band-limited digital impulse.

    Native traces include the resampler lookahead. Both clocks keep physical
    [source, receiver, sample] order. Energy fractions use excitation order.
    Boundary fits are the normalized DEF branches sent to the native solver.
    """

    native_samples: NDArray[np.float64]
    native_time_step_s: float
    direction: Literal["forward", "reciprocal"]
    energy_fraction: NDArray[np.float64]
    boundary_fits: dict[str, BoundaryFit] = field(default_factory=dict, repr=False)
    design_band_hz: tuple[int, int] = BAND
    latency_s: ClassVar[float] = wave.LATENCY_S
    passband_hz: tuple[int, int] = field(init=False, default=wave.PASSBAND_HZ)

    def __post_init__(self) -> None:
        object.__setattr__(self, "passband_hz", wave.passband_hz(self.design_band_hz))
        if any(
            fit.frequency_range_hz != self.design_band_hz for fit in self.boundary_fits.values()
        ):
            raise ValueError("boundary fit does not match design_band_hz")

    def at_rate(self, sample_rate_hz: int) -> NDArray[np.float64]:
        """Return 80 ms of impulse weights at 16 or 48 kHz, including 15 ms latency."""
        return wave.resample(self.native_samples, self.native_time_step_s, sample_rate_hz)


def _write_materials(
    root: Path,
    profile: MaterialProfile,
    tags: Iterable[str],
    clocks: list[tuple[int, bool]],
    *,
    all_angles: bool = False,
    design_band_hz: tuple[int, int] = BAND,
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
            time_step_s=courant / (FMAX * ppw),
            frequency_range_hz=design_band_hz,
            max_reflection_error=ERROR_LIMIT,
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
) -> BurstResponse:
    duration_s = wave.OUTPUT_S + wave.LOOKAHEAD_S if wave_band is not None else DURATION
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
        fractions = data["energy_fraction"]
    expected = (0.999 if fcc else 0.999 / np.sqrt(3)) / (FMAX * ppw)
    if not np.isclose(dt, expected, atol=0, rtol=1e-12):
        raise ValueError("incorrect native time step")
    count = len(receivers) if reciprocal else len(sources)
    if (
        fractions.shape != (count,)
        or fractions.dtype != np.float64
        or not np.all((0 <= fractions) & (fractions < 1))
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
    return BurstResponse(samples, dt, "reciprocal" if reciprocal else "forward", fractions)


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
) -> BurstResponse:
    """Run the 1 kHz CPU experiment for omnidirectional points at 343.2 m/s.

    Supply a trusted interpreter and PFFDTD checkout. Both run outside the
    calling environment. Auto excites the smaller endpoint set, sources on
    ties. Output uses the native grid clock and includes the drive waveform.
    Set all_angles to check boundary fits over incidence angle before launch.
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
) -> WaveBandResponse:
    """Run the isolated CPU solver at 343.2 m/s, default passband 400–1800 Hz.

    Fit the exposed surfaces over design_band_hz inside 200–2000 Hz.
    Reserve 200 Hz at each end for the drive transitions. The grid stays fixed.
    The drive has unit digital gain in the passband and 15 ms latency.
    This is a finite scalar response, without absolute pressure calibration.
    Points, execution direction and the optional all_angles boundary check
    follow simulate_burst. The returned fits retain the selected check.
    """
    wave.passband_hz(design_band_hz)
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
    )
    return WaveBandResponse(
        native.samples,
        native.time_step_s,
        native.direction,
        native.energy_fraction,
        fits,
        design_band_hz=design_band_hz,
    )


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
) -> tuple[BurstResponse, dict[str, BoundaryFit]]:
    from .pffdtd_scene import export_scene

    required = required_clearance_m(ppw, fcc=fcc)
    sources = xyz_rows(source_positions, "source_positions")
    receivers = xyz_rows(receiver_positions, "receiver_positions")
    reciprocal = _use_reciprocity(direction, len(sources), len(receivers))
    upstream = Path(pffdtd_root).resolve() / "python"
    if not (upstream / "fdtd/sim_fdtd.py").is_file():
        raise ValueError("pffdtd_root must point to the upstream checkout")
    # Preserve the venv interpreter symlink. Resolving it selects the system Python.
    command = [str(Path(python_executable).absolute()), "-B", cpu.__file__, "--ppw", str(ppw)]
    if wave_band is not None:
        command.extend(["--wave-band", *map(str, wave_band)])
    if fcc:
        command.append("--fcc")
    if reciprocal:
        command.append("--reciprocal")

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
            f"PPW passing this wall check {point.supported_ppw(fcc=fcc) or 'none'}"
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
            design_band_hz=wave_band or BAND,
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
            root / "response.npz", sources, receivers, ppw, fcc, reciprocal, wave_band=wave_band
        )
        return response, grids[grid_folder(root / "fits", ppw, fcc)]
