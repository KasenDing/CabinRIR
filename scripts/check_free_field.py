"""Measure native point transfer in the pinned CPU engine before any grid-face return."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu

DURATION = 0.0035
FREQUENCIES = np.arange(400, 1801, 12.5)
SIGMA_S = 0.00016
SUPPORT_S = 12 * SIGMA_S


def gaussian(t: np.ndarray) -> np.ndarray:
    """Evaluate the causal pulse before normalizing on the excitation clock."""
    x = np.exp(-0.5 * (t / SIGMA_S - 6) ** 2)
    return np.where((0 <= t) & (t <= SUPPORT_S), x, 0.0)


def pulse(t: np.ndarray) -> np.ndarray:
    """A unit-sum Gaussian of finite support on the native clock."""
    x = gaussian(t)
    return x / x.sum()


def check_support(
    shape: np.ndarray, sources: np.ndarray, receivers: np.ndarray, steps: int
) -> None:
    """Both stencils move at most one index per coordinate in a time step."""

    def distances(ids: np.ndarray) -> np.ndarray:
        indices = np.array(np.unravel_index(ids.ravel(), shape))
        return np.r_[indices.min(axis=1) - 1, shape - 2 - indices.max(axis=1)]

    a, b = distances(sources), distances(receivers)
    if min(a.min(), b.min()) <= 0 or (a + b).min() < steps:
        raise ValueError("a grid face could affect the measured response")


def transfer(
    t: np.ndarray, drive: np.ndarray, pressure: np.ndarray, distances_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return Y/X relative to the outgoing Green function and sensitivity to truncation."""
    if distances_m.ndim != 1 or pressure.shape != (distances_m.size, t.size):
        raise ValueError("expected one pressure record per distance")
    if not np.all(np.isfinite(distances_m) & (distances_m > 0)):
        raise ValueError("expected positive, finite distances")
    kernel = np.exp(-2j * np.pi * t[:, None] * FREQUENCIES)
    spectrum = drive @ kernel
    tail = t > DURATION - 0.00035
    if not tail.any() or np.any(drive[tail]) or not np.all(np.abs(spectrum) > 0.19):
        raise ValueError("invalid support or weak drive")
    r = distances_m[:, None]
    expected = spectrum * np.exp(-2j * np.pi * r * FREQUENCIES / cpu.C0) / (4 * np.pi * r)
    ratio = (pressure @ kernel) / expected
    change = np.max(np.abs((pressure[:, tail] @ kernel[tail]) / expected), axis=1)
    return ratio, change


def compare(
    t: np.ndarray, drive: np.ndarray, pressure: np.ndarray, distances_m: np.ndarray
) -> tuple[np.ndarray, float]:
    """Check the regression envelope for the direct paths."""
    ratio, changes = transfer(t, drive, pressure, distances_m)
    change = changes.max()
    if not np.isfinite(ratio).all() or not change < 1e-5:
        raise ValueError("nonfinite or window-sensitive transfer")
    # Regression limits for these synthetic paths on the coarsest grids.
    if np.max(np.abs(ratio - 1)) > 0.30 or np.max(np.abs(np.angle(ratio))) > 0.16:
        raise ValueError("free-field level or phase outside the reference envelope")
    return ratio, float(change)


def write_air(grid: Any, fcc: bool) -> SimpleNamespace:
    """Use the upstream exterior faces with zero interior boundary nodes and materials."""
    import h5py

    ids = np.empty(0, dtype=np.int64)
    with h5py.File("vox_out.h5", "w") as file:
        for key in ("Nx", "Ny", "Nz", "xv", "yv", "zv"):
            file[key] = getattr(grid, key)
        file["bn_ixyz"] = ids
        file["adj_bn"] = np.empty((0, 12 if fcc else 6), dtype=bool)
        file["mat_bn"] = np.empty(0, dtype=np.int8)
        file["saf_bn"] = np.empty(0)
    with h5py.File("sim_mats.h5", "w") as file:
        file["Nmat"] = 0
        file["Mb"] = np.empty(0, dtype=np.int8)
    return SimpleNamespace(bn_ixyz=ids)


def record(
    grid: Any,
    com: Any,
    x: np.ndarray,
    ppw: int,
    fcc: bool,
    *,
    materials: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Run one Gaussian excitation with the specified boundary branches."""
    check_support(grid.Nxyz, com.in_ixyz, com.out_ixyz, len(x))
    com.prepare_source_signals(DURATION, sig_type="impulse")
    # Retain the engine's source volume and corner weights.
    com.in_sigs[:] = com.in_sigs[:, :1] * x
    branches = materials or {}
    eng = cpu.load_engine(com, ppw, fcc, list(branches), branches, energy_on=True)
    # The pinned energy diagnostic needs the previous field rebound on each step.
    for n in range(len(x)):
        eng.run_steps(n, 1)
    first = int(np.flatnonzero(x)[-1]) + 1
    if branches:
        cpu.check_energy(eng.H_tot, eng.E_lost, eng.E_in, first)
        if eng.E_lost[-1] <= 0:
            raise ValueError("expected a dissipative boundary")
    else:
        cpu.check_balance(eng.H_tot, eng.E_lost, eng.E_in, first)
    return cpu.receiver_signals(eng)


def wave_pulses(t: np.ndarray, captures: np.ndarray, rate: int) -> np.ndarray:
    """Apply the native drive to the captured pulses, then convert the clock."""
    from cabinrir.solvers import _wave_signal as wave

    dt = t[1] - t[0]
    drive = wave.drive(dt)
    pad_to = int(np.ceil((wave.OUTPUT_S + wave.LOOKAHEAD_S) / dt))
    filtered = np.zeros((*captures.shape[:2], pad_to))
    for index in np.ndindex(captures.shape[:2]):
        full = np.convolve(captures[index], drive)
        filtered[index][: full.size] = full
    return wave.resample(filtered, dt, rate)


def geometric_pulses(distances_m: np.ndarray, rate: int) -> np.ndarray:
    """Render the physical Gaussian and each path's spreading on the output clock."""
    from cabinrir.rendering import _early_signal as early
    from cabinrir.rendering.direct import _transfer

    x = pulse(np.arange(int(np.ceil(rate * DURATION))) / rate)
    high = np.empty((*distances_m.shape, round(early.OUTPUT_S * rate) + x.size - 1))
    for index in np.ndindex(distances_m.shape):
        r = distances_m[index]
        delay = r / cpu.C0
        path = _transfer(early.frequencies_hz(), r, delay, 1, 1)
        high[index] = np.convolve(early.synthesize(path, delay, r, rate), x)
    return high


def spectrum(samples: np.ndarray, rate: int) -> np.ndarray:
    """Zero-pad beyond the full linear convolution. Every other bin is 12.5 Hz."""
    nfft = round(0.160 * rate)
    if samples.shape[-1] > nfft:
        raise ValueError("insufficient FFT length")
    bins = np.rint(FREQUENCIES * nfft / rate).astype(int)
    return np.fft.rfft(samples, n=nfft)[..., bins]


def output_check(
    t: np.ndarray,
    forward: np.ndarray,
    reverse: np.ndarray,
    distances_m: np.ndarray,
    native: np.ndarray,
    rate: int,
) -> str:
    """Check both production filters and one coherent split on the recorded pulse."""
    from cabinrir.solvers.crossover import combine_bands

    short = np.where(t > DURATION - 0.00035, 0, forward)
    captures = np.concatenate((forward, reverse, short))
    low, back, truncated = np.split(wave_pulses(t, captures, rate), 3)
    high = geometric_pulses(distances_m, rate)
    padding = high.shape[-1] - low.shape[-1]
    combined, latency = combine_bands(
        np.pad(np.concatenate((low, back)), ((0, 0), (0, 0), (0, padding))),
        np.concatenate((high, high)),
        sample_rate_hz=rate,
        crossover_hz=1500,
        wave_delay_samples=0,
    )
    front, reversed_mix = np.split(combined, 2)
    reciprocal = np.linalg.norm(front - reversed_mix, axis=-1) / np.linalg.norm(front, axis=-1)

    r = distances_m[..., None]
    omega = 2j * np.pi * FREQUENCIES
    excitation = pulse(t) @ np.exp(-t[:, None] * omega)
    reference = excitation * np.exp(-omega * (r / cpu.C0 + 0.015)) / (4 * np.pi * r)

    def relative(samples: np.ndarray) -> np.ndarray:
        return spectrum(samples, rate) / reference

    added = np.max(abs(relative(low) - native.reshape(reference.shape)))
    tail = np.max(abs(relative(low - truncated)))
    geometric = np.max(abs(relative(high) - 1))
    hybrid = (relative(front) * np.exp(omega * latency / rate))[..., FREQUENCIES >= 1200]
    error = np.max(abs(hybrid - 1))
    phase = np.max(abs(np.angle(hybrid)))
    # Adjacent changes relative to ideal propagation, at 12.5 Hz spacing.
    if not np.all(np.abs(hybrid) > 0):
        raise ValueError("missing pressure through the overlap")
    step = hybrid[..., 1:] / hybrid[..., :-1]
    db_step = np.max(abs(20 * np.log10(abs(step))))
    phase_step = np.max(abs(np.angle(step)))
    if not (latency == round(0.008 * rate) and added < 1e-4 and tail < 1e-5 and geometric < 1e-4):
        raise ValueError(f"filter or clock error {latency=} {added=} {tail=} {geometric=}")
    if not (db_step < 0.2 and phase_step < 0.01):
        raise ValueError("abrupt level or phase step in the crossover")
    if not (error < 0.19 and phase < 0.08 and reciprocal.max() < 0.01):
        raise ValueError("crossover outside the direct-path reference envelope")
    return (
        f"{rate} | {latency} | {added:.2e} | {tail:.2e} | {geometric:.2e} | "
        f"{error:.6f} | {phase:.6f} | {db_step:.4f} | {phase_step:.5f} | {reciprocal.max():.2e} |"
    )


def air_setup(ppw: int, fcc: bool) -> tuple[Any, SimpleNamespace, np.ndarray, np.ndarray, int]:
    """Prepare a face-isolated grid and the original native drive."""
    from fdtd.sim_consts import SimConsts
    from voxelizer.cart_grid import CartGrid

    sim = SimConsts(Tc=20, rh=50, fmax=cpu.FMAX, PPW=ppw, fcc=fcc)
    cpu.check_clock(sim, ppw, fcc)
    t = np.arange(int(np.ceil(DURATION / sim.Ts))) * sim.Ts
    x = pulse(t)
    # Even origin index on both grids. Allow two wavelengths plus a stencil margin.
    offset = 2 * int(np.ceil((len(t) + 2 * ppw + 10) / 4))
    grid = CartGrid(h=sim.h, offset=float(offset), bmin=np.zeros(3), bmax=np.zeros(3), fcc=fcc)
    sim.save(Path.cwd())
    grid.save(Path.cwd())
    return grid, write_air(grid, fcc), t, x, offset


def corner_ratio(vectors: np.ndarray, h: float, fraction: float) -> np.ndarray:
    """Compare a trilinear Green sum at both endpoints with exact point propagation."""
    if not 0 <= fraction <= 1:
        raise ValueError("expected a cell fraction between zero and one")
    if (
        not np.isfinite(h)
        or h <= 0
        or vectors.ndim != 2
        or vectors.shape[1] != 3
        or not vectors.size
        or not np.isfinite(vectors).all()
        or not np.allclose(vectors, h * np.rint(vectors / h), atol=1e-14, rtol=0)
    ):
        raise ValueError("expected fixed vectors spanning whole grid intervals")
    # Generate ideal Cartesian weights independently of the engine. The common
    # shift cancels in the direct vector but changes both sets of weights.
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    weights = np.prod(np.where(corners, fraction, 1 - fraction), axis=1)
    offsets = h * (corners[None, :, :] - corners[:, None, :])
    r = np.linalg.norm(vectors, axis=1)[:, None, None, None]
    d = np.linalg.norm(vectors[:, None, None, :] + offsets, axis=-1)[..., None]
    if np.any(d == 0):
        raise ValueError("source and receiver cubes must be disjoint")
    k = 2 * np.pi * FREQUENCIES / cpu.C0
    relative = (r / d) * np.exp(-1j * k * (d - r))
    return np.einsum("i,j,pijf->pf", weights, weights, relative)


def subcell_errors(measured: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Maxima of total, corner and residual complex errors in the overlap."""
    if (
        measured.shape != reference.shape
        or measured.ndim != 2
        or measured.shape[1] != FREQUENCIES.size
        or not measured.size
        or not np.isfinite(measured).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("expected finite matched path spectra")
    errors = np.stack([measured - 1, reference - 1, measured - reference])
    return np.max(np.abs(errors[..., FREQUENCIES >= 1200]), axis=(1, 2))


def subcell_probe(ppw: int) -> str:
    """Shift fixed axial and diagonal paths together on a Cartesian grid."""
    grid, air, t, x, _ = air_setup(ppw, False)
    vectors = 0.1716 * np.array([[2, 0, 0], [1, 1, 1]])
    distances = np.linalg.norm(vectors, axis=1)
    rows = []
    overlap = FREQUENCIES >= 1200
    baseline = None
    for fraction in (0.0, 0.25, 0.5, 0.75):
        source = np.full(3, fraction * grid.h)
        com = cpu.prepare_points(grid, air, source, source + vectors, fcc=False)
        pressure = record(grid, com, x, ppw, False)
        ratio, change = compare(t, x, pressure, distances)
        corners = corner_ratio(vectors, grid.h, fraction)
        current = ratio[:, overlap]
        if baseline is None:
            baseline = current
        shift = np.max(np.abs(current - baseline))
        phase = np.max(np.abs(np.angle(current * baseline.conj())))
        total, interp, residual = subcell_errors(ratio, corners)
        rows.append(
            f"| {ppw} | {fraction:g} | {total:.6f} | {interp:.6f} | "
            f"{residual:.6f} | {shift:.6f} | {phase:.6f} | {change:.2e} |"
        )
    return "\n".join(rows)


def probe(ppw: int, fcc: bool, *, crossover: bool = False) -> str:
    """Run two source and six reciprocal excitations in an isolated directory."""
    grid, air, t, x, offset = air_setup(ppw, fcc)
    sources = np.array([[0, 0, 0], [0.007, -0.004, 0.003]])
    directions = np.array([[1, 0, 0], [2, 0, 0], [1, 1, 0], [1, 1, 1]])
    nodes = grid.xv[offset + ppw * directions]
    if not np.allclose(nodes, 0.1716 * directions, atol=1e-14, rtol=0):
        raise ValueError("grid changed the physical node positions")
    receivers = np.vstack([nodes, [0.1505, 0.024, -0.035], [0.296, 0.152, 0.065]])

    def excite(source: np.ndarray, monitors: np.ndarray) -> np.ndarray:
        com = cpu.prepare_points(grid, air, source, monitors, fcc=fcc)
        return record(grid, com, x, ppw, fcc)

    forward = np.stack([excite(s, receivers) for s in sources])
    reverse = np.stack([excite(r, sources) for r in receivers], axis=1)
    residual = np.linalg.norm(forward - reverse, axis=-1) / np.linalg.norm(forward, axis=-1)
    if not np.all(residual < 0.01):
        raise ValueError("reciprocity error reached -40 dB")
    distances = np.linalg.norm(sources[:, None, :] - receivers, axis=-1)
    ratio, change = compare(t, x, forward.reshape(-1, len(t)), distances.ravel())
    error = np.max(np.abs(ratio - 1))
    phase = np.max(np.abs(np.angle(ratio)))
    grid_name = "FCC" if fcc else "Cartesian"
    native_row = (
        f"| {grid_name} | {ppw} | {error:.6f} | {phase:.6f} | "
        f"{20 * np.log10(abs(ratio[1, -1])):+.4f} | {change:.2e} | {residual.max():.2e} |"
    )
    if not crossover:
        return native_row
    rows = [native_row]
    for rate in (16000, 48000):
        result = output_check(t, forward, reverse, distances, ratio, rate)
        rows.append(f"| {grid_name} | {ppw} | {result}")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppw", type=int, nargs="+", choices=cpu.PPW_VALUES, default=[8])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--subcell", action="store_true", help="shift two Cartesian paths within a cell"
    )
    mode.add_argument("--crossover", action="store_true", help="also check both output clocks")
    args = parser.parse_args()
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    for resolution in sorted(set(args.ppw)):
        if args.subcell:
            with cpu.scratch_directory():
                print(subcell_probe(resolution), flush=True)
            continue
        for use_fcc in (False, True):
            with cpu.scratch_directory():
                print(probe(resolution, use_fcc, crossover=args.crossover), flush=True)
