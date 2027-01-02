"""Bipolar point drive and signed modal contributions in a rigid MPV."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from _box_response import relative_error
from archive.check_room_modes import check_lossless, measure
from check_pffdtd import reciprocity_db
from scipy.signal import find_peaks

from cabinrir.solvers import _pffdtd_cpu as cpu

if TYPE_CHECKING:
    from archive.check_cabin_modes import Cavity


def check_projection(
    traces: np.ndarray, hz: np.ndarray, coupling: np.ndarray, dt: float, h: float, cells: int
) -> tuple[float, float, float]:
    """Check signed receiver contributions against the discrete bipolar solution."""
    if (
        hz.shape != (3,)
        or coupling.shape != hz.shape
        or traces.shape[:1] != hz.shape
        or type(cells) is not int
        or cells <= 0
        or not 0 < h < np.inf
        or not 0 < dt < np.inf
        or not np.all((hz > 0) & (hz < 0.5 / dt))
    ):
        raise ValueError("expected three modes on the interior grid")
    measured, residual = measure(traces, dt)
    mismatch = float(abs(measured - hz).max())
    if mismatch > 1e-7:
        raise ValueError("frequency disagrees with the MPV eigenproblem")
    # Unit mean-square fields have squared Euclidean norm equal to the cell count.
    theta = 2 * np.pi * dt * hz[:, None]
    gain = (cpu.C0 * dt / h) ** 2 / h * coupling[:, None] / cells
    ticks = np.arange(1, traces.shape[1])
    expected = np.zeros(traces.shape)
    expected[:, 1:] = gain * np.cos((ticks - 0.5) * theta) / np.cos(theta / 2)
    error = max(relative_error(a, b) for a, b in zip(expected, traces, strict=True))
    if error > 1e-8:
        raise ValueError("incorrect signed pressure trace")
    return mismatch, residual, error


def peak_list(signal: np.ndarray, dt: float, ms: int) -> str:
    """List local maxima in the close-pair neighborhood, without a separation rule."""
    if (
        signal.ndim != 1
        or signal.dtype.kind not in "fiu"
        or not np.isfinite(signal).all()
        or not 0 < dt < 1 / 320
        or ms not in (60, 85)
        or signal.size * dt < ms / 1000
    ):
        raise ValueError("expected a complete native measurement window")
    t = dt * np.arange(signal.size)
    keep = t < ms / 1000
    hz = np.linspace(145, 160, 1501)
    kernel = np.exp(-2j * np.pi * np.outer(hz, t[keep]))
    power = abs(kernel @ signal[keep]) ** 2
    indices, _ = find_peaks(power)
    return ", ".join(f"{v:.2f}" for v in hz[indices]) or "none"


def probe(cavity: Cavity, points: np.ndarray, state: str) -> str:
    """Run a rigid copy of the same links in both physical directions."""
    from fdtd.sim_mats import SimMats

    root = Path.cwd()
    grid, scene, dt = cavity.grid, cavity.scene, cavity.dt
    # A negative material index selects PFFDTD's rigid update at every wall node.
    scene.mat_bn.fill(-1)
    scene.save(root)
    SimMats(root).package({}, [], root)
    values = cavity.modes.sample(points)
    if not np.isfinite(values).all():
        raise ValueError("both points need a complete interior stencil")
    cells = cavity.fields.shape[0]
    projection = np.ascontiguousarray(cavity.fields.T / cells)
    # The engine loader expresses this same grid at its 2 kHz reference.
    ppw = round(cpu.C0 / (grid.h * cpu.FMAX))
    signals = []
    errors = []
    for s, r in ((0, 1), (1, 0)):
        com = cpu.prepare_points(grid, scene, points[s], points[[r]], fcc=False)
        com.prepare_source_signals(0.085, sig_type="impulse")
        com.in_sigs[:, 1] = -com.in_sigs[:, 0]
        eng = cpu.load_engine(com, ppw, False, [], {}, energy_on=True)
        traces = np.empty((3, eng.Nt))
        for n in range(eng.Nt):
            traces[:, n] = projection @ eng.u1[cavity.inside]
            eng.run_steps(n, 1)
        if np.any(eng.u0[~cavity.inside]) or np.any(eng.u1[~cavity.inside]):
            raise ValueError("nonzero exterior pressure")
        traces *= values[r, :, None]
        drift = check_lossless(eng)
        errors.append(
            (*check_projection(traces, cavity.hz, values[s] * values[r], dt, grid.h, cells), drift)
        )
        signals.append(cpu.receiver_signals(eng))
        if s == 0:
            pair = traces[:2].sum(axis=0)
    reciprocal = reciprocity_db(signals[0][None], signals[1][None])
    results = " | ".join(f"{v:.3e}" for v in np.max(errors, axis=0))
    windows = " | ".join(peak_list(x, dt, ms) for x in (pair, signals[0][0]) for ms in (85, 60))
    return f"| {state} | {grid.h:.5f} | {results} | {reciprocal:.2f} | {windows} |"
