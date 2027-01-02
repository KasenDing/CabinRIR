"""Check Cartesian receiver gradients against an outgoing spherical wave."""

import argparse
import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np

from archive import check_free_field as free
from cabinrir.solvers import _pffdtd_cpu as cpu
from cabinrir.solvers.wave_gradient import _centered_gradient, _probes

# Two axial ranges, a body diagonal and two off-grid paths from the origin, in meters.
RECEIVERS = np.array(
    [[0.1716, 0, 0], [0.3432, 0, 0], [0.1716] * 3, [0.1505, 0.024, -0.035], [0.296, 0.152, 0.065]]
)


def compare(
    t: np.ndarray, drive: np.ndarray, pressure: np.ndarray, vectors: np.ndarray, h: float
) -> tuple[float, float, float, float]:
    """Maxima over paths and frequencies relative to the exact gradient magnitude."""
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not len(vectors):
        raise ValueError("expected source-to-receiver vectors")
    r = np.linalg.norm(vectors, axis=1)
    if not (h > 0 and np.all(r > h)) or pressure.shape != (7 * len(r), len(t)):
        raise ValueError("expected seven probe traces per receiver beyond one grid step")
    probes = pressure.reshape(len(r), 7, len(t))
    free.compare(t, drive, probes[:, 0], r)  # Check the drive and center pressure first.
    gradient = _centered_gradient(probes, h)
    kernel = np.exp(-2j * np.pi * np.outer(t, free.FREQUENCIES))
    kernel /= drive @ kernel
    measured = gradient @ kernel
    tail = t > free.DURATION - 0.00035
    change = gradient[..., tail] @ kernel[tail]

    k = 2 * np.pi * free.FREQUENCIES / cpu.C0

    def green(distance: np.ndarray) -> np.ndarray:
        d = distance[..., None]
        return np.exp(-1j * k * d) / (4 * np.pi * d)

    unit = (vectors / r[:, None])[..., None]
    radial = -(1 / r[:, None] + 1j * k) * green(r)
    exact = unit * radial[:, None, :]
    transverse = measured - unit * np.sum(unit * measured, axis=1, keepdims=True)

    # Isolate the approximation from differencing exact pressures, independent of probe order.
    plus = np.linalg.norm(vectors[:, None, :] + h * np.eye(3), axis=2)
    minus = np.linalg.norm(vectors[:, None, :] - h * np.eye(3), axis=2)
    centered = (green(plus) - green(minus)) / (2 * h)

    def peak(error: np.ndarray) -> float:
        return float(np.max(np.linalg.norm(error, axis=1) / abs(radial)))

    error, stencil = peak(measured - exact), peak(centered - exact)
    leakage, sensitivity = peak(transverse), peak(change)
    # Regression envelope for the five paths at 8, 10 and 12 PPW.
    if not (error < 0.2 and stencil < 0.1 and leakage < 0.01 and sensitivity < 1e-5):
        raise ValueError(
            f"gradient outside reference envelope: {error=} {stencil=} {leakage=} {sensitivity=}"
        )
    return error, stencil, leakage, sensitivity


def probe(ppw: int) -> str:
    """Record all 35 monitors with one forward excitation on the native clock."""
    grid, air, t, drive, _ = free.air_setup(ppw, False)
    points = _probes(RECEIVERS, grid.h)
    com = cpu.prepare_points(grid, air, np.zeros(3), points, fcc=False)
    pressure = free.record(grid, com, drive, ppw, False)
    error, stencil, leakage, change = compare(t, drive, pressure, RECEIVERS, grid.h)
    return f"| {ppw} | {error:.6f} | {stencil:.6f} | {leakage:.6f} | {change:.2e} |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ppw", nargs="+", type=int, choices=cpu.PPW_VALUES, default=cpu.PPW_VALUES
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("PFFDTD requires Python assertions")
    rows = []
    for resolution in sorted(set(args.ppw)):
        with cpu.scratch_directory():
            rows.append(probe(resolution))
    print(
        "| PPW | Vector error | Exact-pressure difference error | Transverse fraction | Tail sensitivity |"
    )
    print("| ---: | ---: | ---: | ---: | ---: |")
    print(*rows, sep="\n")
