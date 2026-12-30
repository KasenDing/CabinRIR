"""Separate numerical dispersion and trilinear coupling for plane waves in the overlap."""

from __future__ import annotations

import argparse
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cabinrir.solvers._arrays import finite_numbers
from cabinrir.solvers._pffdtd_cpu import C0, FMAX

FREQUENCIES_HZ = np.arange(1200, 1801, 12.5)
DIRECTIONS = ("axis", "face", "body")
RESOLUTIONS = (8, 10, 12)


def wave_vectors(ppw: int, *, fcc: bool) -> NDArray[np.float64]:
    """Return the first propagating branch in rad/m, indexed by direction, Hz bin and XYZ."""
    if type(ppw) is not int or ppw not in RESOLUTIONS or type(fcc) is not bool:
        raise ValueError("expected 8, 10 or 12 PPW and a boolean fcc flag")
    h = C0 / (FMAX * ppw)
    courant = 0.999 if fcc else 0.999 / np.sqrt(3)
    dt = courant * h / C0
    target = (2 * np.sin(np.pi * FREQUENCIES_HZ * dt) / courant) ** 2

    # q is the phase per nonzero component. Along a face diagonal the
    # FCC spatial symbol reduces to 4 - (1 + cos q)^2.
    if fcc:
        q = np.stack(
            [
                2 * np.arcsin(np.sqrt(target) / 2),
                np.arccos(np.sqrt(4 - target) - 1),
                np.arcsin(np.sqrt(target / 3)),
            ]
        )
    else:
        q = 2 * np.arcsin(np.sqrt(target / (4 * np.arange(1, 4)[:, None])))
    axes = np.tri(3)
    return q[:, :, None] * axes[:, None, :] / h


def coupling(k: ArrayLike, fraction: ArrayLike, spacing_m: float) -> NDArray[np.complex128]:
    """Source projection relative to an exact point. Conjugate it for receiver sampling."""
    vectors = finite_numbers(k, "k")
    a = finite_numbers(fraction, "fraction")
    if not vectors.size or vectors.shape[-1:] != (3,):
        raise ValueError("k must contain XYZ wave vectors in rad/m")
    if a.shape != (3,) or not np.all((0 <= a) & (a <= 1)):
        raise ValueError("fraction must be three coordinates within [0, 1]")
    if (
        not isinstance(spacing_m, Real)
        or isinstance(spacing_m, bool)
        or not 0 < spacing_m <= np.finfo(float).max
    ):
        raise ValueError("spacing_m must be a positive finite cube edge length")
    phase = vectors * float(spacing_m)
    return np.prod((1 - a) * np.exp(-1j * a * phase) + a * np.exp(1j * (1 - a) * phase), axis=-1)


def report(*, all_bins: bool = False) -> str:
    """Report independent spatial gains in dB and excess wavenumber on each grid."""
    rows = [
        "| Grid | PPW | Direction | Hz | Excess (rad/m) | Node (dB) | Mid (dB) | S (dB) | R (dB) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fcc in (False, True):
        label = "FCC" if fcc else "Cartesian"
        for ppw in RESOLUTIONS:
            k = wave_vectors(ppw, fcc=fcc)
            edge = (2 if fcc else 1) * C0 / (FMAX * ppw)
            excess = np.linalg.norm(k, axis=-1) - 2 * np.pi * FREQUENCIES_HZ / C0
            node = coupling(k, (0, 0, 0), edge)
            mid = coupling(k, (0.5, 0.5, 0.5), edge)
            source = coupling(k, (0.2, 0.4, 0.6), edge)
            receiver = coupling(k, (0.75, 0.25, 0.5), edge).conj()
            gains = 20 * np.log10(np.abs([node, mid, source, receiver]))
            bins = range(len(FREQUENCIES_HZ)) if all_bins else [-1]
            for i, name in enumerate(DIRECTIONS):
                for j in bins:
                    levels = " | ".join(f"{v:.3f}" for v in gains[:, i, j])
                    rows.append(
                        f"| {label} | {ppw} | {name} | {FREQUENCIES_HZ[j]:g} | "
                        f"{excess[i, j]:.6f} | {levels} |"
                    )
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-bins", action="store_true", help="show all 49 bins per direction")
    args = parser.parse_args()
    print(report(all_bins=args.all_bins))
