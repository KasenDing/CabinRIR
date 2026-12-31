"""Normal-incidence check for the four-layer headliner of Andrä et al. (2009)."""

import numpy as np
from numpy.typing import NDArray

from cabinrir.materials import Air, JCAModel, PorousStack

# NAG/DAGA 2009, p. 1681, Table 2. Incident side to hard wall, all units SI.
# https://pub.dega-akustik.de/NAG_DAGA_2009/data/articles/000089.pdf#page=3
LAYERS = (
    JCAModel(0.98, 34_000, 1.18, 60e-6, 87e-6, 0.004),  # blanket
    JCAModel(0.80, 3_200_000, 2.56, 6e-6, 24e-6, 0.0008),  # screen
    JCAModel(0.97, 87_000, 2.52, 37e-6, 119e-6, 0.005),  # polyurethane foam
    JCAModel(0.99, 65_000, 1.98, 37e-6, 121e-6, 0.016),  # polycarbodiimide foam
)
FREQUENCIES_HZ = np.array([500, 700, 800, 1000, 2000], dtype=float)


def absorption_bounds(
    layers: tuple[JCAModel, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bound 1 − |R|² over passive rear loads at each of the five frequencies."""
    air = Air()
    # R = (p − Z0 u) / (p + Z0 u). Append the transfer matrix of each
    # successive layer on the right, using the normalized state (p, Z0 u).
    transfer = np.array([[1, -1], [1, 1]], dtype=complex)
    for layer in layers:
        zc, k = layer._waves(FREQUENCIES_HZ, air)
        z = zc / air.z0
        phase = k * layer.thickness
        co, js = np.cos(phase), 1j * np.sin(phase)
        transfer = transfer @ np.array([[co, js * z], [js / z, co]]).transpose(2, 0, 1)

    # R = (a L + b) / (c L + d). The right half-plane Re(L) >= 0 maps
    # to a disk. Its nearest point to zero can be in the interior.
    a, b, c, d = transfer.reshape(-1, 4).T
    scale = 2 * (c * d.conj()).real
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("expected a bounded reflection disk for the lossy lining")
    center = (a * d.conj() + b * c.conj()) / scale
    radius = np.abs(a * d - b * c) / scale
    far = np.abs(center) + radius
    near = np.maximum(np.abs(center) - radius, 0)
    return 1 - far**2, 1 - near**2


def headliner_comparison() -> str:
    """Compare the reported construction with two choices of where the unknown load begins."""
    rigid = PorousStack(LAYERS).absorption(FREQUENCIES_HZ)
    front_min, front_max = absorption_bounds(LAYERS[:2])
    full_min, full_max = absorption_bounds(LAYERS)
    rows = [
        "| Hz | α, rigid wall | α range, load after screen | α range, load after both foams |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for i, hz in enumerate(FREQUENCIES_HZ):
        rows.append(
            f"| {hz:.0f} | {rigid[i]:.4f} | {front_min[i]:.4f}–{front_max[i]:.4f} | "
            f"{full_min[i]:.4f}–{full_max[i]:.4f} |"
        )
    return "\n".join(rows)
