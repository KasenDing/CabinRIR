"""Compare knitted apparel coupons at 50 Pa with a synthetic occupant layer."""

import numpy as np

from cabinrir.materials import JCALModel, JCAModel, MaterialProfile, MikiModel

# I. Salopek Čubrić et al. (2022), Material and Structural Functionalization of Knitted
# Fabrics for Sportswear, https://doi.org/10.3390/ma15093306, §3.2.2 and Tables 2, 4, 6.
# CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Selected measurements
# paired by yarn and structure (SP, SM, ST, DP, DM), converted and summarized below.
# Each yarn has a test area (cm²) and five (mass/area in g/m², mm, L/min) triples.
_KNITS = {
    "Y1 cotton": (
        20,
        (
            (260.38, 1.23, 140.12),
            (287.17, 1.37, 119.72),
            (267.35, 1.54, 206.14),
            (433.40, 1.92, 82.44),
            (430.49, 1.80, 77.14),
        ),
    ),
    "Y2 wool": (
        20,
        (
            (238.19, 0.98, 100.40),
            (281.49, 1.22, 88.20),
            (286.40, 1.85, 193.30),
            (438.49, 2.00, 70.92),
            (453.85, 1.77, 66.20),
        ),
    ),
    "Y3 PAN": (
        20,
        (
            (233.73, 1.22, 78.76),
            (267.36, 1.52, 64.68),
            (250.79, 1.78, 110.66),
            (459.36, 2.28, 56.78),
            (453.15, 2.01, 51.84),
        ),
    ),
    "Y4 wool/PAN": (
        20,
        (
            (234.20, 1.00, 126.18),
            (263.41, 1.24, 108.74),
            (299.42, 1.89, 194.86),
            (471.54, 2.06, 64.90),
            (455.06, 1.76, 74.60),
        ),
    ),
    "Y5 PA": (
        5,
        (
            (92.68, 0.58, 145.88),
            (132.51, 0.77, 130.18),
            (132.51, 1.40, 146.28),
            (231.54, 1.70, 93.92),
            (216.42, 1.44, 91.02),
        ),
    ),
}


def _span(values: np.ndarray, fmt: str) -> str:
    return f"{values.min():{fmt}}–{values.max():{fmt}}"


def knit_comparison(profile: MaterialProfile) -> str:
    """Calculate apparent resistance and resistivity for each coupon before taking ranges."""
    layer = profile.surfaces["occupant"].model
    if not isinstance(layer, (MikiModel, JCAModel, JCALModel)):
        raise ValueError("expected a single porous occupant layer")
    rows = [
        "| Yarn at 50 Pa | Area (cm²) | Mass (kg/m²) | Thickness (mm) | Speed (m/s) "
        "| R (Pa·s/m) | R/h (Pa·s/m²) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for yarn, (area_cm2, samples) in _KNITS.items():
        mass_g_m2, depth_mm, flow_l_min = np.asarray(samples).T
        velocity = (flow_l_min * 1e-3 / 60) / (area_cm2 * 1e-4)
        resistance = 50 / velocity
        apparent = resistance / (depth_mm * 1e-3)
        rows.append(
            f"| {yarn} | {area_cm2} | {_span(mass_g_m2 * 1e-3, '.5f')} | "
            f"{_span(depth_mm, '.2f')} | {_span(velocity, '.3f')} | "
            f"{_span(resistance, '.2f')} | {_span(apparent, ',.0f')} |"
        )
    h, sigma = layer.thickness, layer.flow_resistivity
    rows.append(
        f"| Synthetic occupant (input) | — | — | {h * 1000:g} | — | {sigma * h:g} | {sigma:,.0f} |"
    )
    return "\n".join(rows)
