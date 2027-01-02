"""Compare changes at two probes as passengers move among three available seats."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cabinrir.geometry import DeviceSpec, load_cabin_spec
from cabinrir.materials import load_material_profile
from cabinrir.rendering import EarlyResponse, FirstOrderDirectivity, early_response

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SEATS = ("D", "FP", "BL", "BM", "BR")
LISTENERS = {"FP": (0.78, 0.38), "BL": (1.58, -0.44), "BR": (1.58, 0.44)}
CENTERS_HZ = (2000, 4000, 8000)
SOURCE = DeviceSpec(position_m=(0.73, -0.38, 0.889), orientation_deg=(0, 0, 180))


def masks(listener: str) -> tuple[tuple[bool, ...], ...]:
    """Leave the driver seat for the mouth. Keep a body at the listener."""
    if listener not in LISTENERS:
        raise ValueError("expected an outboard passenger seat")
    free = [seat for seat in SEATS[1:] if seat != listener]
    return tuple(
        tuple(seat == listener or seat in occupied for seat in SEATS)
        for count in range(4)
        for occupied in combinations(free, count)
    )


def receivers(listener: str) -> tuple[DeviceSpec, ...]:
    """Left then right, 20 mm outside the nominal sides of the head."""
    x, y = LISTENERS[listener]
    return tuple(
        DeviceSpec(position_m=(x, y + dy, 0.942), orientation_deg=(0, 0, 180))
        for dy in (-0.10, 0.10)
    )


def band_power(response: EarlyResponse) -> NDArray[np.float64]:
    """Mean squared transfer by octave, with and without specular body returns."""
    other = np.zeros_like(response.total)
    for path in response.paths:
        if all(hit.tag != "occupant" for hit in path.reflections):
            other += path.transfer
    pressure = np.stack([response.total, other]).reshape(2, len(CENTERS_HZ), -1)
    return np.mean(np.abs(pressure) ** 2, axis=-1)


def ranges_db(power: NDArray[np.float64]) -> NDArray[np.float64]:
    """Ranges across cases for left, right and the paired left-minus-right levels."""
    if not np.isfinite(power).all() or np.any(power < 0):
        raise ValueError("expected finite nonnegative powers")
    # A silent state makes only the affected comparisons undefined. Take
    # the ear difference within each case before finding either extreme.
    left, right = 10 * np.log10(np.where(power > 0, power, np.nan)).swapaxes(0, 1)
    return np.ptp(np.stack((left, right, left - right), axis=1), axis=0)


def compare(listener: str, order: int, *, omni: bool = False) -> str:
    from cabinrir.geometry.interior import build_cabin

    spec = load_cabin_spec(CONFIGS / "vehicles/sedan.json")
    profile = load_material_profile(CONFIGS / "materials/illustrative_cabin.json")
    probes = receivers(listener)
    gain = None if omni else FirstOrderDirectivity().gain
    # Equal-width bins within each octave. Sample the complex transfer directly.
    midpoints = (np.arange(512) + 0.5) / 512
    frequencies = np.outer(CENTERS_HZ, (1 + midpoints) / np.sqrt(2)).ravel()
    pattern = "omnidirectional" if omni else "forward cardioid"
    lines = [f"D to {listener}, {pattern}, through order {order}", "Other passengers | Paths L / R"]
    powers = []
    for mask in masks(listener):
        case = replace(spec, occupants=replace(spec.occupants, occupant_mask=mask))
        shell = build_cabin(case, occupants=True, seed=19)
        pair = []
        counts = []
        for receiver in probes:
            response = early_response(
                shell,
                spec=case,
                profile=profile,
                source=SOURCE,
                receiver=receiver,
                frequencies_hz=frequencies,
                source_gain=gain,
                max_order=order,
            )
            pair.append(band_power(response))
            counts.append(len(response.paths))
        extra = [s for s, present in zip(SEATS, mask, strict=True) if present and s != listener]
        lines.append(f"{'+'.join(extra) or 'None'} | {counts[0]} / {counts[1]}")
        powers.append(pair)

    values = np.asarray(powers)
    all_seats = ranges_db(values)
    one = ranges_db(values[1:4])
    lines.append(
        "\nLevel range (dB) | Hz | All eight | One passenger | All eight without body returns"
    )
    for i, ear in enumerate(("Left", "Right", "Left minus right")):
        for j, hz in enumerate(CENTERS_HZ):
            row = (all_seats[i, 0, j], one[i, 0, j], all_seats[i, 1, j])
            cells = [f"{v:.4f}" if np.isfinite(v) else "silent" for v in row]
            lines.append(f"{ear} | {hz} | " + " | ".join(cells))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listener", choices=tuple(LISTENERS), help="fixed listener seat")
    parser.add_argument(
        "--omni", action="store_true", help="replace the cardioid with a point monopole"
    )
    parser.add_argument(
        "--order", type=int, choices=(2, 3), default=3, help="maximum reflection order"
    )
    args = parser.parse_args()
    print(compare(args.listener, args.order, omni=args.omni))
