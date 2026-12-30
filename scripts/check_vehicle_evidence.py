"""Regenerate the tables in docs/context/VEHICLE_CHECKS.md without external data."""

import argparse
from pathlib import Path

from cabinrir.geometry import load_cabin_spec

VEHICLES = Path(__file__).resolve().parents[1] / "configs/vehicles"


def _channels(layout: str | tuple) -> int:
    return int(layout.removesuffix("ch")) if isinstance(layout, str) else len(layout)


def compare(label: str, model: float, reference: float | None) -> str:
    """Report magnitude and signed relative difference for a positive reference."""
    if reference is None:
        return f"| {label} | {model:g} | unavailable | — | — |"
    if reference <= 0:
        raise ValueError("a relative comparison requires a positive reference")
    delta = model - reference
    return f"| {label} | {model:g} | {reference:g} | {abs(delta):g} | {delta / reference:+.2%} |"


def published_dimensions() -> str:
    """Nominal shoulder room, row spacing and channel counts. Sources are listed with the tables."""
    suv = load_cabin_spec(VEHICLES / "suv.json")
    mpv = load_cabin_spec(VEHICLES / "mpv_3row.json")
    pickup = load_cabin_spec(VEHICLES / "pickup.json").interior
    if pickup is None or pickup.row_sizes != (2, 3):
        raise ValueError("the crew cab comparison requires two front and three rear seats")
    # Compare the row references before individual seat adjustments.
    pitch = pickup.row2_x - pickup.row1_x
    crew_pitch = (2361.0 - 1467.0) / 1000  # GM drawing ANC32358.5, CK 100 43, mm
    front, rear = pickup.seat_rows_y
    crew_span = 910.0 / 1000  # GM drawings ANC32358.3 and ANC32358.4, outboard H-points, mm
    layout, devices = mpv.interior, mpv.transducers
    if layout is None or devices is None:
        raise ValueError("the MPV comparison requires an interior and transducers")
    width = suv.envelope.cabin_width_shoulder
    rows = [
        "| Quantity | Preset | Published | Absolute difference | Relative difference |",
        "| --- | ---: | ---: | ---: | ---: |",
        compare("SUV vs Rogue front shoulder room (m)", width, 56.6 * 0.0254),
        compare("SUV vs Rogue second-row shoulder room (m)", width, 55.9 * 0.0254),
        compare("Pickup vs GM crew cab longitudinal H-point spacing (m)", pitch, crew_pitch),
        compare("Pickup vs GM front outboard span (m)", front[-1] - front[0], crew_span),
        compare("Pickup vs GM rear outboard span (m)", rear[-1] - rear[0], crew_span),
        compare("MPV rows", layout.num_rows, 3),
        compare("MPV seats", sum(layout.row_sizes), 8),
        compare("MPV built-in speaker channels", _channels(devices.speaker_layout), 6),
        compare("MPV microphone channels", _channels(devices.mic_array_layout), 14),
    ]
    return "\n".join(rows)


def synthetic_volumes() -> str:
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.geometry.shell import build_shell

    rows = [
        "| Synthetic preset | Empty (m³) | Fixed trim (m³) | With seats (m³) | With occupants (m³) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for path in sorted(VEHICLES.glob("*.json")):
        spec = load_cabin_spec(path)
        values = [build_shell(spec).report.volume_m3]
        if spec.interior:
            values.extend(
                [build_cabin(spec).report.volume_m3, build_cabin(spec, seats=True).report.volume_m3]
            )
        if spec.occupants:
            values.append(build_cabin(spec, occupants=True).report.volume_m3)
        cells = [f"{v:.4f}" for v in values] + ["—"] * (4 - len(values))
        rows.append(f"| {path.stem} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--volumes",
        action="store_true",
        help="also build synthetic cavities with the geometry extra",
    )
    args = parser.parse_args()
    print(published_dimensions())
    if args.volumes:
        try:
            print("\n" + synthetic_volumes())
        except ImportError as exc:
            parser.error(f'{exc}. Install with python -m pip install -e ".[geometry]"')
