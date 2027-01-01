"""Regenerate vehicle comparisons in docs/context/VEHICLE_CHECKS.md using local inputs."""

import argparse
from dataclasses import replace
from math import atan2, degrees, radians, tan
from pathlib import Path
from typing import TYPE_CHECKING

from cabinrir.geometry import CabinSpec, load_cabin_spec
from cabinrir.geometry._seat_frame import BACK_DEPTH, back_rise, cushion_height, headrest_front
from cabinrir.geometry.spec import _seat_values

if TYPE_CHECKING:
    from _camry import CamryDimensions, FoamVolume, Spans, StructuralSection
    from _camry_openings import Passage

VEHICLES = Path(__file__).resolve().parents[1] / "configs/vehicles"
# GM U/X drawing ANB01673b, front and rear views, projected Y and Z spans in meters.
WINDSHIELD_M = (1.5390, 0.4495)
REAR_GLASS_M = (1.4366, 0.5160)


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


def headrest_table(spans: "Spans", foam: tuple["FoamVolume", "FoamVolume"]) -> str:
    """Compare lateral projections and net solids independently of the FE origin."""
    interior = load_cabin_spec(VEHICLES / "sedan.json").interior
    if interior is None or interior.row_sizes[0] != 2:
        raise ValueError("the sedan comparison requires two front seats")
    y_left, y_right = interior.seat_rows_y[0]
    left_width, right_width = interior.headrest_widths[:2]
    left, right = spans
    spacing = y_right - y_left
    gap = right[0] - left[1]
    centers = (sum(right) - sum(left)) / 2
    rows = [
        "| Front headrests | Sedan | Camry v5a | Absolute difference | Relative difference |",
        "| --- | ---: | ---: | ---: | ---: |",
        compare("Left width (m)", left_width, left[1] - left[0]),
        compare("Right width (m)", right_width, right[1] - right[0]),
        compare("Midpoint spacing (m)", spacing, centers),
        compare("Inner gap (m)", spacing - (left_width + right_width) / 2, gap),
        "",
        "| Front solid (m³) | Sedan box | Camry v5a foam | Absolute difference | Relative difference |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    area = BACK_DEPTH * interior.headrest_height
    for side, width, (lo, hi), part in zip(
        ("Left", "Right"), (left_width, right_width), spans, foam, strict=True
    ):
        rows.append(compare(f"{side} preset", area * width, part.volume_m3))
        rows.append(compare(f"{side} at foam width", area * (hi - lo), part.volume_m3))
    rows.append(
        f"\nExterior diagonal half-range (m³) | Left {foam[0].diagonal_half_range_m3:g} | "
        f"Right {foam[1].diagonal_half_range_m3:g}"
    )
    return "\n".join(rows)


def position_table(model: "CamryDimensions") -> str:
    """Use the same seat dimensions as the CAD builder without requiring CadQuery."""
    sedan = load_cabin_spec(VEHICLES / "sedan.json")
    env, layout = sedan.envelope, sedan.interior
    if layout is None or layout.row_sizes[0] != 2:
        raise ValueError("the sedan comparison requires two front seats")
    count = sum(layout.row_sizes)
    slides = _seat_values("seat_fore_aft_offset", layout.seat_fore_aft_offset, count)
    angles = _seat_values("seatback_recline_deg", layout.seatback_recline_deg, count)
    rise = back_rise(env, layout.row1_x)
    z = cushion_height(env) + rise + layout.headrest_height / 2
    rows = [
        "Camry structural origin after axis conversion (m), subtract from each point: "
        + ", ".join(f"{v:.9f}" for v in model.origin_m),
        "Z uses an extrapolated floor at ±0.40 m. Cabin-facing trim is unknown.",
        "",
        "| Lateral offset per side (m) | Glass height (m) | Max check residual (m) |",
        "| ---: | ---: | ---: |",
    ]
    for cut in model.floor_checks:
        rows.append(
            f"| {cut.lateral_m:.2f} | {cut.glass_height_m:.6f} | {cut.max_residual_m:.6f} |"
        )
    rows += [
        "",
        "| Front box center (m) | Sedan | Camry foam bounds | Sedan − Camry |",
        "| --- | ---: | ---: | ---: |",
    ]
    for i, side in enumerate(("Left", "Right")):
        x = headrest_front(layout.row1_x + slides[i], rise, angles[i]) + BACK_DEPTH / 2
        center = (x, layout.seat_rows_y[0][i], z)
        for axis, value, ref in zip("XYZ", center, model.foam_centers_m[i], strict=True):
            rows.append(f"| {side} {axis} | {value:.6f} | {ref:.6f} | {value - ref:+.6f} |")
    rows += [
        "",
        "Leading dash edge projected onto the windshield in each lateral cut (m). "
        "Both X offsets start at the local lower glass edge. The structural origin stays fixed.",
        "",
        "| Y offset | Vertical X | Vertical gap | Nearest X | Distance in cut |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for section in model.dash_sections:
        rows.append(
            f"| {section.lateral_m:.2f} | {section.vertical_x_m:.6f} | "
            f"{section.vertical_gap_m:.6f} | {section.nearest_x_m:.6f} | {section.distance_m:.6f} |"
        )
    return "\n".join(rows)


def windshield_table(run_m: float, rise_m: float) -> str:
    """Compare the chord at half the glass width, with rake from horizontal."""
    env = load_cabin_spec(VEHICLES / "sedan.json").envelope
    rise = env.cabin_height - env.roof_arch_height - env.sill_height
    rake = env.windshield_rake_deg
    return "\n".join(
        [
            "| Windshield chord | Sedan | Camry v5a | Absolute difference | Relative difference |",
            "| --- | ---: | ---: | ---: | ---: |",
            compare("Rearward run (m)", rise / tan(radians(rake)), run_m),
            compare("Rise (m)", rise, rise_m),
            compare("Rake from horizontal (°)", rake, degrees(atan2(rise_m, run_m))),
        ]
    )


def section_table(sections: tuple["StructuralSection", ...]) -> str:
    """Report distances between structural sheets without inferring interior air space."""
    rows = [
        "Camry structural sections (m), referenced to the lower glass at mid-width.",
        "Outer roof to front floor at Y offsets −0.40, 0 and +0.40 m. "
        "A dash marks a missing intersection.",
        "",
        "| X offset | Left | Middle | Right | Floor rise | Roof member | Drop at middle |",
        "| ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for section in sections:
        distances = (*section.spans_m, section.floor_rise_m)
        cells = ["—" if x is None else f"{x:.6f}" for x in distances]
        part, drop = section.member or (None, None)
        cells += [str(part), f"{drop:.6f}"] if drop is not None else ["—", "—"]
        rows.append(f"| {section.x_m:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _mpv_glass(spec: CabinSpec) -> tuple[float, float]:
    """Both panes on the preset span the full sill and meet the roof at the same height."""
    layout = spec.interior
    if layout is None or layout.a_pillar_depth is not None or layout.rear_pillar_depth is not None:
        raise ValueError(
            "the MPV comparison requires an interior without front or rear pillar trim"
        )
    env = spec.envelope
    return env.cabin_width_shoulder, env.cabin_height - env.roof_arch_height - env.sill_height


def published_dimensions() -> str:
    """Nominal dimensions and channel counts. Sources are listed with the tables."""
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
    glass_y, glass_z = _mpv_glass(mpv)
    rows = [
        "| Quantity | Preset | Published | Absolute difference | Relative difference |",
        "| --- | ---: | ---: | ---: | ---: |",
        compare("SUV vs Rogue front shoulder room (m)", width, 56.6 * 0.0254),
        compare("SUV vs Rogue second-row shoulder room (m)", width, 55.9 * 0.0254),
        compare("Pickup vs GM crew cab longitudinal H-point spacing (m)", pitch, crew_pitch),
        compare("Pickup vs GM front outboard span (m)", front[-1] - front[0], crew_span),
        compare("Pickup vs GM rear outboard span (m)", rear[-1] - rear[0], crew_span),
        compare("MPV vs GM U/X windshield Y span (m)", glass_y, WINDSHIELD_M[0]),
        compare("MPV vs GM U/X windshield Z span (m)", glass_z, WINDSHIELD_M[1]),
        compare("MPV vs GM U/X rear glass Y span (m)", glass_y, REAR_GLASS_M[0]),
        compare("MPV vs GM U/X rear glass Z span (m)", glass_z, REAR_GLASS_M[1]),
        compare("MPV rows", layout.num_rows, 3),
        compare("MPV seats", sum(layout.row_sizes), 8),
        compare("MPV built-in speaker channels", _channels(devices.speaker_layout), 6),
        compare("MPV microphone channels", _channels(devices.mic_array_layout), 14),
    ]
    return "\n".join(rows)


def _mesh_glass(spec: CabinSpec) -> tuple[tuple[float, float], tuple[float, float]]:
    """Measure front and rear Y/Z projections independently from the occupied mesh."""
    import numpy as np

    from cabinrir.geometry.interior import build_cabin

    shell = build_cabin(spec, occupants=True, seed=19)
    tags = np.asarray(shell.tags)
    nx, ny, _ = shell.mesh.face_normals.T
    # The rear pane shares a tag with the side windows. Its inward normal lies in XZ.
    rear = (tags == "glass_side_rear") & (nx < 0) & (abs(ny) < 1e-9)

    def spans(mask: np.ndarray) -> tuple[float, float]:
        vertices = shell.mesh.triangles[mask].reshape(-1, 3)
        _, y, z = np.ptp(vertices, axis=0)
        return float(y), float(z)

    return spans(tags == "glass_windshield"), spans(rear)


def check_glazing() -> str:
    """Test each width separately, leaving the rest of the occupied MPV fixed."""
    import numpy as np

    spec = load_cabin_spec(VEHICLES / "mpv_3row.json")
    y, z = _mpv_glass(spec)
    if not np.allclose(_mesh_glass(spec), [(y, z), (y, z)], rtol=0, atol=1e-9):
        raise ValueError("MPV glass projections disagree with the preset geometry")
    front = (y - WINDSHIELD_M[0]) / 2
    rear = (y - REAR_GLASS_M[0]) / 2
    floor = spec.minimum_feature_size_m()
    if not 0 < front < floor:
        raise ValueError("expected the A-pillar depth to fall below the minimum feature size")
    assert spec.interior is not None
    trimmed = replace(spec, interior=replace(spec.interior, rear_pillar_depth=rear))
    panes = _mesh_glass(trimmed)
    if not np.allclose(panes, [(y, z), (REAR_GLASS_M[0], z)], rtol=0, atol=1e-9):
        raise ValueError("rear pillar trim missed the target width or changed another span")
    return (
        f"Both preset panes project to {y:g} × {z:g} m (Y × Z).\n"
        f"A-pillar depth {front:g} m falls below the {floor:g} m minimum.\n"
        f"Rear pillar depth {rear:g} m gives rear glass {panes[1][0]:g} × {panes[1][1]:g} m."
    )


def opening_table(routes: tuple["Passage", ...]) -> str:
    """Report each route from the cabin to the exterior or the trunk."""
    from _camry_openings import HALF_WIDTH_M

    rows = [
        "Camry main file only. Gaps in m to shell, solid and beam axis boxes (part ID).",
        "Excludes shell thickness, beam sections and missing trim. No inference about real leaks.",
    ]
    for panel, labels in (
        ("floor", ("Forward", "Sideways", "Down", "Out")),
        ("shelf", ("Up", "Over seats", "Lower", "Over shelf", "Sideways", "Into trunk")),
    ):
        group = [route for route in routes if route.panel == panel]
        if not group:
            continue
        rows.extend(
            [
                "",
                f"| Side | X offset | Y offset | {' | '.join(labels)} | {HALF_WIDTH_M[panel]:g} m half-width |",
                "| --- | ---: | ---: |" + " --- |" * (len(labels) + 1),
            ]
        )
        for route in group:
            status = "clear" if route.clear else "unresolved"
            cells = " | ".join(f"{gap:.7f} ({part})" for gap, part in route.gaps)
            rows.append(
                f"| {route.side} | {route.x_m:.3f} | {route.y_m:+.3f} | {cells} | {status} |"
            )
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
        "--camry",
        type=Path,
        metavar="ZIP",
        help="check headrest dimensions and positions, glass, roof and floor in a local CCSA v5a ZIP",
    )
    parser.add_argument(
        "--openings",
        action="store_true",
        help="with --camry, check footwell and trunk routes against shells, solids and beam axes",
    )
    parser.add_argument(
        "--glazing", action="store_true", help="check MPV glass projections with the geometry extra"
    )
    parser.add_argument(
        "--volumes",
        action="store_true",
        help="also build synthetic cavities with the geometry extra",
    )
    parser.add_argument(
        "--row-spacing",
        type=Path,
        metavar="ZIP",
        help="compare MPV seat positions with the geometry extra and a local McVAMPIRE ZIP",
    )
    args = parser.parse_args()
    if args.openings and not args.camry:
        parser.error("--openings requires --camry ZIP")
    if not (args.row_spacing or args.camry) or args.glazing or args.volumes:
        print(published_dimensions())
    try:
        if args.camry:
            from _camry import camry_dimensions

            model = camry_dimensions(args.camry, openings=args.openings)
            print("2012 Camry detailed v5a · CCSA at George Mason University and FHWA\n")
            print(headrest_table(model.headrests, model.foam_volumes))
            print("\n" + position_table(model))
            print("\n" + windshield_table(model.run_m, model.rise_m))
            print(
                f"\nLower glass edge to front floor along X (m) | "
                f"Extent gap {model.floor_gap_m:g} | Mid-width section {model.section_gap_m:g}"
            )
            print("\n" + section_table(model.sections))
            if model.openings:
                print("\n" + opening_table(model.openings))
        if args.row_spacing:
            from _row_spacing import row_spacing_report

            print(row_spacing_report(args.row_spacing))
        if args.glazing:
            print("\n" + check_glazing())
        if args.volumes:
            print("\n" + synthetic_volumes())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except ImportError as exc:
        parser.error(f'{exc}. Install with python -m pip install -e ".[geometry]"')
