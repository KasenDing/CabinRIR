"""Separated synthetic seat solids in the cabin frame."""

from math import atan, ceil, degrees, dist, hypot, isclose, radians, tan

import cadquery as cq

from ._seat_frame import BACK_DEPTH, FRONT, REAR, back_rise, cushion_height, headrest_front
from .occupants import occupied_seat
from .spec import (
    SEAT_WIDTH_M,
    CabinEnvelope,
    InteriorSpec,
    OccupantSpec,
    _seat_values,
)


def _seat(
    x: float, y: float, cushion: float, rise: float, recline: float, height: float, width: float
) -> cq.Solid:
    """A tapered floor mount, cushion, reclining back and narrower upright headrest."""
    base = cushion - 0.11
    top = cushion + rise
    offset = rise * tan(radians(recline))
    back = REAR - BACK_DEPTH
    # Extrude the entire side profile so the cushion and back have no internal face.
    profile = [
        (FRONT, base),
        (REAR, base),
        (REAR, cushion),
        (REAR + offset, top),
        (back + offset, top),
        (back, cushion),
        (FRONT, cushion),
    ]
    side = cq.Wire.makePolygon([(x + u, y - SEAT_WIDTH_M / 2, z) for u, z in profile], close=True)
    seat = cq.Solid.extrudeLinear(side, [], (0, SEAT_WIDTH_M, 0))
    head = cq.Solid.makeBox(
        BACK_DEPTH,
        width,
        height,
        (headrest_front(x, rise, recline), y - width / 2, top),
    )

    mount = (
        cq.Workplane("XY", origin=(x + (FRONT + REAR) / 2, y, base))
        .rect(REAR - FRONT, SEAT_WIDTH_M)
        .extrude(-base, taper=degrees(atan(0.08 / base)))
        .val()
    )
    parts = seat.fuse(mount, head).Solids()
    if len(parts) != 1 or not parts[0].isValid():
        raise ValueError("each seat must be a single valid solid")
    return parts[0]


def _seat_solids(
    env: CabinEnvelope,
    layout: InteriorSpec,
    floor: float,
    occupants: OccupantSpec | None,
) -> tuple[list[cq.Solid], list[tuple[str, cq.Face]]]:
    """Build seats in row order, from negative to positive Y within each row."""
    count = sum(layout.row_sizes)
    slides = iter(_seat_values("seat_fore_aft_offset", layout.seat_fore_aft_offset, count))
    angles = iter(_seat_values("seatback_recline_deg", layout.seatback_recline_deg, count))
    widths = iter(layout.headrest_widths)
    seats = []
    surfaces = []
    cushion = cushion_height(env)
    for row, centers in enumerate(layout.seat_rows_y, start=1):
        reference = getattr(layout, f"row{row}_x")
        rise = back_rise(env, reference)
        if rise < floor:
            raise ValueError(
                f"row {row} has insufficient space for a backrest under the rear glass"
            )
        for y in centers:
            x = reference + next(slides)
            angle = next(angles)
            width = next(widths)
            # The headrest top and the two exposed backrest ledges share the
            # same depth. Check the shortest altitude after splitting a diagonal.
            span = min(width, (SEAT_WIDTH_M - width) / 2)
            altitude = BACK_DEPTH * span / hypot(BACK_DEPTH, span)
            if altitude < floor:
                raise ValueError(
                    f"seat {len(seats) + 1} headrest_width {width:g} m gives triangle altitude "
                    f"{altitude:g} m below minimum feature size {floor:g} m"
                )
            seat = _seat(x, y, cushion, rise, angle, layout.headrest_height, width)
            if occupants and occupants.occupant_mask[len(seats)]:
                seat, faces, body = occupied_seat(
                    seat, occupants, len(seats), cushion, angle, floor
                )
                surfaces.extend(("occupant", face) for face in body)
            else:
                faces = seat.Faces()
            surfaces.extend((f"seat_{layout.seat_trim_type}", f) for f in faces if not _on_floor(f))
            seats.append(seat)
    return seats, surfaces


def split_floor_edges(
    corners: list[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    """Match the passenger floor to the bottom edges on the adjacent wall panels."""
    points = []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        points.append(a)
        if a[2] == b[2] == 0:
            count = ceil(dist(a, b) / 0.25)
            for i in range(1, count):
                points.append(
                    (a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count, 0.0)
                )
    return points


def _on_floor(face: cq.Face) -> bool:
    return face.BoundingBox().zmax < 1e-7


def cut_seats(
    solid: cq.Solid,
    panels: list[tuple[str, cq.Face]],
    env: CabinEnvelope,
    layout: InteriorSpec,
    floor: float,
    occupants: OccupantSpec | None,
) -> tuple[cq.Shape, list[tuple[str, cq.Face]]]:
    """Keep the original tags everywhere except the floor where the mounts attach."""
    seats, surfaces = _seat_solids(env, layout, floor, occupants)
    exposed = [(tag, face) for tag, face in panels if not _on_floor(face)]
    boundaries = [(tag, face, face.BoundingBox().wrapped) for tag, face in exposed]
    for index, seat in enumerate(seats, start=1):
        bbox = seat.BoundingBox().wrapped
        for name, obstacle, bounds in boundaries:
            if bbox.Distance(bounds) >= floor:
                continue
            gap = seat.distance(obstacle)
            if gap < floor:
                raise ValueError(
                    f"seat {index} clearance to {name} is {gap:g} m, "
                    f"below minimum feature size {floor:g} m"
                )
        boundaries.append((f"seat {index}", seat, bbox))

    cut = solid.cut(*seats)
    expected = solid.Volume() - sum(seat.Volume() for seat in seats)
    if len(cut.Solids()) != 1 or not isclose(cut.Volume(), expected, rel_tol=1e-8):
        raise ValueError("seat solids must fit inside the cabin")
    # The cut floor faces out of the air. The exposed seat faces already
    # point away from the seat solids and into the air.
    for face in cut.Faces():
        if _on_floor(face):
            exposed.append(("carpet", cq.Face(face.wrapped.Reversed())))
    return cut, exposed + surfaces
