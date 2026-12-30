"""Separated synthetic seat solids in the cabin frame."""

from math import atan, ceil, cos, degrees, dist, isclose, radians, sin, tan

import cadquery as cq

from .occupants import occupied_seat
from .spec import CabinEnvelope, InteriorSpec, OccupantSpec, _seat_values

# Distances from the shifted row reference, in meters.
_FRONT = -0.22
_REAR = 0.10
_WIDTH = 0.36
_BACK_DEPTH = 0.12


def _seat(
    x: float, y: float, cushion: float, rise: float, recline: float, headrest: float
) -> cq.Solid:
    """A tapered floor mount, cushion, reclining back and narrower upright headrest."""
    base = cushion - 0.11
    top = cushion + rise
    offset = rise * tan(radians(recline))
    back = _REAR - _BACK_DEPTH
    # Extrude the entire side profile so the cushion and back have no internal face.
    profile = [
        (_FRONT, base),
        (_REAR, base),
        (_REAR, cushion),
        (_REAR + offset, top),
        (back + offset, top),
        (back, cushion),
        (_FRONT, cushion),
    ]
    side = cq.Wire.makePolygon([(x + u, y - _WIDTH / 2, z) for u, z in profile], close=True)
    seat = cq.Solid.extrudeLinear(side, [], (0, _WIDTH, 0))
    head = cq.Solid.makeBox(
        _BACK_DEPTH, _WIDTH / 2, headrest, (x + back + offset, y - _WIDTH / 4, top)
    )

    mount = (
        cq.Workplane("XY", origin=(x + (_FRONT + _REAR) / 2, y, base))
        .rect(_REAR - _FRONT, _WIDTH)
        .extrude(-base, taper=degrees(atan(0.08 / base)))
        .val()
    )
    parts = seat.fuse(mount, head).Solids()
    if len(parts) != 1 or not parts[0].isValid():
        raise ValueError("each seat must be a single valid solid")
    return parts[0]


def _back_rise(env: CabinEnvelope, reference: float, sill: float) -> float:
    """Size a row once at its neutral setting, leaving room under sloped rear glass."""
    # Normal distance to the rear glass at the back of the headrest, with a
    # reference lean of 25 degrees, headrest height 0.21 m and clearance 0.08 m.
    rake = radians(env.rear_glass_rake_deg)
    room = (env.cabin_length - reference - _REAR) * sin(rake)
    room += (sill - 0.22 * env.cabin_height - 0.21) * cos(rake)
    limit = (room - 0.08) / (cos(rake) + sin(rake) * tan(radians(25)))
    return min(0.34 * env.cabin_height, limit)


def _seat_solids(
    env: CabinEnvelope,
    layout: InteriorSpec,
    floor: float,
    sill: float,
    occupants: OccupantSpec | None,
) -> tuple[list[cq.Solid], list[tuple[str, cq.Face]]]:
    """Build seats in row order, from negative to positive Y within each row."""
    count = sum(layout.row_sizes)
    slides = iter(_seat_values("seat_fore_aft_offset", layout.seat_fore_aft_offset, count))
    angles = iter(_seat_values("seatback_recline_deg", layout.seatback_recline_deg, count))
    seats = []
    surfaces = []
    cushion = 0.22 * env.cabin_height
    lane = layout.console_width / 2 + _WIDTH / 2 + 0.09
    for row, size in enumerate(layout.row_sizes, start=1):
        reference = getattr(layout, f"row{row}_x")
        rise = _back_rise(env, reference, sill)
        if rise < floor:
            raise ValueError(
                f"row {row} has insufficient space for a backrest under the rear glass"
            )
        if size == 1:
            centers = (-lane if row == 1 else 0.0,)
        elif size == 2:
            centers = (-lane, lane)
        else:
            centers = (-0.44, 0.0, 0.44)
        for y in centers:
            x = reference + next(slides)
            angle = next(angles)
            seat = _seat(x, y, cushion, rise, angle, layout.headrest_height)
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
    sill: float,
    occupants: OccupantSpec | None,
) -> tuple[cq.Shape, list[tuple[str, cq.Face]]]:
    """Keep the original tags everywhere except the floor where the mounts attach."""
    seats, surfaces = _seat_solids(env, layout, floor, sill, occupants)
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
