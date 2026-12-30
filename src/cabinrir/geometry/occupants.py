"""Faceted seated silhouettes, sharing the cushion and backrest contact surfaces."""

from math import cos, radians, sin

import cadquery as cq

from .spec import OccupantSpec, _seat_values

Point = tuple[float, float, float]


def occupied_seat(
    seat: cq.Solid,
    pose: OccupantSpec,
    index: int,
    cushion: float,
    recline: float,
    floor: float,
) -> tuple[cq.Solid, list[cq.Face], list[cq.Face]]:
    """Replace the two seat contact panels with the exposed torso and head."""
    count = len(pose.occupant_mask)
    height = _seat_values("occupant_stature", pose.occupant_stature, count)[index]
    yaw = radians(_seat_values("head_yaw_deg", pose.head_yaw_deg, count)[index])
    pitch = radians(_seat_values("head_pitch_deg", pose.head_pitch_deg, count)[index])
    # Use the actual contact vertices, including the breaks under the headrest.
    faces = seat.Faces()
    pads = [f for f in faces if abs(f.Center().z - cushion) < 1e-8 and f.normalAt().z > 0]
    backs = [
        f for f in faces if f.normalAt().x < 0 and f.normalAt().z > 0.1 and f.Center().z > cushion
    ]
    if len(pads) != 1 or len(backs) != 1:
        raise ValueError("each occupied seat requires one cushion and one back contact face")
    pad, back = pads[0], backs[0]
    exposed = [f for f in faces if f not in (pad, back)]
    bottom = sorted(v.toTuple() for v in pad.Vertices())
    rim = sorted((v.toTuple() for v in back.Vertices() if v.Z > cushion + 1e-8), key=lambda p: p[1])
    if len(bottom) != 4 or len(rim) != 4:
        raise ValueError("unexpected occupied seat contact geometry")
    x, y = rim[0][0], pad.Center().y
    shoulder = cushion + 0.21 * height
    radius = 0.10 * height
    lower = [
        (x + dx, y + dy, shoulder)
        for dx, dy in ((-0.30, -radius), (-0.15, -radius), (-0.15, radius), (-0.30, radius))
    ]
    body = []

    def panel(*points: Point) -> None:
        body.append(cq.Face.makeFromWires(cq.Wire.makePolygon(points, close=True)))

    # The sides need triangles when the shoulders differ in width from the seat.
    for side in (0, 1):
        a, b = bottom[side], bottom[2 + side]
        c, d, e = (rim[-1], lower[2], lower[3]) if side else (rim[0], lower[1], lower[0])
        for tri in [(a, b, e), (b, c, d), (b, d, e)]:
            panel(*(tri[::-1] if side else tri))
    panel(bottom[1], bottom[0], lower[0], lower[3])
    panel(lower[1], *rim, lower[2])

    center = cushion + (0.32 * cos(radians(recline)) + 0.115) * height - 0.095

    def ring(z: float) -> list[Point]:
        # Rz(yaw) Ry(pitch) rotates the forward (-X) face about the head center.
        points = []
        for u, v in ((-0.09, -0.08), (0.09, -0.08), (0.09, 0.08), (-0.09, 0.08)):
            t = u * cos(pitch) + z * sin(pitch)
            points.append(
                (
                    x - 0.205 + t * cos(yaw) - v * sin(yaw),
                    y + t * sin(yaw) + v * cos(yaw),
                    center - u * sin(pitch) + z * cos(pitch),
                )
            )
        return points

    chin, crown = ring(-0.095), ring(0.095)
    gap = x - max(p[0] for p in chin + crown)
    if gap < floor:
        raise ValueError(f"occupant {index + 1} head clearance to headrest below {floor:g} m")
    for i in range(4):
        j = (i + 1) % 4
        # Use the outer diagonal of each nonplanar shoulder-to-chin panel.
        # Change diagonals only when its corners are coplanar.
        a, b, c, d = (cq.Vector(p) for p in (lower[i], lower[j], chin[j], chin[i]))
        if (b - a).cross(d - a).dot(c - a) <= 0:
            panel(lower[i], lower[j], chin[i])
            panel(lower[j], chin[j], chin[i])
        else:
            panel(lower[i], lower[j], chin[j])
            panel(lower[i], chin[j], chin[i])
        panel(chin[i], chin[j], crown[j], crown[i])
    panel(*crown)
    combined = cq.Solid.makeSolid(cq.Shell.makeShell(exposed + body))
    if not combined.isValid() or combined.Volume() <= seat.Volume():
        raise ValueError(f"occupant {index + 1} must form one valid solid with its seat")
    return combined, exposed, body
