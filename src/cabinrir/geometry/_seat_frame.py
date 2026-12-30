"""Seat reference dimensions shared by the CAD builder and point placements."""

from math import cos, radians, sin, tan

from .spec import CabinEnvelope

FRONT = -0.22
REAR = 0.10
BACK_DEPTH = 0.12


def cushion_height(env: CabinEnvelope) -> float:
    return 0.22 * env.cabin_height


def back_rise(env: CabinEnvelope, reference: float) -> float:
    """Size a row at its neutral setting, leaving room under sloped rear glass."""
    # Reference lean 25 degrees, headrest height 0.21 m and clearance 0.08 m.
    rake = radians(env.rear_glass_rake_deg)
    room = (env.cabin_length - reference - REAR) * sin(rake)
    room += (env.sill_height - cushion_height(env) - 0.21) * cos(rake)
    limit = (room - 0.08) / (cos(rake) + sin(rake) * tan(radians(25)))
    return min(0.34 * env.cabin_height, limit)


def headrest_front(x: float, rise: float, recline: float) -> float:
    """X of the upright headrest's front plane given the shifted seat reference."""
    return x + (REAR - BACK_DEPTH) + rise * tan(radians(recline))
