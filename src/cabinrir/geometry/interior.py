"""Cabin air around the dashboard, center console and optional pillar trim."""

from collections.abc import Iterator
from itertools import chain

from .shell import CabinShell, Point, _assemble, _dash_corners, _panels
from .spec import CabinEnvelope, CabinSpec, InteriorSpec


def _trim(env: CabinEnvelope, layout: InteriorSpec) -> Iterator[tuple[str, list[Point]]]:
    """Expose the dashboard and console, excluding contact with the pillars."""
    dash = layout.dash_depth
    end = (layout.row1_x + layout.row2_x) / 2
    rear = env.cabin_length - env.cargo_length
    cabin_y = env.cabin_width_shoulder / 2
    console_y = layout.console_width / 2
    console_z = layout.console_height
    sill = env.sill_height

    # Cut the console footprint out of the passenger floor.
    yield (
        "carpet",
        [
            (dash, -cabin_y, 0),
            (rear, -cabin_y, 0),
            (rear, cabin_y, 0),
            (dash, cabin_y, 0),
            (dash, console_y, 0),
            (end, console_y, 0),
            (end, -console_y, 0),
            (dash, -console_y, 0),
        ],
    )

    # Split the dashboard face at both console sides. Tessellating it as a
    # single notched polygon can yield slivers above a tall, narrow console.
    corners = _dash_corners(env, layout)
    yield (
        "dashboard_trim",
        [
            *(left for left, _ in corners),
            (dash, -cabin_y, sill),
            (dash, -console_y, sill),
            (dash, console_y, sill),
            (dash, cabin_y, sill),
            *(right for _, right in reversed(corners)),
        ],
    )
    yield (
        "dashboard_trim",
        [
            (dash, -console_y, console_z),
            (dash, console_y, console_z),
            (dash, console_y, sill),
            (dash, -console_y, sill),
        ],
    )
    for sign in (-1, 1):
        outer, inner = sign * cabin_y, sign * console_y
        wing = [
            (dash, outer, 0),
            (dash, inner, 0),
            (dash, inner, console_z),
            (dash, inner, sill),
            (dash, outer, sill),
        ]
        side = [
            (dash, inner, 0),
            (end, inner, 0),
            (end, inner, console_z),
            (dash, inner, console_z),
        ]
        yield "dashboard_trim", wing if sign < 0 else wing[::-1]
        yield "dashboard_trim", side if sign < 0 else side[::-1]

    yield (
        "dashboard_trim",
        [
            (dash, -console_y, console_z),
            (end, -console_y, console_z),
            (end, console_y, console_z),
            (dash, console_y, console_z),
        ],
    )
    yield (
        "dashboard_trim",
        [
            (end, -console_y, 0),
            (end, console_y, 0),
            (end, console_y, console_z),
            (end, -console_y, console_z),
        ],
    )


def build_cabin(
    spec: CabinSpec,
    *,
    seed: int = 0,
    c0: float = 343.0,
    seats: bool = False,
    occupants: bool = False,
) -> CabinShell:
    """Build fixed trim and optionally fit seats and their occupants."""
    if spec.interior is None:
        raise ValueError("build_cabin requires an interior layout")
    if type(seats) is not bool:
        raise ValueError("seats must be a boolean")
    if type(occupants) is not bool:
        raise ValueError("occupants must be a boolean")
    if occupants and spec.occupants is None:
        raise ValueError("occupants require an occupants section")
    floor = spec.minimum_feature_size_m(c0=c0)
    shell = _panels(spec.envelope, floor, layout=spec.interior)
    return _assemble(
        spec,
        chain(shell, _trim(spec.envelope, spec.interior)),
        seed=seed,
        c0=c0,
        seats=seats or occupants,
        occupants=occupants,
        # Match the floor to the short sill edges even without seat cutouts.
        split_floor=spec.interior.b_pillar_depth is not None,
    )
