"""Phone origins, seat-relative movement and local microphone axes."""

from dataclasses import replace
from math import cos, radians, sin
from pathlib import Path

import pytest

from cabinrir.geometry import front_phone_pose, load_cabin_spec

VEHICLES = Path(__file__).resolve().parents[1] / "configs/vehicles"


@pytest.mark.parametrize(
    "placement, origin, angles, travel",
    [
        ("dashboard", (0.60, 0.22, 0.825), (90, 0, 90), 0.0),
        ("handheld", (0.70, 0.198, 0.775), (0, -65, 180), 0.06),
        ("lap", (0.68, 0.44, 0.426), (0, 0, 90), 0.03),
    ],
)
def test_front_passenger_slide(
    placement: str, origin: tuple[float, ...], angles: tuple[int, ...], travel: float
) -> None:
    spec = load_cabin_spec(VEHICLES / "pickup.json")
    assert spec.interior
    seats = replace(spec.interior, seat_center_y=(-0.45, 0.44, -0.44, 0, 0.44))
    spec = replace(spec, interior=seats, occupants=None, transducers=None)
    pose = front_phone_pose(spec, seat_index=1, placement=placement)
    assert pose.position_m == pytest.approx(origin)
    assert pose.orientation_deg == angles

    moved = replace(seats, seat_fore_aft_offset=(0, 0.06, 0, 0, 0))
    shifted = replace(spec, interior=moved)
    after = front_phone_pose(shifted, seat_index=1, placement=placement)
    assert after.position_m == pytest.approx((origin[0] + travel, *origin[1:]))
    assert after.orientation_deg == angles
    assert front_phone_pose(spec, seat_index=0, placement=placement) == front_phone_pose(
        shifted, seat_index=0, placement=placement
    )


def test_requires_interior_front_seat_and_known_placement() -> None:
    spec = load_cabin_spec(VEHICLES / "sedan.json")
    empty = load_cabin_spec(VEHICLES.parent / "examples/sedan_envelope.json")
    for invalid in (None, empty):
        with pytest.raises(ValueError, match="interior"):
            front_phone_pose(invalid, seat_index=0, placement="dashboard")
    for index in (-1, 2, True, 1.0):
        with pytest.raises(ValueError, match="seat_index"):
            front_phone_pose(spec, seat_index=index, placement="handheld")
    with pytest.raises(ValueError, match="placement"):
        front_phone_pose(spec, seat_index=0, placement="console")


@pytest.mark.parametrize("placement", ["dashboard", "handheld", "lap"])
def test_local_microphones_in_physical_order(placement: str) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("h5py")
    from cabinrir.rendering import device_positions

    spec = load_cabin_spec(VEHICLES / "pickup.json")
    pose = front_phone_pose(spec, seat_index=0, placement=placement)
    points = device_positions(pose, [[-0.06, 0, 0], [0.06, 0, 0]])
    angle = radians(65)
    axis = (-cos(angle), 0, sin(angle)) if placement == "handheld" else (0, 1, 0)
    np.testing.assert_allclose(points.mean(axis=0), pose.position_m)
    np.testing.assert_allclose(points[1] - points[0], 0.12 * np.array(axis), atol=1e-14)
