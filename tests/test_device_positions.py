"""Rigid device poses in cabin coordinates, independent of any mesh or solver."""

import pytest

from cabinrir.geometry import DeviceSpec

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.rendering import device_positions

ORIGIN = (0.52, -0.22, 0.85)


@pytest.mark.parametrize(
    ("angles", "rotated"),
    [
        ((0, 0, 0), [1, 2, 3]),
        ((90, 0, 0), [1, -3, 2]),
        ((0, 90, 0), [3, 2, -1]),
        ((0, 0, 90), [-2, 1, 3]),
    ],
)
def test_single_point_axes(angles: tuple[int, int, int], rotated: list[int]) -> None:
    device = DeviceSpec(position_m=ORIGIN, orientation_deg=angles)
    result = device_positions(device, [[1, 2, 3]])
    assert result.shape == (1, 3) and result.dtype == np.float64
    np.testing.assert_allclose(result[0], np.array(ORIGIN) + rotated, rtol=0, atol=1e-14)


def test_roll_then_pitch_then_yaw_preserves_channel_order() -> None:
    device = DeviceSpec(position_m=ORIGIN, orientation_deg=(90, 30, -90))
    offsets = np.array([[0, 0, 0.04], [0.03, 0, 0], [0, -0.02, 0], [0, 0, 0]])
    before = offsets.copy()
    # Local +Z goes to -Y under roll, stays there under pitch, then turns to -X.
    c = np.sqrt(3) / 2
    rotated = [[-0.04, 0, 0], [0, -0.03 * c, -0.015], [0, 0.01, -0.02 * c], [0, 0, 0]]
    positions = device_positions(device, offsets)
    np.testing.assert_array_equal(offsets, before)
    np.testing.assert_allclose(positions, np.array(rotated) + ORIGIN, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        np.linalg.norm(positions[:, None] - positions, axis=-1),
        np.linalg.norm(offsets[:, None] - offsets, axis=-1),
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "offsets",
    [
        np.empty((0, 3)),
        [1, 2, 3],
        [[1, 2]],
        [[[1, 2, 3]]],
        [[1, True, 0]],
        [[0, 1j, 2]],
        [[0, np.nan, 0]],
        [[np.inf, 1, 0]],
        np.ma.array([[0, 1, 2]], mask=[[True, False, False]]),
    ],
)
def test_invalid_offsets(offsets: object) -> None:
    device = DeviceSpec(position_m=ORIGIN, orientation_deg=(0, 0, 0))
    with pytest.raises(ValueError, match="offsets_m"):
        device_positions(device, offsets)


def test_requires_device_and_finite_result() -> None:
    with pytest.raises(ValueError, match="DeviceSpec"):
        device_positions(ORIGIN, [[0, 0, 0]])
    device = DeviceSpec(position_m=(1e308, 0, 0), orientation_deg=(0, 0, 0))
    with pytest.raises(ValueError, match="finite"):
        device_positions(device, [[1e308, 0, 0]])
