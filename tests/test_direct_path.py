"""Analytical checks for a visible source and receiver in free space."""

from dataclasses import replace

import pytest

from cabinrir.geometry import DeviceSpec

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.rendering import DirectPath

SOURCE = DeviceSpec(position_m=(0.5, -0.4, 0.65), orientation_deg=(0, 0, 90))
RECEIVER = DeviceSpec(position_m=(1.1, 0.4, 0.65), orientation_deg=(90, 0, 180))


def test_local_bearings_and_off_axis_cardioids() -> None:
    path = DirectPath(SOURCE, RECEIVER)
    assert path.distance_m == pytest.approx(1.0)
    assert path.delay_s == pytest.approx(1 / 343)
    # The cabin ray is (0.6, 0.8, 0). The receiver looks back along it.
    assert isinstance(path.departure_xyz, tuple) and isinstance(path.arrival_xyz, tuple)
    assert path.departure_xyz == pytest.approx((0.8, -0.6, 0))
    assert path.arrival_xyz == pytest.approx((0.6, 0, -0.8))
    source = (1 + path.departure_xyz[0]) / 2
    receiver = (1 + path.arrival_xyz[0]) / 2
    pressure = path.transfer([0], source_gain=source, receiver_gain=receiver)
    np.testing.assert_allclose(pressure, [0.9 * 0.8 / (4 * np.pi)])
    with pytest.raises(AttributeError):
        path.c0 = 300


def test_pressure_spreading_and_phase_in_frequency_order() -> None:
    # At two metres and 340 m/s, each 42.5 Hz step adds a quarter-cycle lag.
    far = replace(RECEIVER, position_m=(1.7, 1.2, 0.65))
    path = DirectPath(SOURCE, far, c0=340)
    response = path.transfer([127.5, 0, 42.5, 85, 42.5])
    assert response.dtype == np.complex128 and response.shape == (5,)
    np.testing.assert_allclose(response * (8 * np.pi), [1j, 1, -1j, -1, -1j], atol=1e-14)


def test_reciprocal_bearings_and_complex_pressure_gains() -> None:
    path = DirectPath(SOURCE, RECEIVER)
    reverse = DirectPath(RECEIVER, SOURCE)
    assert reverse.departure_xyz == pytest.approx(path.arrival_xyz)
    assert reverse.arrival_xyz == pytest.approx(path.departure_xyz)
    f = [343, 686, 1029]
    a, b = np.array([1j, 0, 2 - 1j]), 1 + 2j
    forward = path.transfer(f, source_gain=a, receiver_gain=b)
    np.testing.assert_allclose(forward, a * b / (4 * np.pi), atol=1e-14)
    np.testing.assert_allclose(reverse.transfer(f, source_gain=b, receiver_gain=a), forward)


def test_invalid_pair_and_speed() -> None:
    with pytest.raises(ValueError):
        DirectPath(SOURCE, SOURCE)
    with pytest.raises(ValueError):
        DirectPath(SOURCE.position_m, RECEIVER)
    for speed in (0, -1, True, np.nan, np.inf):
        with pytest.raises(ValueError):
            DirectPath(SOURCE, RECEIVER, c0=speed)


@pytest.mark.parametrize("f", [0, [], [[1]], [-1], [1, True], [1j], [np.nan], [np.inf]])
def test_invalid_frequencies(f: object) -> None:
    with pytest.raises(ValueError, match="frequencies_hz"):
        DirectPath(SOURCE, RECEIVER).transfer(f)


@pytest.mark.parametrize(
    "gain", [True, [1j, False], [1], [[0, 1]], np.ma.array([1, 2]), np.inf, 1j * np.nan]
)
def test_invalid_gains(gain: object) -> None:
    path = DirectPath(SOURCE, RECEIVER)
    for name in ("source_gain", "receiver_gain"):
        with pytest.raises(ValueError, match=name):
            path.transfer([0, 343], **{name: gain})


def test_transfer_overflow() -> None:
    with pytest.raises(ValueError, match="nonfinite"):
        DirectPath(SOURCE, RECEIVER).transfer([0], source_gain=1e200, receiver_gain=1e200)
