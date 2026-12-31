"""Local pressure interpolation on measured elevation rings, without a CAD install."""

from dataclasses import replace

import pytest

pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.rendering import SofaDirectivity


def _point(az: float, el: float) -> np.ndarray:
    a, e = np.deg2rad([az, el])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _pattern(*samples: tuple[float, float, complex]) -> SofaDirectivity:
    xyz = np.stack([_point(a, e) for a, e, _ in samples])
    ratios = np.array([[g, -1j * g] for _, _, g in samples])
    return SofaDirectivity("receiver", np.array([500, 800]), xyz, ratios, max_angle_deg=45)


def test_unequal_rings_preserve_complex_ratios_and_bin_order() -> None:
    # At 5° interpolate halfway from 0° to 10° below and 1/4 from 0° to 20° above.
    pattern = _pattern((10, 0, 2j), (20, 30, -1), (350, 0, -2j), (0, 30, 1), (0, 0, 1))
    point = _point(5, 10)
    # The lower gain is (1 + 2j)/2, the upper gain is 0.5. Elevation weights are 2:1.
    expected = 0.5 + 2j / 3
    np.testing.assert_allclose(
        pattern.gain(point, [800, 500, 800]), [-1j * expected, expected, -1j * expected]
    )
    with pytest.raises(ValueError, match="absent"):
        pattern.gain(point, [501])
    with pytest.raises(ValueError, match="measured direction"):
        replace(pattern, max_angle_deg=None).gain(point, [500])
    np.testing.assert_array_equal(pattern.gain(_point(350, 0), [800, 500]), [-2, -2j])


def test_signed_null_at_the_seam_and_farthest_support() -> None:
    pattern = _pattern((350, 0, -1j), (10, 0, 1j))
    np.testing.assert_allclose(
        replace(pattern, max_angle_deg=10).gain(_point(0, 0), [500]), 0, atol=1e-14
    )
    # The closest point is only one degree away, but the other is nineteen.
    with pytest.raises(ValueError, match="max_angle_deg"):
        replace(pattern, max_angle_deg=18).gain(_point(9, 0), [500])


@pytest.mark.parametrize("sign", [-1, 1])
def test_pole_and_aligned_meridian_need_no_second_azimuth(sign: int) -> None:
    pattern = _pattern((127, sign * 90, 3), (0, sign * 60, -1))
    np.testing.assert_allclose(pattern.gain(_point(0, sign * 75), [500]), 1)
    np.testing.assert_allclose(pattern.gain(_point(25, sign * 90), [500]), 3)
    with pytest.raises(ValueError, match="bracket"):
        pattern.gain(_point(10, sign * 75), [500])


def test_no_extrapolation_or_interpolation_across_an_unsampled_arc() -> None:
    pattern = _pattern((0, 89, 1), (10, 89, 1))
    with pytest.raises(ValueError, match="bracket"):
        pattern.gain(_point(0, 88), [500])
    # All supporting directions are within two degrees of the target near the
    # pole. Angular distance alone cannot exclude a long gap around the ring.
    for end in (10, 180):
        pattern = _pattern((0, 89, 1), (end, 89, 1))
        with pytest.raises(ValueError, match="azimuth gap"):
            pattern.gain(_point(180 + end / 2, 89), [500])


def test_reject_ambiguous_or_non_unit_support() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _pattern((90, 0, 1), (450, 0, 2))
    with pytest.raises(ValueError, match="unit directions"):
        replace(_pattern((0, 0, 1)), directions_xyz=np.array([[1, 1, 0]]))


@pytest.mark.parametrize("bad", [True, 0, -1, 90, np.inf, np.nan, [30]])
def test_angular_limit_is_a_finite_scalar_in_degrees(bad: object) -> None:
    with pytest.raises(ValueError, match="max_angle_deg"):
        replace(_pattern((0, 0, 1)), max_angle_deg=bad)
