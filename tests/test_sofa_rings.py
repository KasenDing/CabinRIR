"""Local pressure interpolation on measured elevation rings, without a CAD install."""

from dataclasses import replace

import pytest

pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.rendering import SofaDirectivity, SofaPhaseCenter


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


def test_magnitude_interpolation_uses_the_same_support_before_squaring() -> None:
    pattern = _pattern((350, 0, -1j), (10, 0, 3j))
    target = _point(0, 0)
    # Opposite phases give |mean(g)|² = 1, mean(|g|)² = 4 and mean(|g|²) = 5.
    np.testing.assert_allclose(abs(pattern.gain(target, [500])) ** 2, [1])
    np.testing.assert_allclose(pattern.interpolated_magnitude(target, [500]) ** 2, [4])
    aligned = replace(pattern, phase_center=SofaPhaseCenter((0.01, 0.1, 0.02)))
    np.testing.assert_allclose(aligned.interpolated_magnitude(target, [800, 500, 800]), [2] * 3)
    np.testing.assert_array_equal(aligned.interpolated_magnitude(_point(10, 0), [500]), [3])
    with pytest.raises(ValueError, match="max_angle_deg"):
        replace(pattern, max_angle_deg=18).interpolated_magnitude(_point(9, 0), [500])
    with pytest.raises(ValueError, match="absent"):
        pattern.interpolated_magnitude(target, [501])


def test_known_delay_prevents_a_false_null_and_preserves_exact_samples() -> None:
    # At 800 Hz the two samples advance and lag by a quarter period.
    center = SofaPhaseCenter((0, 0.2, 0), c0=320)
    ordinary = _pattern((330, 0, 1), (30, 0, -1))
    aligned = replace(ordinary, phase_center=center)
    np.testing.assert_allclose(ordinary.gain(_point(0, 0), [800]), 0, atol=1e-14)
    np.testing.assert_allclose(aligned.gain(_point(0, 0), [800]), 1, atol=1e-14)
    np.testing.assert_array_equal(aligned.gain(_point(30, 0), [800, 500]), [1j, -1])
    with pytest.raises(ValueError, match="max_angle_deg"):
        replace(aligned, max_angle_deg=29).gain(_point(0, 0), [800])
    with pytest.raises(ValueError, match="absent"):
        aligned.gain(_point(0, 0), [801])


@pytest.mark.parametrize("front", [False, True])
def test_restore_plane_wave_phase_at_query_across_rings(front: bool) -> None:
    f = np.array([500, 800, 2000])
    center = SofaPhaseCenter((0.03, -0.06, 0.04), c0=348)
    points = np.array([_point(a, e) for a in (350, 20) for e in (0, 30)])
    target = _point(8, 12)
    if front:
        points, target = points[:, ::-1], target[::-1]
    delay = (points[0] - points) @ center.offset_m / center.c0
    data = np.exp(-2j * np.pi * delay[:, None] * f)
    pattern = SofaDirectivity(
        "source",
        f,
        points,
        data,
        max_angle_deg=40,
        phase_center=center,
        ring_axis="x" if front else "z",
    )
    bins = f[[2, 0, 2, 1]]
    expected = np.exp(-2j * np.pi * bins * ((points[0] - target) @ center.offset_m) / center.c0)
    np.testing.assert_allclose(pattern.gain(target, bins), expected, atol=1e-14)


@pytest.mark.parametrize("sign", [-1, 1])
def test_front_pole_and_bracketing_ring(sign: int) -> None:
    # +X or -X, then two points 30° from that pole, on either side of +Z.
    directions = np.array(
        [[sign, 0, 0], [sign * np.sqrt(3) / 2, -0.3, 0.4], [sign * np.sqrt(3) / 2, 0.3, 0.4]]
    )
    ratios = np.array([[1], [2j], [-1j]])
    pattern = SofaDirectivity("source", np.array([500]), directions, ratios, 25, ring_axis="x")
    target = _point(0, sign * 75)[::-1]
    np.testing.assert_allclose(pattern.gain(target, [500]), [0.5 + 0.25j])
    np.testing.assert_array_equal(pattern.gain(directions[0], [500]), [1])
    with pytest.raises(ValueError, match="bracket"):
        replace(pattern, directions_xyz=directions[:2], _ratios=ratios[:2]).gain(target, [500])
    with pytest.raises(ValueError, match="max_angle_deg"):
        replace(pattern, max_angle_deg=16).gain(target, [500])
    with pytest.raises(ValueError, match="max_angle_deg"):
        replace(pattern, max_angle_deg=None)
    with pytest.raises(ValueError, match="ring_axis"):
        replace(pattern, ring_axis="y")


def test_phase_center_requires_valid_geometry_and_interpolation() -> None:
    for offset in ([1, 2], [1, True, 3], [1, np.nan, 3], [[1, 2, 3]]):
        with pytest.raises(ValueError, match="offset_m"):
            SofaPhaseCenter(offset)
    for speed in (0, -343, True, np.inf, [343]):
        with pytest.raises(ValueError, match="c0"):
            SofaPhaseCenter((0, 0, 0), c0=speed)
    pattern = _pattern((0, 0, 1))
    with pytest.raises(ValueError, match="SofaPhaseCenter"):
        replace(pattern, phase_center=(0, 0, 0))
    with pytest.raises(ValueError, match="max_angle_deg"):
        replace(pattern, phase_center=SofaPhaseCenter((0, 0, 0)), max_angle_deg=None)
    large = SofaPhaseCenter((0, 1e308, 0))
    with pytest.raises(ValueError, match="nonfinite"):
        replace(_pattern((0, 0, 1), (60, 0, 1)), phase_center=large).gain(_point(30, 0), [800])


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
