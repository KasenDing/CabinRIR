"""Offline tests for the two physical and two mirrored probes."""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> dict:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / "archive" / "check_rigid_floor.py"))


@pytest.fixture
def experiment(script: dict) -> tuple:
    t = np.arange(140) / 40_000
    x = script["free"].pulse(t)
    r = np.array([36, 40]) * t[1] * cpu.C0
    direct = np.stack([np.roll(x, n) for n in (10, 14)])
    image = np.stack([np.roll(x, n) for n in (36, 40)]) / (4 * np.pi * r[:, None])
    air = np.vstack((direct, image))
    reverse = direct + image
    box = np.vstack((reverse, np.zeros_like(image)))
    return script["compare"], t, r, air, box, reverse, image


@pytest.mark.parametrize("midpoint", [-0.005, 0.0, 0.005])
def test_mirror_preserves_lateral_position(script: dict, midpoint: float) -> None:
    receivers = np.array([[0.16, -0.07, 0.13], [-0.06, 0.04, 0.21]])
    original = receivers.copy()
    reflected = script["mirror_points"](receivers, midpoint)
    np.testing.assert_array_equal(receivers, original)
    np.testing.assert_array_equal(reflected[:, :2], original[:, :2])
    np.testing.assert_allclose((reflected[:, 2] + original[:, 2]) / 2, midpoint, atol=1e-15)


def test_offset_phase_and_spreading_against_both_images(script: dict, experiment: tuple) -> None:
    _, t, effective, *_, image = experiment
    delta = np.array([0.004, -0.006])
    physical = effective - delta
    # R1 is exact. Give R2 a small causal perturbation with maximum error at 1200 Hz.
    pressure = image.copy()
    pressure[1] += 0.01 * (np.roll(image[1], 1) + np.roll(image[1], 2))
    f = np.arange(1200, 1801, 12.5)
    delay = np.exp(-2j * np.pi * f * t[1])
    relative = np.vstack((np.ones_like(f), 1 + 0.01 * (delay + delay**2)))
    phase = -2 * np.pi * delta[:, None] * f / cpu.C0
    actual = relative * (physical / effective)[:, None] * np.exp(1j * phase)
    center = np.flatnonzero(f == 1500)[0]
    expected = np.column_stack(
        (
            delta,
            phase[:, center],
            np.angle(actual[:, center]),
            abs(actual - 1).max(axis=1),
            abs(relative - 1).max(axis=1),
        )
    )
    result = script["offset_metrics"](t, physical, effective, pressure)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-13)


def test_separate_image_and_discrete_references(experiment: tuple) -> None:
    compare, t, r, air, box, reverse, image = experiment
    result = compare(t, r, air, box, reverse, None)
    np.testing.assert_allclose(result, np.zeros((2, 6)), atol=1e-13)
    # The FCC prediction uses the original points. Moving the free-air reference
    # alone must affect only the reported mirror gap.
    air[3] *= 0.9
    result = compare(t, r, air, box, reverse, image)
    expected = np.zeros_like(result)
    expected[1, 2] = 0.1
    np.testing.assert_allclose(result, expected, atol=1e-13)
    with pytest.raises(ValueError, match="discrete"):
        compare(t, r, air, box, reverse, None)
    with pytest.raises(ValueError, match="discrete"):
        compare(t, r, air, box, reverse, image[::-1])
    air[3] *= -1
    with pytest.raises(ValueError, match="mirror"):
        compare(t, r, air, box, reverse, image)


def test_require_shadow_and_reciprocity(experiment: tuple) -> None:
    compare, t, r, air, box, reverse, image = experiment
    with pytest.raises(ValueError, match="records"):
        compare(t, r, air, box[:2], reverse, image)
    with pytest.raises(ValueError, match="reciprocity"):
        compare(t, r, air, box, reverse[::-1], image)
    box[3, -1] = 1e-16
    with pytest.raises(ValueError, match="shadow"):
        compare(t, r, air, box, reverse, image)


@pytest.mark.parametrize("fault", ["sign", "late", "gain", "shift"])
def test_reject_matching_but_unphysical_images(experiment: tuple, fault: str) -> None:
    compare, t, r, air, box, reverse, image = experiment
    if fault == "sign":
        image[0] *= -1
    elif fault == "late":
        # An extra sample can pass both peak error limits yet fail the window check.
        image[0, -1] = 0.001
    elif fault == "gain":
        image[0] *= 2
    else:
        image[0] = np.roll(image[0], 1)
    air[2:] = image
    box[:2] = air[:2] + image
    with pytest.raises(ValueError, match="image envelope"):
        compare(t, r, air, box, box[:2], None)
