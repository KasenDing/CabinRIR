"""Exact pressure images and a controlled clock offset without PFFDTD."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def floor(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _floor_crossover

    return _floor_crossover


def records(lag_s: float) -> tuple[np.ndarray, ...]:
    t = np.arange(140) / 40_000
    source = np.array([0.0, 0.0, 0.12])
    receivers = np.array([[0.0, 0.0, 0.21], [0.16, 0.0, 0.13]])

    def pulse(distance: np.ndarray) -> np.ndarray:
        delay = distance[:, None] / 343.2 + lag_s
        u = t - delay
        x = np.exp(-0.5 * (u / 0.00016 - 6) ** 2)
        x[(u < 0) | (u > 0.00192)] = 0
        return x / (4 * np.pi * distance * x.sum(axis=1))[:, None]

    air = pulse(np.array([0.09, np.hypot(0.16, 0.01)]))
    box = air + pulse(np.array([0.33, np.hypot(0.16, 0.25)]))
    return t, source, receivers, air, box


@pytest.mark.parametrize("us", [-6, 0, 6])
def test_shared_signed_delay_on_exact_images(floor: ModuleType, us: int) -> None:
    t, source, receivers, air, box = records(us * 1e-6)
    # A contaminated second reference must never change the correction.
    air[1] *= -1
    rows = floor.compare_clocks(t, source, receivers, air, box, box, 0.0)
    assert len(rows) == 8
    for index, row in enumerate(rows):
        rate, method, lag, probe, error, level, phase, _, _, reverse = row.split(" |")[:-1]
        assert int(rate) == (16_000 if index < 4 else 48_000)
        assert probe.strip() == f"R{index % 2 + 1}"
        corrected = index % 4 >= 2
        assert method.strip() == ("R1" if corrected else "clock")
        assert float(lag) == pytest.approx(us if corrected else 0, abs=0.02)
        if corrected or not us:
            assert float(error) < 0.0002
            assert float(level) < 0.001
            assert float(phase) < 0.0002
        else:
            assert float(error) > 0.04
        assert float(reverse) == 0


def test_resistive_comparison_retains_causal_tail(floor: ModuleType) -> None:
    t, source, receivers, air, _ = records(0)
    box = air + np.stack(
        [floor.image_response(t, a, h, 0.5, order=96)[0] for a, h in [(0.0, 0.33), (0.16, 0.25)]]
    )
    rows = floor.compare_clocks(t, source, receivers, air, box, box, 0.5)
    for row in rows:
        # The geometric branch omits the finite-distance tail on both microphones.
        assert 0.005 < float(row.split("|")[4]) < 0.10


def test_reject_clock_gain_order_and_ripple(floor: ModuleType) -> None:
    t, source, receivers, air, box = records(0)
    for bad in (box * 2, box[::-1], np.roll(box, 2, axis=1)):
        with pytest.raises(ValueError, match="envelope"):
            floor.compare_clocks(t, source, receivers, air, bad, bad, 0.0)
    with pytest.raises(ValueError, match="reciprocity"):
        floor.compare_clocks(t, source, receivers, air, box, box[::-1], 0.0)
    ripple = np.ones((2, 49))
    ripple[1, 20] += 0.03
    with pytest.raises(ValueError, match="step"):
        floor.check_overlap(ripple, np.stack((box, box)))
