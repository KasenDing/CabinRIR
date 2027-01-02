"""Offline seat order, coherent path sums and level ranges across occupancy cases."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np

pytestmark = pytest.mark.solvers_cpu

SCRIPT = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/archive/compare_occupancy.py")
)


@pytest.mark.parametrize(
    "listener, seat, center", [("FP", 1, 0.38), ("BL", 2, -0.44), ("BR", 4, 0.44)]
)
def test_listener_stays_in_place_while_other_passengers_vary(
    listener: str, seat: int, center: float
) -> None:
    masks = list(SCRIPT["masks"](listener))
    assert len(set(masks)) == 8
    assert [sum(mask) for mask in masks] == [1, 2, 2, 2, 3, 3, 3, 4]
    assert all(len(mask) == 5 and not mask[0] and mask[seat] for mask in masks)
    left, right = SCRIPT["receivers"](listener)
    np.testing.assert_allclose(left.position_m[1:], [center - 0.10, 0.942])
    np.testing.assert_allclose(right.position_m[1:], [center + 0.10, 0.942])


def test_omit_whole_occupant_path_before_taking_band_power() -> None:
    wall = SimpleNamespace(tag="door_panel")
    person = SimpleNamespace(tag="occupant")
    direct = np.array([1j, 1, 1, 1, 1j, 1j])
    bounce = np.array([-1j, 1, 1j, -1j, 0, 0])
    double = np.array([1, 0, -1, -1, -1j, -1j])
    paths = (
        SimpleNamespace(transfer=direct, reflections=()),
        SimpleNamespace(transfer=bounce, reflections=(wall,)),
        SimpleNamespace(transfer=double, reflections=(wall, person)),
    )
    response = SimpleNamespace(paths=paths, total=direct + bounce + double)
    # The wall cancels the first bin. The occupant cancels the entire last band.
    np.testing.assert_allclose(SCRIPT["band_power"](response), [[2.5, 1, 0], [2, 2, 1]])


def test_level_ranges_use_every_case_and_keep_silence_local() -> None:
    power = np.array([[[1, 2], [3, 0]], [[100, 0], [3, 0]], [[10, 1], [30, 0]]])
    with np.errstate(divide="raise", invalid="raise"):
        levels = SCRIPT["ranges_db"](power)
    # Left peaks in the second case, right in the third. Taking the
    # difference between ranges would miss half of the paired variation.
    np.testing.assert_allclose(levels, [[20, np.nan], [10, np.nan], [20, np.nan]])


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf])
def test_reject_invalid_power_even_with_a_silent_case(bad: float) -> None:
    with pytest.raises(ValueError):
        SCRIPT["ranges_db"](np.array([[0.0, bad]]))


def test_driver_to_back_right_checks_all_eight_meshes() -> None:
    pytest.importorskip("cadquery")
    report = SCRIPT["compare"]("BR", 3)
    assert "None | 27 / 17" in report and "FP+BL+BM | 22 / 18" in report
    assert "silent" not in report
    line = next(row for row in report.splitlines() if row.startswith("Left | 2000 |"))
    # Moving the only extra passenger covers the full left-probe range.
    # Dropping body reflections leaves a smaller, nonzero change.
    actual = [float(cell) for cell in line.split(" | ")[2:]]
    np.testing.assert_allclose(actual, [0.335, 0.335, 0.168], atol=0.001)
