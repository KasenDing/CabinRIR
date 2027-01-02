"""Offline checks for held-out timing references and blocked image paths."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, MeasuredResponse
from cabinrir.geometry import load_cabin_spec
from cabinrir.solvers._specular import Reflection
from cabinrir.solvers.visibility import DirectVisibility

pytestmark = pytest.mark.solvers_cpu

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from _arrivals import blocked

    return blocked


def test_visible_only_clock_and_fractional_flight(cli: ModuleType) -> None:
    samples = np.zeros((2, 3, 32))
    samples[0, range(3), [6, 10, 20]] = -1
    samples[1, range(3), [10, 11, 12]] = 1
    samples[0, 2, 2] = -0.1
    flight = np.array([[2.5, 4, 3], [2, 1, 4]])
    visible = np.array([[True, True, False], [False, True, False]])
    # The two visible offsets at seat one are 3.5 and 6. Seat two uses only its middle mic.
    actual = cli.excess_samples(samples, flight, visible, 0.1)
    np.testing.assert_allclose(actual, [[-1.25, 1.25, -5.75], [-2, 0, -2]])
    assert cli.excess_samples(samples, flight, visible, 0.2)[0, 2] == 12.25


def test_reject_bad_timing_inputs(cli: ModuleType) -> None:
    x = np.ones((2, 3, 5))
    t = np.ones((2, 3))
    mask = t.astype(bool)
    for fraction in (True, 0, 1.1, np.nan):
        with pytest.raises(ValueError):
            cli.excess_samples(x, t, mask, fraction)
    for invalid in (x[0], x[..., :0], x * np.nan, x.astype(complex)):
        with pytest.raises(ValueError):
            cli.excess_samples(invalid, t, mask, 0.1)
    for bad in (mask[:, :2], mask & [[True], [False]], t):
        with pytest.raises(ValueError):
            cli.excess_samples(x, t, bad, 0.1)
    for flight in (t[:, :2], -t, t * np.inf):
        with pytest.raises(ValueError):
            cli.excess_samples(x, flight, mask, 0.1)
    mask[1, 2] = False
    x[1, 2] = 0
    with pytest.raises(ValueError, match="silent"):
        cli.excess_samples(x, t, mask, 0.1)


def test_shortest_route_can_change_order(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    shell = SimpleNamespace(mesh=None, tags=())
    a, b = np.zeros(3), np.array([4, 0, 0])

    def hit(x, y):
        return Reflection((x, y, 0.0), "door_panel", 1.0)

    monkeypatch.setattr(cli, "trace", lambda *args: (False, (hit(2, 3),)))
    monkeypatch.setattr(cli, "trace_pairs", lambda *args: ((hit(1, 1), hit(3, 1)),))
    monkeypatch.setattr(
        cli, "trace_triples", lambda *args: ((hit(1, 0.75), hit(2, 0.75), hit(3, 0.75)),)
    )
    clear, two, three = cli._paths(shell, a, b, triples=True)
    assert not clear
    assert two == pytest.approx((2 * np.sqrt(2) - 2) * 24000 / 343.2)
    assert three == pytest.approx(0.5 * 24000 / 343.2)
    monkeypatch.setattr(cli, "trace", lambda *args: (False, ()))
    monkeypatch.setattr(cli, "trace_pairs", lambda *args: ())
    assert cli._paths(shell, a, b, triples=False) == (False, np.inf, np.inf)


def test_common_references_and_missing_routes(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json")
    mics = np.zeros((14, 3))
    mics[:, 0] = np.arange(14) * 343.2 / 24000
    raw = np.zeros((14, 40))
    # Mouth at x = -1 sample of flight. M1–9 have 6 samples of excess, M10–14 none.
    raw[range(14), np.arange(14) + 5 + 6 * (np.arange(14) < 9)] = 1
    center = np.array([0.07 - 343.2 / 24000, 0, 0])
    mouth = MeasuredResponse("mouth", center, np.array([-1.0, 0, 0]), mics, 0, raw)

    def paths(shell, source, mic, *, triples):
        channel = round((mic[0] - source[0]) * 24000 / 343.2)
        if channel == 1:
            return False, np.inf, 6.0 if triples else np.inf
        if channel <= 9 and mic[2] > 1.25:
            return False, 6.0, 6.0
        return True, 0.0, 0.0

    monkeypatch.setattr(cli, "seated_mpv", lambda air: SimpleNamespace(spec=spec, shell=None))
    monkeypatch.setattr(cli, "verify_points", lambda shell, spec, src, rec, c: (src, rec))
    monkeypatch.setattr(cli, "_paths", paths)
    report = cli.compare(iter([mouth] * 8))
    assert "40 total" in report  # Exclude M2–9 at every height even where visible.
    assert "advances 0 existing predictions" in report
    assert "| 0.05 | 1.27 | 2 | 72 | 8 | 6.000 | 6.000 | 6.000 | 0.000 | 64 |" in report
    assert "| 0.10 | 1.21 | 2 | 8 | 8 | — | — | — | — | — |" in report
    assert "| 0.20 | 1.21 | 3 | 8 | 0 | 6.000 | 6.000 | 6.000 | 0.000 | 8 |" in report


def test_yaw_changes_hold_out_mics_across_all_heights(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json")
    mics = np.zeros((14, 3))
    mics[:, 2] = np.arange(14) * 0.001  # Rotation leaves flight to each mic unchanged.
    mouths = []
    for i, angle in enumerate(reversed(MOUTH_ANGLES_DEG)):
        theta = np.deg2rad(angle)
        direction = np.array([-np.cos(theta), -np.sin(theta), 0])
        raw = np.zeros((14, 64))
        onset = np.full(14, 10 + 2 * i)  # Independent clock per sweep.
        onset[0] += 8 + {60: -2, 45: 4}.get(angle, 0)  # Fixed channel delay plus onset change.
        onset[2:10] += i  # Contaminate the clock if the high placement is ignored.
        raw[range(14), onset] = -1
        mouths.append(MeasuredResponse("mouth", np.zeros(3), direction, mics, angle, raw))

    def visibility(shell, *, receiver_positions, **kwargs):
        z = receiver_positions[0, 2]
        clear = np.ones((8 * len(mouths), 14), dtype=bool)
        clear[1:3, 0] = False  # Seat one, M1 blocked at +60° and +45°.
        clear[len(mouths) - 1, 1] = False  # Only one transition at the end of this seat.
        if z > 1.25:
            clear[: len(mouths), 2:10] = False
        stable = np.ones_like(clear)
        stable[3, 0] = z < 1.22  # Clear side of the +45° to +30° pair.
        return DirectVisibility(clear, stable)

    def paths(shell, source, mic, *, triples):
        lag = 3.0 if mic[2] == source[2] else np.inf
        return False, lag, lag

    monkeypatch.setattr(cli, "seated_mpv", lambda air: SimpleNamespace(spec=spec, shell=None))
    monkeypatch.setattr(cli, "direct_visibility", visibility)
    monkeypatch.setattr(cli, "_paths", paths)
    report = cli.compare_yaw(iter(mouths * 8))
    assert "4, 14, 14, 14, 14, 14, 14, 14" in report
    # Blocked minus clear is -2 at the 30° step and +4 at the 15° step. M2 has no route.
    assert "| 0.10 | 1.21 | All | 3 | 1 | 1.000 | 3.000 | 3.000 | 3.000 | 1 |" in report
    assert "| 0.05 | 1.21 | Stable 15° | 1 | 0 | 4.000 | 3.000 | 4.000 | 1.000 | 1 |" in report
    assert "| 0.20 | 1.24 | Stable 15° | 0 | 0 | — | — | — | — | — |" in report
    assert "| 1.21 | S1 | M1 | 90 | 60 | yes | -2.000 | 3.000 |" in report
    assert "| 1.24 | S1 | M1 | 30 | 45 | unresolved | 4.000 | 3.000 |" in report
