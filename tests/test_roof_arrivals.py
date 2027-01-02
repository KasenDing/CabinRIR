"""Offline arrival checks with a flat reflector and invented mouth sweeps."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("h5py")
import numpy as np
import trimesh

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, MeasuredResponse

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _arrivals import roof

    return roof


def test_earliest_roof_and_equally_close_side_wall(cli: ModuleType) -> None:
    mesh = trimesh.creation.box(extents=(2, 2, 2))
    mesh.invert()
    tags = np.where(mesh.triangles_center[:, 2] == 1, "headliner", "door_panel")
    shell = SimpleNamespace(mesh=mesh, tags=tags)
    a, b = np.array([0.0, 0.5, 0.5]), np.array([0.4, 0.5, 0.5])
    clear, lag, multiple, rival = cli._paths(shell, a, b)
    assert clear and not multiple and rival
    assert lag == pytest.approx((np.hypot(0.4, 1) - 0.4) * 24000 / 343)
    tags[mesh.triangles_center[:, 1] == 1] = "headliner"
    assert cli._paths(shell, b, a)[2:] == (True, False)


def test_proxy_timing_gain_polarity_and_invalid_audio(cli: ModuleType) -> None:
    x = np.zeros((2, 80))
    x[0, [5, 8, 22]] = [0.1, 1, -0.2]
    x[1, [12, 26]] = [-5, 1]
    waves, offsets = cli._windows(x)
    np.testing.assert_array_equal(offsets, [3, 0])
    np.testing.assert_allclose(waves[:, 14], [0.2, 0.2])
    for bad in (x * 0, x * np.nan, x[:, :40]):
        with pytest.raises(ValueError):
            cli._windows(bad)


def test_fractional_delays_and_angle_invariant_hits(cli: ModuleType) -> None:
    peaks = np.zeros((2, 3, 50), dtype=bool)
    peaks[:, :, 10] = True
    lags = np.array([[11, 11.01, 12], [10, 10, 10]])
    assert cli._controls(peaks, lags, 1) == (4, 4, 4, 3)
    assert cli._controls(peaks, lags, 2) == (6, 6, 6, 6)
    for lag in (2, 47, np.nan):
        lags[1, 1] = lag
        with pytest.raises(ValueError, match="search window"):
            cli._controls(peaks, lags, 2)


def test_true_yaw_beats_every_shift_on_seats_visible_throughout(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    mouths = []
    mics = np.zeros((14, 3))
    mics[:2, 1] = [-0.03, 0.03]  # Tie at 0°. Only mic 1 has a signal.
    mics[2:, 1] = 0.5
    for seat, x in enumerate(np.repeat([0.91, 1.81, 2.66], [2, 3, 3])):
        center = np.array([x - 0.635, 0, -0.3])
        for angle in np.roll(MOUTH_ANGLES_DEG, seat):
            theta = np.deg2rad(angle)
            direction = np.array([-np.cos(theta), -np.sin(theta), 0])
            samples = np.zeros((14, 80))
            lag = 8 + 3 * MOUTH_ANGLES_DEG.index(angle)
            samples[0, [5, 5 + lag]] = [1, -0.12]
            mouths.append(MeasuredResponse(str(seat), center, direction, mics, angle, samples))

    def paths(shell, src, mic):
        assert mic[1] == pytest.approx(-0.53)
        angle = round(np.rad2deg(np.arcsin(np.clip((-0.5 - src[1]) / 0.07, -1, 1))))
        lag = 8 + 3 * MOUTH_ANGLES_DEG.index(angle)
        if src[0] < 1 and angle == 15 and mic[2] < 1.22:
            return True, np.nan, False, False
        return True, lag, False, False

    monkeypatch.setattr(cli, "build_cabin", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "verify_points", lambda shell, spec, src, rec, c: (src, rec))
    monkeypatch.setattr(cli, "_paths", paths)
    report = cli.compare(iter(mouths))
    # A single missing angle at one height excludes both front seats at every height.
    assert report.count("| 66 | 0–0 | 0") == 6
    assert report.count("| 0 | 0–0 | 66") == 6
    with pytest.raises(ValueError, match="angle"):
        cli.compare([mouths[1], *mouths[1:]])
