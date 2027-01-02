"""Offline side-window timing checks on synthetic paths and native-rate peaks."""

from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("h5py")
import numpy as np
import trimesh

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG, MeasuredResponse
from cabinrir.geometry import load_cabin_spec

pytestmark = pytest.mark.solvers_cpu

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from _arrivals import side

    return side


def test_sloped_glass_and_rear_seam(cli: ModuleType) -> None:
    env = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json").envelope
    z = (env.sill_height + env.cabin_height) / 2
    rear = 3.32 - (z - env.sill_height) / np.tan(np.deg2rad(82))
    # Halfway up the taper, each side is (0.80 + 0.69) / 2 from the center.
    assert cli._panel(env, np.array([1.8, -0.745, z])) == 0
    assert cli._panel(env, np.array([1.8, 0.745, z])) == 1
    assert cli._panel(env, np.array([rear, -0.6, z])) is None
    for x, y in ((rear, 0.745), (1.8, 0.8)):
        with pytest.raises(ValueError):
            cli._panel(env, np.array([x, y, z]))


def test_direct_and_competing_image_delays(cli: ModuleType) -> None:
    mesh = trimesh.creation.box(extents=(3.2, 1.4, 1.4))
    mesh.apply_translation([1.6, 0, 0.7])
    mesh.invert()
    tags = np.where(mesh.triangles_center[:, 1] < -0.69, "glass_side_rear", "door_panel")
    shell = SimpleNamespace(mesh=mesh, tags=tags)
    env = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json").envelope
    box = replace(
        env, cabin_length=3.2, cabin_height=1.4, cabin_width_shoulder=1.4, cabin_width_roof=1.4
    )
    mpv = SimpleNamespace(spec=SimpleNamespace(envelope=box), shell=shell)
    a, b = np.array([1.0, -0.5, 1.0]), np.array([1.5, -0.5, 0.9])
    clear, lag, gap = cli._paths(mpv, a, b)
    direct = np.hypot(0.5, 0.1)
    side = np.hypot(direct, 0.4)
    assert clear and np.isnan(lag[1]) and np.isnan(gap[1])
    assert lag[0] == pytest.approx((side - direct) * 24000 / 343.2)
    assert gap[0] == pytest.approx(lag[0])  # The nearest competitor is direct.
    # The shortest double image visits the ceiling and the left side.
    double = np.linalg.norm([0.5, 0.4, 0.9])
    assert cli._second_gap(shell, a, b, lag[0]) == pytest.approx((double - side) * 24000 / 343.2)
    a[1] = b[1] = -0.3
    b[2] = 1.0
    assert cli._paths(mpv, a, b)[2][0] == pytest.approx(0)  # ceiling ties the side


def test_roll_only_excess_delays_and_keep_fractional_centers(cli: ModuleType) -> None:
    level = np.zeros((2, 3, 80))
    level[:, :, 2] = 1
    level[0, :, 41] = 0.12
    level[1, :, 20] = 0.3
    peaks = cli._peaks(level, 0.1)
    assert peaks.dtype == bool and peaks.shape == level.shape
    assert not cli._peaks(level, 0.15)[0, :, 41].any()
    anchor = np.array([[4.25, 14.25, 24.25], [9.25, 9.26, 9.24]])
    lag = np.array([[36.75, 26.75, 16.75], [12.75, 12.75, 12.75]])
    # Only the correct yaw reaches sample 41. The other group tests +2 vs +2.01.
    hits = cli._controls(peaks, anchor, lag, 2)
    assert hits.dtype == bool and hits.shape == (3, 2, 3)
    assert hits[0, 0].all() and not hits[1:, 0].any()
    np.testing.assert_array_equal(hits[:, 1], [[True, False, True]] * 3)
    assert not cli._controls(peaks, anchor, lag, 1)[:, 1].any()
    lag[0, 0] = 60  # fits its own window but exceeds the record after rotation
    with pytest.raises(ValueError):
        cli._controls(peaks, anchor, lag, 2)


def test_direct_control_removes_one_offset_per_sweep(cli: ModuleType) -> None:
    yaw = np.arange(11)[:, None]
    flight = 30 + yaw * np.array([-1.0, 0.0, 1.0])
    onset = flight + yaw**2
    # Each wrong shift k leaves residuals of 0 and ±k (±(11-k) across the seam).
    assert "0.000, shifted 1.000–5.000" in cli._direct_control(onset, flight)


def test_compare_excludes_whole_groups_across_yaw_and_height(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_cabin_spec(ROOT / "configs/vehicles/mpv_3row.json")
    mics = np.zeros((14, 3))
    mics[:, 0] = np.arange(14) * 0.0001
    mouths = []
    for seat, x in enumerate(np.repeat([0.91, 1.81, 2.66], [2, 3, 3])):
        for angle in np.roll(MOUTH_ANGLES_DEG, seat):
            center = np.array([x - 0.635, 0, -0.3])
            theta = np.deg2rad(angle)
            direction = np.array([-np.cos(theta), -np.sin(theta), 0])
            samples = np.zeros((14, 180))
            lag = 16 + 5 * MOUTH_ANGLES_DEG.index(angle)
            # Onset at 8, left return above only the lower threshold, late global peak.
            samples[:, [8, 8 + lag, 155]] = [-0.5, 0.12, -1.0]
            mouths.append(MeasuredResponse(str(seat), center, direction, mics, angle, samples))

    def paths(mpv, source, mic):
        if not np.isclose(mic[0], 0.635):
            return True, np.full(2, np.nan), np.full(2, np.nan)
        yaw = round(np.rad2deg(np.arcsin(np.clip(-source[1] / 0.07, -1, 1))))
        lag = 16 + 5 * MOUTH_ANGLES_DEG.index(yaw)
        lags, gaps = np.array([lag, lag + 60.0]), np.full(2, 13.0)
        if yaw == 15 and mic[2] < 1.22:
            if source[0] < 1:
                lags[0] = gaps[0] = np.nan  # first row loses left
            elif source[0] < 2:
                gaps[1] = 12  # second row loses right at the guard boundary
            else:
                return False, lags, gaps  # third row loses both
        return True, lags, gaps

    monkeypatch.setattr(cli, "seated_mpv", lambda air: SimpleNamespace(spec=spec, shell=None))
    monkeypatch.setattr(cli, "verify_points", lambda shell, spec, src, rec, c: (src, rec))
    monkeypatch.setattr(cli, "_paths", paths)
    monkeypatch.setattr(cli, "_second_gap", lambda shell, s, r, lag: 2 if lag > 70 else np.inf)
    report = cli.compare(iter(mouths))
    assert "3/5" in report and "3/2 (55 arrivals per placement)" in report
    assert report.count(" | 22 | 22 |") == 3
    assert report.count(" | 33 | 0–0 | 33 | 0–0 | 0 |") == 3
    assert report.count(" | 0 | 0–0 | 0 | 0–0 | 0 |") == 3
