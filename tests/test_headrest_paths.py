"""Forward and reciprocal visibility in the occupied synthetic sedan."""

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("trimesh")
import numpy as np
from numpy.typing import NDArray

from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.geometry.interior import build_cabin
from cabinrir.solvers._specular import trace
from cabinrir.solvers.visibility import direct_visibility

pytestmark = pytest.mark.geometry

SEDAN = Path(__file__).resolve().parents[1] / "configs/vehicles/sedan.json"


def _crosses_headrest(s: NDArray[np.float64], r: NDArray[np.float64], width: float) -> bool:
    # Independently clip the segment to the two front boxes from the sedan dimensions.
    x = 0.84 - 0.02 + 0.34 * 1.22 * np.tan(np.deg2rad(22))
    z = (0.22 + 0.34) * 1.22
    assert np.all(s != r)  # All three coordinates vary along each ray in this array.
    for y in (-0.38, 0.38):
        box = np.array([[x, y - width / 2, z], [x + 0.12, y + width / 2, z + 0.20]])
        enter, leave = np.sort((box - s) / (r - s), axis=0)
        if max(0, enter.max()) < min(1, leave.min()):
            return True
    return False


def test_wider_front_headrests_block_three_direct_paths() -> None:
    spec = replace(load_cabin_spec(SEDAN), target_transition_hz=2000)
    assert spec.interior is not None
    widths = (0.253, 0.253, 0.18, 0.18, 0.18)
    wide = replace(spec, interior=replace(spec.interior, headrest_width=widths))
    devices = resolve_transducers(spec)
    assert resolve_transducers(wide) == devices
    sources = np.array([p.position_m for p in devices.speaker_layout])
    receivers = np.array([p.position_m for p in devices.mic_array_layout])
    assert sources.shape == (6, 3) and receivers.shape == (4, 3)

    baseline = build_cabin(spec, occupants=True, seed=19, c0=343)
    changed = build_cabin(wide, occupants=True, seed=19, c0=343)
    # Only the two front boxes displace additional air.
    extra = 2 * 0.12 * 0.20 * (widths[0] - 0.18)
    assert baseline.report.volume_m3 - changed.report.volume_m3 == pytest.approx(extra)
    lost = set()
    visible = 0
    for i, s in enumerate(sources, 1):
        for j, r in enumerate(receivers, 1):
            before, _ = trace(baseline.mesh, baseline.tags, s, r, direct_only=True)
            assert before == trace(baseline.mesh, baseline.tags, r, s, direct_only=True)[0]
            visible += before
            after, paths = trace(changed.mesh, changed.tags, s, r)
            reverse, echoes = trace(changed.mesh, changed.tags, r, s)
            assert (after, len(paths)) == (reverse, len(echoes))
            assert after == (before and not _crosses_headrest(s, r, widths[0]))
            if before and not after:
                assert paths
                lost.add((i, j))
    assert visible == 17
    assert lost == {(2, 3), (3, 2), (4, 1)}


def test_visibility_masks_keep_channel_order_and_flag_changed_paths() -> None:
    spec = load_cabin_spec(SEDAN)
    shell = build_cabin(spec, occupants=True, seed=19)
    devices = resolve_transducers(spec)
    sources = np.array([p.position_m for p in devices.speaker_layout])
    receivers = np.array([p.position_m for p in devices.mic_array_layout])
    rs = np.array([0, 0.005, 0.005, 0.005, 0, 0.005])
    rr = np.full(len(receivers), 0.005)
    result = direct_visibility(
        shell,
        spec=spec,
        source_positions=sources,
        receiver_positions=receivers,
        source_radii_m=rs,
        receiver_radii_m=rr,
    )
    reverse = direct_visibility(
        shell,
        spec=spec,
        source_positions=receivers,
        receiver_positions=sources,
        source_radii_m=rr,
        receiver_radii_m=rs,
    )
    assert result.visible.shape == result.stable.shape == (6, 4)
    assert not result.visible.flags.writeable and not result.stable.flags.writeable
    np.testing.assert_array_equal(result.visible, reverse.visible.T)
    np.testing.assert_array_equal(result.stable, reverse.stable.T)
    assert (result.visible & result.stable).any() and (~result.visible & result.stable).any()
    changed = set()
    for i, s in enumerate(sources):
        for j, r in enumerate(receivers):
            nominal = trace(shell.mesh, shell.tags, s, r, direct_only=True)[0]
            assert result.visible[i, j] == nominal
            # Shift movable speakers and every mic forward by their allowed distance.
            moved = trace(
                shell.mesh, shell.tags, s - [rs[i], 0, 0], r - [rr[j], 0, 0], direct_only=True
            )
            if moved[0] != nominal:
                changed.add((i + 1, j + 1))
                assert not result.stable[i, j]
    assert changed == {(3, 2), (4, 1)}


def test_visibility_checks_endpoints_and_displacement_radii() -> None:
    spec = load_cabin_spec(SEDAN)
    shell = build_cabin(spec, occupants=True, seed=19)
    a, b = [0.84, -0.05, 1.07], [0.84, -0.048, 1.07]
    points = dict(spec=spec, source_positions=[a], receiver_positions=[b])
    for bad in (0.0, [-1], [True], [np.nan], [np.inf], [[0]], [0, 1], np.ma.array([0])):
        with pytest.raises(ValueError, match="source_radii_m"):
            direct_visibility(shell, **points, source_radii_m=bad, receiver_radii_m=[0])
    with pytest.raises(ValueError, match="receiver_radii_m"):
        direct_visibility(shell, **points, source_radii_m=[0], receiver_radii_m=[])
    for rs, rr, stable in [(0, 0, True), (0.001, 0.001, False), (0.001, 0, True)]:
        check = direct_visibility(shell, **points, source_radii_m=[rs], receiver_radii_m=[rr])
        assert check.visible[0, 0] and check.stable[0, 0] == stable
    for receiver, error in [(a, "coincide"), ([0, 0, -1], "receiver 0")]:
        with pytest.raises(ValueError, match=error):
            direct_visibility(
                shell,
                spec=spec,
                source_positions=[a],
                receiver_positions=[receiver],
                source_radii_m=[0],
                receiver_radii_m=[0],
            )
