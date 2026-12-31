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
