"""Independent, offline power checks for turned targets and forward interferers."""

from itertools import permutations
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.calibration.mcvampire import MOUTH_ANGLES_DEG as ANGLES


@pytest.fixture
def surfaces(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import check_steering_surfaces

    return check_steering_surfaces


def gain(beam: np.ndarray, sweep: np.ndarray) -> float:
    # Normalize each frequency separately, then sum powers before taking the ratio.
    power = sum(
        abs(np.vdot(a, m)) ** 2 / np.vdot(a, a).real for a, m in zip(beam.T, sweep.T, strict=True)
    )
    return 10 * np.log10(power * len(sweep) / np.vdot(sweep, sweep).real)


def test_complex_gain_and_ordered_changes(surfaces: ModuleType) -> None:
    rng = np.random.default_rng(226)
    shape = (3, 3, len(ANGLES), 4, 2)
    candidate, reference, measured = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    target, noise = surfaces.powers(candidate, measured)
    dt, di, dsir = surfaces.changes(candidate, reference, measured)
    assert dt.shape == target.shape == (3, 10)
    assert di.shape == dsir.shape == noise.shape == (6, 10)
    for row, (t, i) in enumerate(permutations(range(3), 2)):
        for col, yaw in enumerate(a for a in ANGLES if a):
            index = t, ANGLES.index(yaw)
            wanted, other = measured[index], measured[i, ANGLES.index(0)]
            a, b = candidate[index], reference[index]
            gt, gi = gain(a, wanted), gain(a, other)
            change_t = gt - gain(b, wanted)
            change_i = gi - gain(b, other)
            assert target[t, col] == pytest.approx(gt)
            assert noise[row, col] == pytest.approx(gi)
            assert dt[t, col] == pytest.approx(change_t)
            assert di[row, col] == pytest.approx(change_i)
            assert dsir[row, col] == pytest.approx(change_t - change_i)

    # The matched reference reaches the Cauchy-Schwarz bound on its own target.
    matched, _ = surfaces.powers(reference, reference)
    np.testing.assert_allclose(matched, 10 * np.log10(4), rtol=0, atol=1e-12)
    loss, _, _ = surfaces.changes(candidate, reference, reference)
    assert np.all(loss <= 1e-12)


def test_invalid_sweeps_or_beams(surfaces: ModuleType) -> None:
    x = np.ones((3, len(ANGLES), 2, 3), dtype=complex)
    for bad in (x[:1], x[:, :-1], x[:, 0], x[..., :0]):
        with pytest.raises(ValueError):
            surfaces.powers(bad, bad)
    with pytest.raises(ValueError):
        surfaces.powers(x[..., :1], x)
    for value in (0, np.nan, np.inf):
        bad = x.copy()
        bad[1, -1] = value
        with pytest.raises(ValueError):
            surfaces.changes(x, bad, x)
        with pytest.raises(ValueError):
            surfaces.powers(x, bad)
    silent = x.copy()
    silent[0, ANGLES.index(0)] = 0
    with pytest.raises(ValueError):
        surfaces.powers(x, silent)
    with pytest.raises(ValueError):  # finite, nonzero input with an exact beam null
        surfaces.powers(x, x * np.array([1, -1])[:, None])


def test_coherent_omission_and_unexposed_targets(surfaces: ModuleType) -> None:
    shape = (2, len(ANGLES), 2, 1)
    direct = np.ones(shape, dtype=complex)
    # One turned sweep gets two opposing returns at its second mic.
    left = np.zeros(shape, dtype=complex)
    left[0, ANGLES.index(-15), 1] = 1j
    report = surfaces.compare(direct, {"left": left, "right": -left}, direct)
    rows = [row.split("|") for row in report.splitlines()[2:]]
    assert [row[1].strip() for row in rows] == ["All reflections", "left", "right"]
    assert [int(row[2]) for row in rows] == [0, 1, 1]
    # Identical measured sources make ΔSIR invariant under every beam.
    assert all(int(row[8]) == int(row[9]) == 0 for row in rows)
    with pytest.raises(ValueError, match="surface"):
        surfaces.compare(direct, {"missing": left[:, 0]}, direct)
