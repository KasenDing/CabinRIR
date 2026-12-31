"""Independent endpoint responses and path-dependent changes in the MPV array."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def ratios(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _cross_ratios

    return _cross_ratios


def test_endpoint_gains_cancel_but_physical_channel_order_matters(ratios: ModuleType) -> None:
    rng = np.random.default_rng(19)

    def random(shape: tuple[int, ...]) -> np.ndarray:
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    field = random((8, 14, 21))
    other = random(field.shape)
    measured = field * random((8, 1, 21)) * random((1, 14, 21))
    measured[:, 12] *= -1
    assert ratios.cross_errors(field, measured).max() < 1e-14
    reference = ratios.cross_errors(other, field)
    np.testing.assert_allclose(ratios.cross_errors(other, measured), reference, atol=1e-14, rtol=0)
    for wrong in (field[::-1], field[:, ::-1], field.conj(), abs(field)):
        assert ratios.cross_errors(wrong, measured).mean() > 0.1


@pytest.mark.parametrize("mic, weight", [(0, 0.5), (12, 1.0)])
def test_one_reversed_link_affects_only_incident_pairs(
    ratios: ModuleType, mic: int, weight: float
) -> None:
    # [1:1] and [-1:1] are orthogonal. Only one frequency and one mic change.
    x = np.ones((8, 14, 21))
    y = x.copy()
    y[0, mic, -1] = -1
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    expected = np.array(
        [
            [weight / 21 if 0 in mouths and mic // 2 in sites else 0 for sites in pairs]
            for mouths in pairs
        ]
    )
    np.testing.assert_allclose(ratios.cross_errors(x, y), expected, rtol=1e-14, atol=0)


def test_one_zero_is_defined_but_missing_comparisons_are_not_skipped(ratios: ModuleType) -> None:
    x = np.ones((8, 14, 21))
    y = x.copy()
    y[0, 12] = 0
    # The last two sites have one mic each. Compare [0:1] with [1:1].
    assert ratios.cross_errors(x, y)[0, -1] == pytest.approx(1 / np.sqrt(2))
    y[0, 13, 2] = 0
    with pytest.raises(ValueError, match="undefined"):
        ratios.cross_errors(y, x)
    for invalid in (x[:, :-1], x[..., :-1], x * np.nan, np.ma.asarray(x)):
        with pytest.raises(ValueError):
            ratios.cross_errors(x, invalid)
    with pytest.raises(ValueError, match="numerical range"):
        ratios.cross_errors(x * 1e200, x)


def test_omit_all_pairs_involving_one_endpoint(ratios: ModuleType) -> None:
    # The first seven mouth pairs use S1. Removing S1 leaves none of the
    # advantage. Removing any other mouth preserves six of the 21 rows.
    delta = np.zeros((28, 28))
    delta[:7] = 1
    assert ratios._range(delta) == "+0.00000 to +0.28571"
    assert ratios._range(delta.T) == "+0.25000 to +0.25000"


def test_both_windows_and_bands_on_different_clocks(ratios: ModuleType) -> None:
    # Exact free paths at even ticks of the measured clock. A single late
    # perturbation affects the 85 ms comparison only.
    ticks = np.r_[np.arange(8) * 12, 110 + np.arange(14) * 16]
    points = np.zeros((22, 3))
    points[:, 0] = ticks * 343.2 / 24000
    delay = ticks[None, 8:] - ticks[:8, None]
    y = np.zeros((8, 14, 2040))
    np.put_along_axis(y, delay[..., None], 1 / delay[..., None], axis=-1)
    waves = {"Half rate": (y[..., ::2].copy(), 1 / 12000)}
    box = np.fft.rfft(y, n=24000)[..., np.r_[140:161, 293:314]]
    y[:, 12] *= -1
    y[0, 0, 1440] = 0.1
    result = ratios.cross_report(points, y, waves, box=box)
    for hz in ("140–160", "293–313"):
        for name in ("Direct", "Half rate", "Box"):
            assert f"| {hz} | 60 | {name} | 0.00000 |" in result
            value = result.split(f"| {hz} | 85 | {name} | ")[1].split(" |")[0]
            assert float(value) > 0.01
    with pytest.raises(ValueError, match="clock"):
        ratios.native_spectra(y, 1 / 600, 60, ratios.CROSS_HZ)
