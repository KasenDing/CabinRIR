"""Check measured impulse resampling with synthetic digital delays only."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "archive"))
    import check_measured_taps

    return check_measured_taps


@pytest.mark.parametrize("rate", [16000, 48000])
def test_signed_delays_keep_transfer_and_channel_order(cli: ModuleType, rate: int) -> None:
    # Exercise all three input phases of the 24 to 16 kHz conversion.
    delays = np.array([[300, 601, 902], [1516, 1517, 1518]])
    gains = np.array([[1, -2, 3], [-4, 5, -6]])
    raw = np.zeros((2, 3, 2040), dtype=np.int16)
    np.put_along_axis(raw, delays[..., None], gains[..., None], axis=-1)
    taps = cli.resample_taps(raw, rate)
    assert taps.shape == (2, 3, 85 * rate // 1000) and taps.dtype == np.float64
    np.testing.assert_array_equal(abs(taps).argmax(axis=-1), np.rint(delays * rate / 24000))

    f = np.arange(400, 6001, 10)
    expected = gains[..., None] * np.exp(-2j * np.pi * delays[..., None] * f / 24000)
    result = np.fft.rfft(taps, n=rate // 10)[..., f // 10]
    np.testing.assert_allclose(result, expected, rtol=0.0025, atol=0)


def test_invalid_measured_inputs(cli: ModuleType) -> None:
    x = np.ones(2040)
    for rate in (True, 16000.0, 24000, 44100):
        with pytest.raises(ValueError):
            cli.resample_taps(x, rate)
    for bad in (1, x[:-1], np.empty((0, 2040)), x * np.nan, x + 0j, [True, *x[1:]], np.ma.array(x)):
        with pytest.raises(ValueError):
            cli.resample_taps(bad, 16000)
    huge = np.zeros(2040)
    huge[300] = np.finfo(float).max
    with pytest.raises(ValueError, match="nonfinite"):
        cli.resample_taps(huge, 16000)


def test_check_all_paths_and_reject_unverified_archive(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "synthetic.zip"
    path.write_bytes(b"unverified")
    with pytest.raises(SystemExit):
        cli.main([str(path)])

    raw = np.zeros((2, 14, 2040))
    raw[..., 300] = 1
    records = [SimpleNamespace(member=f"ir/ir_ls{i}.wav", rirs=x) for i, x in enumerate(raw, 5)]
    monkeypatch.setattr(cli, "iter_responses", lambda archive: iter(records))
    report = cli.compare(None)
    for row, rate in zip(report.splitlines()[-2:], (16000, 48000), strict=True):
        _, clock, audio, taps, error, *_ = row.split("|")
        assert int(clock) == rate
        assert float(audio) - float(taps) == pytest.approx(20 * np.log10(rate / 24000), abs=2e-6)
        assert abs(float(taps)) < 0.01 and 0 < float(error) < 0.002
    raw[-1, -1] = 0
    with pytest.raises(ValueError, match="28"):
        cli.compare(None)
