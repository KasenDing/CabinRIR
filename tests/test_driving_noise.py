"""Synthetic checks of spatial filtering with synchronized noise."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_driving_noise

    return compare_driving_noise


def test_window_and_channel_order_on_each_block(cli: ModuleType) -> None:
    samples = np.zeros((2, 4800))
    samples[0, 17] = 2
    samples[1, 2400 + 899] = -3
    spectra = cli.noise_spectra(samples)
    assert spectra.shape == (2, 2, 351)
    for i, (offset, value) in enumerate(((17, 2), (899, -3))):
        hann = 0.5 - 0.5 * np.cos(2 * np.pi * offset / 2399)
        phase = -2j * np.pi * offset * np.arange(500, 4001, 10) / 24000
        np.testing.assert_allclose(spectra[i, i], hann * value * np.exp(phase), atol=1e-12)
        assert not spectra[i, 1 - i].any()
    with pytest.raises(ValueError, match="complete"):
        cli.noise_spectra(samples[:, :-1])


def test_gain_keeps_phase_and_relative_block_levels(cli: ModuleType) -> None:
    # Each beam passes one of two orthogonal blocks and nulls the other.
    weights = np.array([[1, 1j], [1, -1j]])[:, :, None] / np.sqrt(2)
    noise = np.array([[1, 1j], [3, -3j]])[:, :, None]
    expected = 10 * np.log10([2 / 10, 18 / 10])
    np.testing.assert_allclose(cli.noise_gain(weights, noise), expected)
    np.testing.assert_allclose(cli.noise_gain(weights, -0.125 * noise[::-1]), expected)
    with pytest.raises(ValueError, match="axes"):
        cli.noise_gain(weights, noise[:, :1])
    with pytest.raises(ValueError, match="silent"):
        cli.noise_gain(weights, noise * 0)
    with pytest.raises(ValueError, match="null"):
        cli.noise_gain(weights, noise[:1])


def test_nominal_placement_and_paired_snr(cli: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    import compare_measured_early

    def experiment(responses, *, drops_m):
        assert drops_m == (0.0,)
        # Both microphone signals are identical for each source. A single
        # microphone has zero target gain, their coherent sum gains 3.01 dB.
        raw = np.ones((2, 2, 1))
        return SimpleNamespace(raw=raw)

    def models(data, *, placement):
        assert placement == 0
        return {"Box": np.ones((2, 2, 351)), "MPV": np.tile([[[1], [0]]], (2, 1, 351))}

    def noise(archive, speed):
        x = np.zeros((2, 2400))
        x[:, 800] = (1, 3 if speed else 1)
        return x

    monkeypatch.setattr(compare_measured_early, "experiment", experiment)
    monkeypatch.setattr(cli, "steering_models", models)
    monkeypatch.setattr(cli, "read_driving_noise", noise)
    report = cli.compare(None)
    # At speed, the noise gains are 8/5 and 1/5. Divide the target gains by these.
    assert "| 30 | +0.97 | +6.99 | +6.02 | 2/2 |" in report
    assert report.count("2/2 |") == 13


def test_reject_unverified_zip(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "unverified.zip"
    archive.write_bytes(b"invalid")
    with pytest.raises(SystemExit):
        cli.main([str(archive)])
    assert "wrong size" in capsys.readouterr().err
