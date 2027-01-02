"""Synthetic checks of spatial filtering with synchronized noise."""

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
    from _arrivals import early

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

    monkeypatch.setattr(early, "experiment", experiment)
    monkeypatch.setattr(cli, "steering_models", models)
    monkeypatch.setattr(cli, "read_driving_noise", noise)
    report = cli.compare(None)
    # At speed, the noise gains are 8/5 and 1/5. Divide the target gains by these.
    assert "| 30 | +0.97 | +6.99 | +6.02 | 2/2 |" in report
    assert report.count("2/2 |") == 13


def test_reverse_m13_in_observations_and_weights(cli: ModuleType) -> None:
    rng = np.random.default_rng(240)
    shape = (8, 14, 4)
    spectra = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    original = spectra.copy()
    flipped = cli.reverse_m13(spectra)
    expected = original.copy()
    expected[:, 12] *= -1
    np.testing.assert_array_equal(spectra, original)
    np.testing.assert_array_equal(flipped, expected)
    with pytest.raises(ValueError, match="14 microphone"):
        cli.reverse_m13(spectra[:, :13])

    # A sign convention shared by the model and the data cancels in wᴴ x.
    weights = cli.unit_weights(spectra[::-1])
    other = cli.reverse_m13(weights)
    for a, b in zip(cli.evaluate(weights, spectra), cli.evaluate(other, flipped), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(cli.noise_gain(weights, spectra), cli.noise_gain(other, flipped))


def test_paired_polarity_keeps_both_noise_and_target_signs(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unit pressure at M1. M13 has amplitude q, all other channels are silent.
    # The sum beam changes gain by 20 log10((1-q)/(1+q)) under reversal.
    measured = np.zeros((8, 14, 351))
    measured[:, 0] = 1
    measured[:, 12] = 0.25
    measured[2:5, 12] = 0.5
    nearest = np.zeros_like(measured)
    nearest[:, 12] = 1
    models = {name: np.ones_like(measured) for name in ("Free", "Box", "MPV")}
    models["Nearest"] = nearest
    speeds = []

    def noise(archive, speed):
        speeds.append(speed)
        samples = np.zeros((14, 2400))
        samples[[0, 12], 800] = [1, 0.125]
        return samples

    monkeypatch.setattr(cli, "read_driving_noise", noise)
    with pytest.raises(ValueError, match="eight forward"):
        cli.polarity_report(None, models, measured[:7])
    report = cli.polarity_report(None, models, measured)
    assert speeds == [0, *range(30, 151, 10)]
    assert "| Free | +0.00 | +0.00 | +0.00 | 15/56 | -5.11 | -5.11 | -5.11 |" in report
    assert "| MPV | +0.72 | -1.53 | -2.25 | 0/112 | -7.36 | -7.36 | -7.36 |" in report
    nearest_rows = [line for line in report.splitlines() if line.startswith("| Nearest")]
    for row, count in zip(nearest_rows, (56, 112), strict=True):
        _, _, original, flipped, delta, better, *_ = row.split("|")
        assert original == flipped and float(delta) == 0 and better.strip() == f"0/{count}"


def test_reject_unverified_zip(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "unverified.zip"
    archive.write_bytes(b"invalid")
    with pytest.raises(SystemExit):
        cli.main([str(archive)])
    assert "wrong size" in capsys.readouterr().err
