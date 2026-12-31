"""Omit whole microphone sites and test propagation on synthetic records only."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def prediction(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _mode_prediction

    return _mode_prediction


def test_equal_site_weight_no_pair_leakage(prediction: ModuleType) -> None:
    # One site has unit magnitude. When holding it out, predict zero. Each
    # remaining fold predicts one seventh of the same complex amplitude.
    spectra = np.zeros((3, 14, 1), complex)
    spectra[0, :2] = 1j
    spectra[1, 12] = -1
    spectra[2, :2, 0] = [1, -1]  # Cancels in every training fold
    errors = prediction.site_errors(np.ones((14, 1)), spectra)
    np.testing.assert_allclose(errors**2, [8 / 7, 8 / 7, 1], atol=1e-14, rtol=0)


def test_train_only_on_other_family(prediction: ModuleType) -> None:
    rng = np.random.default_rng(57)
    a, b = rng.normal(size=(2, 14, 3))
    x = rng.normal(size=(8, 3, 2040))
    y = rng.normal(size=(6, 3, 2040))
    # Full-record and truncated spectra lie in the same real three-column space.
    speakers = b @ y
    pressure = prediction.spectra(speakers, 85)
    basis = prediction.learn_basis(pressure * np.arange(1, 7)[:, None, None] * (1 + 2j))
    assert prediction.site_errors(basis, pressure).max() < 1e-12
    args = (np.array([152, 153, 159]), np.ones((8, 3)), a)
    result = prediction.prediction_report(*args, a @ x, speakers)
    assert result.count("| Uniform |") == 4
    for ms in (60, 85):
        for name, train, target, label in (
            ("Mouth 0°", speakers, a @ x, "Built-in"),
            ("Built-in", a @ x, speakers, "Mouth 0°"),
        ):
            fitted = prediction.learn_basis(prediction.spectra(train, ms))
            err = prediction.site_errors(fitted, prediction.spectra(target, ms))
            assert err.min() > 0.1
            assert f"| {ms} | {name} | {label} | {err.mean():.6g} |" in result


def test_damped_control_and_rectangular_windows(prediction: ModuleType) -> None:
    rng = np.random.default_rng(126)
    hz = np.array([152, 153, 159])
    sources = rng.normal(size=(8, 3))
    basis = rng.normal(size=(14, 3))
    records = prediction.synthetic(hz, sources, basis)
    np.testing.assert_allclose(records[:, :, 0], sources @ basis.T, atol=1e-14)
    for ms in (85, 60):
        y = prediction.spectra(records, ms)
        ref = np.fft.rfft(records[:, :, : 24 * ms], n=24000)[..., 140:161]
        np.testing.assert_allclose(y, ref, atol=2e-11, rtol=0)
        for transform in (np.eye(3), np.array([[2, 1, 0], [-1, 0, 0], [1, 0, -3]])):
            assert prediction.site_errors(basis @ transform, y).max() < 1e-12
        assert prediction.site_errors(basis[:, :2], y).mean() > 0.1


def test_reject_undefined_predictions(prediction: ModuleType) -> None:
    flat = np.ones((8, 14, 2040))
    with pytest.raises(ValueError, match="duration"):
        prediction.spectra(flat, 86)
    with pytest.raises(ValueError, match="finite"):
        prediction.spectra(flat[:, :, :2039], 85)
    with pytest.raises(ValueError, match="underdamped"):
        prediction.synthetic(np.array([2, 3, 4]), np.ones((8, 3)), np.ones((14, 3)))
    y = np.ones((2, 14, 1))
    a = np.ones((14, 2))
    a[:2, 1] = 2  # Full rank until the first pair is withheld
    with pytest.raises(ValueError, match="rank"):
        prediction.site_errors(a, y)
    with pytest.raises(ValueError, match="rank"):
        prediction.learn_basis(y)
    with pytest.raises(ValueError, match="ambiguous"):
        prediction.learn_basis(np.eye(14)[None])
    with pytest.raises(ValueError, match="energy"):
        prediction.site_errors(a, y * 0)
    y[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        prediction.learn_basis(y)
