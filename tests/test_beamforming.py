"""Offline matched-field checks using invented arrays and impulse responses."""

import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

pytestmark = pytest.mark.solvers_cpu

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_steering_helpers_do_not_reload_the_command() -> None:
    # Import in a fresh interpreter so earlier CLI tests cannot mask a circular import.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from _steering import weights, yaw\n"
            "assert 'compare_beamforming' not in sys.modules",
        ],
        cwd=SCRIPTS,
        check=True,
    )


@pytest.fixture
def weights(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from _steering import weights

    return weights


def test_roundoff_is_a_tie(weights: ModuleType) -> None:
    assert weights.improvements(np.array([-1, 0, -1e-13, 1e-13, 1e-7, 1])) == 2


def test_integrate_power_before_division_and_keep_complex_bearings(weights: ModuleType) -> None:
    # Columns are frequencies. The first beam nulls source 2 in only the second bin.
    model = np.array([[[1, 1], [1j, 1j]], [[1, 1], [1j, -1j]]])
    measured = model.copy()
    measured[1, :, 1] *= 2
    target, delta = weights.evaluate(model, measured)
    # Mean mic powers [2, 5]. Beam output powers [[4, 2], [2, 10]].
    np.testing.assert_allclose(target, 10 * np.log10([2, 2]))
    np.testing.assert_allclose(delta, 10 * np.log10([[5], [2]]))

    phase = np.exp(1j * np.array([[[0, 1]], [[2, 3]]]))
    recalibrated = measured * phase * np.array([2, 0.125])[:, None, None]
    other = weights.evaluate(model * phase.conj() * [3, 0.25], recalibrated)
    for observed, expected in zip(other, (target, delta), strict=True):
        np.testing.assert_allclose(observed, expected, rtol=1e-14)


def test_all_ordered_pairs_including_zero_model_channels(weights: ModuleType) -> None:
    seats, mics = 8, 14
    model = np.eye(mics)[:seats, :, None].astype(complex)
    measured = np.arange(1, seats * mics + 1).reshape(seats, mics, 1)
    target, delta = weights.evaluate(model, measured)
    assert target.shape == (8,) and delta.shape == (8, 7)
    for t in range(seats):
        gains = measured[:, t, 0] ** 2 / np.mean(measured[:, :, 0] ** 2, axis=1)
        assert target[t] == pytest.approx(10 * np.log10(gains[t]))
        np.testing.assert_allclose(delta[t], 10 * np.log10(gains[t] / np.delete(gains, t)))


@pytest.mark.parametrize("rate", [16000, 24000])
def test_same_physical_frequencies_and_full_support(weights: ModuleType, rate: int) -> None:
    samples = np.zeros((1, 2, round(rate * 0.085)))
    samples[0, 0, 0] = 2
    samples[0, 1, -1] = -3
    y = weights.spectrum(samples, rate)
    assert y.shape == (1, 2, 351)
    np.testing.assert_allclose(y[0, 0], 2)
    expected = -3 * np.exp(-2j * np.pi * np.arange(500, 4001, 10) * (samples.shape[-1] - 1) / rate)
    np.testing.assert_allclose(y[0, 1], expected, atol=3e-12, rtol=0)
    with pytest.raises(ValueError, match="record"):
        weights.spectrum(np.ones(rate // 10 + 1), rate)


def test_invalid_or_undefined_tasks_are_never_dropped(weights: ModuleType) -> None:
    y = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match="matching"):
        weights.evaluate(y[:, :1], y)
    with pytest.raises(ValueError, match="finite"):
        weights.evaluate(y * np.nan, y)
    with pytest.raises(ValueError, match="silent"):
        weights.evaluate(y, y * 0)
    with pytest.raises(ValueError, match="steering"):
        weights.evaluate(y * [1, 0], y)
    separate = np.eye(2)[:, :, None]
    # Perfect isolation gives finite target gains but unbounded seat-to-seat SIR.
    np.testing.assert_allclose(weights.gains_db(separate, separate), 10 * np.log10(2))
    with pytest.raises(ValueError, match="null"):
        weights.evaluate(separate, separate)


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.syspath_prepend(str(SCRIPTS / "archive"))
    import compare_beamforming

    return compare_beamforming


def test_archive_verification_precedes_geometry(
    cli: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "unverified.zip"
    archive.write_bytes(b"invalid")
    with pytest.raises(SystemExit):
        cli.main([str(archive)])
    assert "wrong size" in capsys.readouterr().err


def test_nominal_and_shifted_reports_include_every_task(cli: ModuleType) -> None:
    pytest.importorskip("pyroomacoustics")
    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from _arrivals.early import Experiment

    from cabinrir.rendering import EarlyBandResponse

    # Invent a one-sided array where the closest capsule for each seat has the
    # same target/interferer ratio as all other capsules. Selection gains are zero.
    sources = np.array([[0.75, 0, -0.3], [1.25, 0, -0.3]])
    mics = np.array([[0, 0, 0], [0.1, 0.25, 0]])
    raw = np.zeros((2, 2, 2040))
    raw[:, :, 5] = 1
    orders = np.zeros((2, 2, 3, 1280))
    orders[:, :, 0, 1] = 1
    orders[0, 1, 0] = 0
    response = EarlyBandResponse(orders, np.ones((2, 2, 3), dtype=np.int64), 16000)
    runs = [(np.array([0.2, 0.0, z]), 0.1, response) for z in (1.2, 1.1)]
    report = cli.compare(Experiment(sources, mics, raw, np.array([2, 1.6, 1.42]), runs))
    for z in ("1.20", "1.10"):
        assert f"| {z} | Nearest | +0.00 | +0.00 | 0/2 |" in report
        assert f"| {z} | MPV | +1.51 | +0.00 | 0/2 |" in report
        assert f"| {z} | Box | +0.00 | 0/2 | +0.00, +0.00 |" in report
