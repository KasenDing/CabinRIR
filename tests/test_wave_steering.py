"""Offline clock, channel and input checks for the wave steering comparison."""

import subprocess
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_wave_steering

    return compare_wave_steering


@pytest.mark.parametrize("rate", [16000, 24000, 48000])
def test_band_retains_timing_and_full_record(cli: ModuleType, rate: int) -> None:
    n = round(rate * (0.085 if rate == 24000 else 0.080))
    samples = np.zeros((2, 2, n))
    indices = np.array([[0, rate // 1000], [rate // 400, n - 1]])
    gains = np.array([[1, -2], [0.5, 3]])
    np.put_along_axis(samples, indices[..., None], gains[..., None], axis=-1)
    actual = cli.band(samples, rate)
    hz = np.arange(500, 1801, 10)
    expected = gains[..., None] * np.exp(-2j * np.pi * hz * indices[..., None] / rate)
    assert actual.shape == (2, 2, 131)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)
    with pytest.raises(ValueError):
        cli.band(np.zeros((2, 2, rate // 10 + 1)), rate)


def test_reciprocity_checks_the_worst_seat_on_mic_one(cli: ModuleType) -> None:
    forward = np.array([[[300.0, 400.0, 0], [0, 0, 50]], [[0, 0, 1], [-20, 0, 0]]])
    reverse = forward[:, :1].copy()
    assert cli.reciprocity(forward, reverse) == 0
    reverse[0, 0, 2] = 1  # 1 / 500
    reverse[1, 0, :2] = [0.003, -0.004]
    assert cli.reciprocity(forward, reverse) == pytest.approx(0.005, abs=1e-15)
    reverse[1, 0, :2] = [0.01, 0]  # Exactly −40 dB relative to the forward M1.
    with pytest.raises(ValueError):
        cli.reciprocity(forward, reverse)


def test_reciprocity_rejects_swaps_and_invalid_records(cli: ModuleType) -> None:
    forward = np.arange(1.0, 25.0).reshape(3, 2, 4)
    reverse = forward[:, :1].copy()
    silent = forward.copy()
    silent[1, 0] = 0
    invalid = forward.copy()
    invalid[0, 1, 0] = np.inf
    for a, b in [
        (forward[:, ::-1], reverse),
        (forward, reverse[::-1]),
        (forward[:, 0], reverse),
        (forward, reverse[:, 0]),
        (forward, reverse[:1]),
        (forward, reverse[..., :-1]),
        (forward, forward),
        (silent, silent[:, :1]),
        (invalid, reverse),
        (forward, reverse * np.nan),
    ]:
        with pytest.raises(ValueError):
            cli.reciprocity(a, b)


def test_trial_and_archive_required_before_simulation(
    cli: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected simulation"))
    archive = tmp_path / "invalid.zip"
    archive.write_bytes(b"synthetic")
    monkeypatch.delenv("CABINRIR_PFFDTD_TRIAL", raising=False)
    with pytest.raises(SystemExit):
        cli.main([str(archive)])
    assert "CABINRIR_PFFDTD_TRIAL" in capsys.readouterr().err

    monkeypatch.setenv("CABINRIR_PFFDTD_TRIAL", str(tmp_path))
    with pytest.raises(SystemExit):
        cli.main([str(archive)])
    assert "wrong size" in capsys.readouterr().err


def test_shared_layout_and_paired_scores_without_engine(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    import compare_measured_early as early

    from cabinrir.solvers import pffdtd_adapter

    # Each seat has twice the pressure at its own microphone. With two seats
    # the corresponding nearest-microphone ΔSIR is 20 log10(2) in each direction.
    raw = np.array([[2.0, 1.0], [1.0, 2.0]])[..., None]
    shift = np.array([0.5, -0.2, 1.21])
    sources = np.array([[0.25, 0, -0.3], [1.25, 0, -0.3]])
    mics = np.array([[0, 0, 0], [1, 0, 0]])
    response = SimpleNamespace(passband_hz=(400, 6000))
    calls = []

    def experiment(responses, *, drops_m, mpv):
        assert drops_m == (0.06,) and mpv.air.c0 == 343.2
        return SimpleNamespace(
            sources=sources, microphones=mics, raw=raw, runs=[(shift, 0.1, response)]
        )

    def controls(data, placement):
        assert placement == 0
        nearest = np.broadcast_to(np.eye(2)[..., None], (2, 2, 351)).copy()
        # An invalid high-band vector would fail evaluation if included.
        nearest[..., 131:] = 0
        return dict.fromkeys(("Nearest", "Free", "Box", "MPV"), nearest)

    def wave(shell, *, receiver_positions, direction, ppw, **kwargs):
        assert shell is scene.shell and kwargs["profile"] is scene.profile
        assert not kwargs["fcc"] and kwargs["spec"] is scene.spec
        np.testing.assert_allclose(kwargs["source_positions"], sources + shift)
        n = 1 if direction == "reciprocal" else 2
        np.testing.assert_allclose(receiver_positions, mics[:n] + shift)
        calls.append((ppw, direction))
        # Constant weights yield zero separation. The second grid improves
        # only the second target by selecting the second microphone more strongly.
        samples = np.ones_like(raw)
        if ppw == 12:
            samples[1, 1, 0] = 3
        samples = samples[:, :n]
        return SimpleNamespace(
            native_samples=samples,
            at_rate=lambda rate: samples,
            energy_fraction=np.array([0.01 if n == 1 else 0.001]),
            passband_hz=(400, 1800),
        )

    scene = SimpleNamespace(shell=object(), spec=object(), profile=object())

    def seated_mpv(air):
        scene.air = air
        return scene

    monkeypatch.setattr(early, "seated_mpv", seated_mpv)
    monkeypatch.setattr(early, "experiment", experiment)
    monkeypatch.setattr(cli, "steering_models", controls)
    monkeypatch.setattr(pffdtd_adapter, "simulate_wave_band", wave)
    report = cli.compare(None, tmp_path, [10, 12])
    assert calls == [(ppw, d) for ppw in (10, 12) for d in ("reciprocal", "forward")]
    assert "| 10 | 1.000e-02 |" in report
    assert "| 10 | Box | -6.02 | 6.02 | 0/2 | -6.02, -6.02 |" in report
    # At the second target the weighted pressures have ratio (1+6)/(2+3).
    assert "| 12 | Wave 10 at 16 kHz | +1.46 | 2.92 | 1/2 | +0.00, +2.92 |" in report
