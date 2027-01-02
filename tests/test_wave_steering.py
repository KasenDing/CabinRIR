"""Offline clock, channel and input checks for the wave steering comparison."""

import subprocess
from pathlib import Path
from types import ModuleType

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


def test_array_loss_matches_complex_projection_per_bin(cli: ModuleType) -> None:
    rng = np.random.default_rng(237)
    shape = (2, 3, 4, 351)
    predicted, measured = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    errors = np.empty((3, 61))
    for seat, k in np.ndindex(errors.shape):
        a, m = predicted[seat, :, 70 + k], measured[seat, :, 70 + k]
        gain = np.linalg.lstsq(a[:, None], m, rcond=None)[0]
        errors[seat, k] = (np.linalg.norm(m - gain * a) / np.linalg.norm(m)) ** 2
    # One common gain and delay per seat preserve the relative microphone response.
    phase = np.exp(1j * np.arange(1, 4)[:, None, None] * np.arange(351))
    for model in (predicted, predicted * (2 - 3j) * phase):
        loss = cli.array_loss(model, measured)
        assert loss.shape == (3,)
        np.testing.assert_allclose(loss, errors.mean(axis=1), rtol=0, atol=1e-14)


def test_array_loss_counts_both_edges_and_rejects_silent_vectors(cli: ModuleType) -> None:
    hz = np.arange(500, 4001, 10)
    model = np.zeros((2, 2, len(hz)), dtype=complex)
    model[:, 0] = 1
    # Swapping the microphones makes each affected vector orthogonal.
    measured = np.where((hz <= 1200) | (hz >= 1800), model[:, ::-1], model)
    measured[1, :, hz == 1200] = model[1, :, hz == 1200]
    np.testing.assert_allclose(cli.array_loss(model, measured), [2 / 61, 1 / 61])
    silent = model.copy()
    silent[0, :, hz == 1800] = 0
    for a, b in ((silent, model), (model, silent), (model, model[:1])):
        with pytest.raises(ValueError):
            cli.array_loss(a, b)
    for bad in (model[0], model[:, :1], model[..., :-1]):
        with pytest.raises(ValueError):
            cli.array_loss(bad, bad)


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
    with pytest.raises(SystemExit):
        cli.main([str(archive), "--spatial"])
    assert "--hybrid" in capsys.readouterr().err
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
    from _arrivals import early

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


@pytest.mark.parametrize("rate", [16000, 48000])
def test_cross_preserves_last_arrival_and_rechecks_m1(cli: ModuleType, rate: int) -> None:
    n = round(0.080 * rate)
    a = np.zeros((2, 2, n))
    a[..., -1] = [[1, 2], [3, 4]]
    b = a[:, :1]
    samples, error, diagnostics = cli.cross(a, b, (a, b), rate)
    expected = np.pad(a, ((0, 0), (0, 0), (rate // 125, rate // 125)))
    np.testing.assert_allclose(samples, expected, atol=1e-13)
    assert error == 0 and abs(diagnostics.step_db) < 1e-10 and abs(diagnostics.angle_deg) < 1e-10
    with pytest.raises(ValueError, match="reciprocity"):
        cli.cross(a, b, (a, b[::-1]), rate)
    with pytest.raises(ValueError, match="96 ms"):
        cli.cross(a[..., 1:], b, (a[..., 1:], b), rate)


def test_hybrid_uses_full_band_and_reverses_early_paths(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    pytest.importorskip("cadquery")
    pytest.importorskip("h5py")
    from _arrivals import early

    from cabinrir import rendering

    shift = np.array([0.1, 0.2, 1.21])
    sources = np.array([[1, 0, -0.2], [2, 0, -0.3]])
    mics = np.array([[0, 0, 0], [1, 0, 0]])
    gains = np.array([[2.0, 1.0], [1.0, 2.0]])

    def pressure(rate):
        x = np.zeros((2, 2, round(0.080 * rate)))
        x[..., round(0.015 * rate)] = gains
        return x

    def response(rate, samples):
        return SimpleNamespace(
            sample_rate_hz=rate, samples=samples, latency_s=0.015, passband_hz=(400, 6000)
        )

    data = SimpleNamespace(
        sources=sources,
        microphones=mics,
        raw=gains[..., None],
        runs=[(shift, 0.1, response(16000, pressure(16000)))],
    )
    scene = SimpleNamespace(air=object(), shell=object(), profile=object(), spec=object())
    calls = []

    def render(shell, *, source_positions, receiver_positions, sample_rate_hz, **settings):
        assert shell is scene.shell and settings["max_order"] == 2
        reverse = len(source_positions) == 1
        calls.append((sample_rate_hz, reverse))
        np.testing.assert_allclose(source_positions, (mics[:1] if reverse else sources) + shift)
        np.testing.assert_allclose(receiver_positions, (sources if reverse else mics) + shift)
        x = pressure(sample_rate_hz)
        return response(sample_rate_hz, x[:, :1].swapaxes(0, 1) if reverse else x)

    def wave(reverse):
        def at_rate(rate):
            x = pressure(rate)
            return x[:, :1] if reverse else x

        return SimpleNamespace(
            latency_s=0.015,
            passband_hz=(400, 1800),
            native_samples=at_rate(20000),
            at_rate=at_rate,
            energy_fraction=np.array([0.001]),
        )

    controls = np.broadcast_to(np.eye(2)[..., None], (2, 2, 351)).copy()
    monkeypatch.setattr(early, "seated_mpv", lambda *args: scene)
    monkeypatch.setattr(early, "experiment", lambda *args, **kwargs: data)
    monkeypatch.setattr(rendering, "early_impulses", render)
    monkeypatch.setattr(cli, "run_grid", lambda *args: (wave(False), wave(True)))
    monkeypatch.setattr(
        cli,
        "steering_models",
        lambda *args, **kwargs: dict.fromkeys(
            ("Nearest", "Free", "Box", "MPV direct", "MPV"), controls
        ),
    )
    from _steering import yaw

    # A turned source swaps its two microphone gains. The beam stays fixed.
    turns = np.repeat(data.raw[:, None], len(yaw.MOUTH_ANGLES_DEG), axis=1)
    turns[:, 0] = data.raw[:, ::-1]
    monkeypatch.setattr(cli, "iter_responses", lambda archive: iter(()))
    monkeypatch.setattr(yaw, "ordered_sweeps", lambda records: turns)
    scores = tmp_path / "scores.csv"
    report = cli.compare(None, tmp_path, [10], hybrid=True, yaw_csv=scores, spatial=True)
    rows = scores.read_text().splitlines()
    assert len(rows) == 1 + 2 * 11 * 11
    assert rows[0].endswith("hybrid_10_at_16_khz_db,hybrid_10_at_48_khz_db")
    # At +90° for both, the original 5:4 ratio reverses.
    assert rows[1].startswith("1,2,90,90,")
    assert [float(x) for x in rows[1].split(",")[-2:]] == pytest.approx([20 * np.log10(4 / 5)] * 2)
    assert calls == [(16000, True), (48000, False), (48000, True)]
    # Each simulated vector yields a 5:4 pressure ratio at both clocks.
    assert "500–4000 Hz" in report and "Hybrid M1 error" in report
    for rate in (16, 48):
        assert f"Hybrid 10 at {rate} kHz | +3.01 | +1.94 | 2/2" in report
    assert "| 10 | Box | -4.08 |" in report
    assert "MPV minus Box, paired ΔSIR at this placement: +0.00 dB median, 0/2 better" in report
    for name in ("Wave 10", "Hybrid 10"):
        assert f"| {name} | 0.000000 | 2/2 | 2/2 |" in report
    assert "| MPV direct | 0.200000 |" in report
    # A silent vector at the upper endpoint must invalidate the wideband control.
    controls[..., -1] = 0
    with pytest.raises(ValueError, match="steering vector"):
        cli.compare(None, tmp_path, [10], hybrid=True)
