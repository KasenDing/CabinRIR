"""Low-frequency microphone prediction using synthetic, ordered point fields."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np


@pytest.fixture
def field(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import _field_prediction

    return _field_prediction


def test_whole_site_exclusion_and_weighting(field: ModuleType) -> None:
    # Observations at just one site. Training on that site and six silent
    # sites gives gain b/(b²+6). Holding it out must predict exactly zero.
    b = np.arange(1, 9)
    model = np.ones((8, 14, 21), complex)
    y = np.zeros_like(model)
    model[:4, :2] = b[:4, None, None] * 1j
    y[:4, :2] = 1j
    model[4:, 12] = -b[4:, None]
    y[4:, 12] = -1
    error = field.site_errors(model, y)
    np.testing.assert_allclose(error**2, 1 + 7 * (b / (b**2 + 6)) ** 2, rtol=1e-14)


def test_fit_is_independent_per_mouth_and_frequency(field: ModuleType) -> None:
    rng = np.random.default_rng(183)
    x = rng.normal(size=(8, 14, 21)) + 1j * rng.normal(size=(8, 14, 21))
    gain = rng.normal(size=(8, 1, 21)) + 1j * rng.normal(size=(8, 1, 21))
    y = x * gain
    assert field.site_errors(x, y).max() < 1e-14
    for wrong in (x[::-1], x[:, ::-1], abs(x), x.conj()):
        assert field.site_errors(wrong, y).min() > 0.1


@pytest.mark.parametrize("ms", [85, 60])
def test_native_clock_and_strict_stop(field: ModuleType, ms: int) -> None:
    rate = 24000
    n = 24 * ms
    x = np.random.default_rng(42).normal(size=(8, 14, n + 1))
    x[..., n] = 1e6
    expected = np.fft.rfft(x[..., :n], n=rate)[..., 140:161]
    for raw in (x, x[..., :n]):
        actual = field.native_spectra(raw, 1 / rate, ms)
        np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)
    # The CPU clock is generally nonintegral in samples per second.
    dt = 0.999 / (np.sqrt(3) * 8000)
    tick = int(ms * 0.001 / dt)
    x.fill(0)
    x[..., tick] = 1
    x[..., tick + 1] = 1e6
    expected = np.exp(-2j * np.pi * dt * tick * np.arange(140, 161))
    actual = field.native_spectra(x, dt, ms)
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), atol=1e-13)


def test_direct_pressure_and_wave_controls(field: ModuleType) -> None:
    # Collinear endpoints give integer delays on both clocks.
    ticks = np.r_[np.arange(8) * 12, 110 + np.arange(14) * 16]
    points = np.zeros((22, 3))
    points[:, 0] = ticks * 343.2 / 24000
    lag = ticks[None, 8:] - ticks[:8, None]
    measured = np.zeros((8, 14, 2040))
    np.put_along_axis(measured, lag[..., None], 1 / lag[..., None], axis=-1)
    waves = {"Half rate": (measured[..., ::2], 1 / 12000)}
    box = field.native_spectra(measured, 1 / 24000, 60)
    result = field.report(points, measured, waves, box=box)
    for ms in (85, 60):
        for name in ("Direct", "Half rate", "Box"):
            assert f"| {ms} | {name} | 0.00000 | 8/8 |" in result
            label = f"| {ms} | {name} magnitude only | "
            score = result.split(label)[1].split(" |")[0]
            assert float(score) > 0.1
    with pytest.raises(ValueError, match="distances"):
        field.report(points * 0, measured, waves)

    reversed_m13 = measured.copy()
    reversed_m13[:, 12] *= -1
    original = field.report(points, reversed_m13, waves, box=box)
    control = field.report(points, reversed_m13, waves, box=box, polarity=True)
    assert control.startswith(original + "\n")
    extra = control[len(original) :].splitlines()
    for ms in (85, 60):
        for name in ("Direct", "Half rate", "Box"):
            row = next(r for r in extra if r.startswith(f"| {ms} | {name} |"))
            raw, reversed_error, without, other_min = map(float, row.split("|")[3:7])
            assert min(raw, other_min) > 0.1
            assert reversed_error == without == 0.0


def test_reject_incomplete_predictions(field: ModuleType) -> None:
    x = np.ones((8, 14, 21))
    for invalid in (x[:, :13], x[::-1, :, :20], x * np.nan, x * 0):
        with pytest.raises(ValueError):
            field.site_errors(x, invalid)
    partial = x.copy()
    partial[0, 2:, 0] = 0  # Zero only when site 1 is held out at 140 Hz
    with pytest.raises(ValueError, match="energy"):
        field.site_errors(partial, x)
    for dt in (0.0, np.nan, 0.01, 1 / 24000):
        with pytest.raises(ValueError):
            field.native_spectra(x, dt, 85)
    with pytest.raises(ValueError, match="duration"):
        field.native_spectra(x, 1 / 24000, 54)


def test_bipolar_run_keeps_energy_clock_and_rejects_exterior(
    field: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from archive import compare_low_frequency as trial

    weights = np.arange(1, 9, dtype=float) / 36
    commands = SimpleNamespace(
        in_ixyz=np.arange(8), out_ixyz=np.arange(8, 16)[None], in_sigs=np.zeros((8, 4))
    )

    def drive(duration: float, sig_type: str) -> None:
        assert duration == 0.085 and sig_type == "impulse"
        commands.in_sigs[:, 0] = weights

    commands.prepare_source_signals = drive
    ticks = []
    engine = SimpleNamespace(
        Nt=4,
        run_steps=lambda n, count: ticks.append((n, count)),
        u0=np.zeros(17),
        u1=np.zeros(17),
        H_tot=np.array([0, 1, 2, 1.0]),
        E_lost=np.array([0, 0, 0, 1, 1.5]),
        E_in=np.array([0, 1, 2, 2, 2]),
        u_out=np.ones((8, 4)),
        out_alpha=weights[None],
        out_reorder=np.arange(8),
    )
    monkeypatch.setattr(trial.cpu, "prepare_points", lambda *a, **kw: commands)
    monkeypatch.setattr(trial.cpu, "load_engine", lambda *a, **kw: engine)
    inside = np.arange(17) < 16
    points = np.zeros((1, 3))
    args = (None, None, 4, {}, inside, points, points)
    traces, fractions = trial._run(*args)
    np.testing.assert_allclose(traces, np.ones((1, 1, 4)))
    assert fractions == [0.5]
    assert ticks == [(n, 1) for n in range(4)]
    np.testing.assert_array_equal(commands.in_sigs, np.outer(weights, [1, -1, 0, 0]))
    engine.u1[16] = 1
    with pytest.raises(ValueError, match="pressure outside"):
        trial._run(*args)
    inside[15] = False
    with pytest.raises(ValueError, match="stencil outside"):
        trial._run(*args)


def test_polarity_controls_refit_both_sides_of_every_fold(field: ModuleType) -> None:
    rng = np.random.default_rng(13)
    model = rng.normal(size=(8, 14, 21)) + 1j * rng.normal(size=(8, 14, 21))
    y = model * rng.normal(size=(8, 1, 21))
    # A different sign error at each source, including both kinds of site.
    inverted = [12, 13, 0, 1, 3, 6, 9, 11]
    y[np.arange(8), inverted] *= -1
    y.setflags(write=False)
    scores = field.polarity_errors(model, y)
    assert scores.shape == (14, 8)
    np.testing.assert_array_equal(scores.argmin(axis=0), inverted)
    assert scores.min(axis=0).max() < 1e-14
    assert np.partition(scores, 1, axis=0)[1].min() > 0.1
