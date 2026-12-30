"""Independent checks on generated RIRs with known timing, energy and spectra."""

import json
from math import log10

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.calibration.metrics import evaluate_rirs


@pytest.mark.parametrize("fs", [16000, 24000, 48000])
@pytest.mark.parametrize("t60", [0.05, 0.1, 0.15])
def test_exponential_decay_and_finite_geometric_energy(fs: int, t60: float) -> None:
    n = np.arange(fs // 3)
    # Sign modulation excites all bins while keeping the exact geometric decay.
    signs = np.random.default_rng(0).choice([-1, 1], size=n.size)
    x = signs * 10 ** (-3 * n / (fs * t60))
    # Constant gain and polarity leave each metric invariant, including coherence.
    result = evaluate_rirs([x, -4 * x], fs)
    json.dumps(result, allow_nan=False)
    channel = result["channels"][0]
    # BLAS dot products on the two rows can differ by a few rounding bits.
    # Keep exact equality for the onset and all decay results.
    assert result["channels"][1] == {
        **channel,
        "drr_db": pytest.approx(channel["drr_db"], rel=0, abs=1e-12),
        "c50_db": pytest.approx(channel["c50_db"], rel=0, abs=1e-12),
    }
    for value in channel["broadband"].values():
        assert value == pytest.approx(t60, rel=1e-7)
    q = 10 ** (-6 / (fs * t60))
    for key, split in (("drr_db", fs // 400), ("c50_db", fs // 20)):
        expected = 10 * log10((1 - q**split) / (q**split - q ** len(x)))
        assert channel[key] == pytest.approx(expected, abs=1e-8)
    np.testing.assert_allclose(result["msc"]["pairs"][0]["values"], 1, atol=1e-12)


@pytest.mark.parametrize("fs", [16000, 24000, 48000])
@pytest.mark.parametrize("t60", [0.05, 0.15])
def test_decay_in_resolved_octaves(fs: int, t60: float) -> None:
    t = np.arange(fs // 4) / fs
    envelope = 10 ** (-3 * t / t60)
    centers = [500, 1000, 2000, 4000]
    if fs >= 24000:
        centers.append(8000)
    if fs == 48000:
        centers.append(16000)
    tones = [envelope * np.cos(2 * np.pi * f * t) for f in centers]
    for f, channel in zip(centers, evaluate_rirs(tones, fs)["channels"]):
        bands = channel["octaves"]
        assert list(map(int, bands)) == [125, 250, *centers]
        for value in bands[str(f)].values():
            assert value == pytest.approx(t60, rel=0.02)


@pytest.mark.parametrize("fs", [16000, 24000, 48000])
def test_low_octaves_have_distinct_fit_resolution_limits(fs: int) -> None:
    t = np.arange(fs // 4) / fs
    tones = [10 ** (-3 * t / 0.15) * np.cos(2 * np.pi * f * t) for f in (125, 250)]
    low, high = evaluate_rirs(tones, fs)["channels"]
    for band in (low["octaves"]["125"], high["octaves"]["250"]):
        assert band["t20_s"] == pytest.approx(0.15, rel=0.02)
        assert band["t30_s"] == pytest.approx(0.15, rel=0.02)
    # The first 10 dB last 25 ms, between the 16 ms and 32 ms FIR half-widths.
    assert low["octaves"]["125"]["edt_s"] is None
    assert high["octaves"]["250"]["edt_s"] == pytest.approx(0.15, rel=0.02)


def test_fading_the_noise_tail_does_not_create_a_long_decay() -> None:
    fs = 16000
    x = 10 ** (-3 * np.arange(4000) / (fs * 0.15))
    noise = np.random.default_rng(0).standard_normal(x.size)
    raw = x + 0.1 * noise * np.linalg.norm(x) / np.linalg.norm(noise)
    faded = raw.copy()
    faded[2000:] *= np.hanning(x.size)[2000:]
    for channel in evaluate_rirs([raw, faded], fs)["channels"]:
        decay = channel["broadband"]
        assert decay["t20_s"] is None and decay["t30_s"] is None
        assert decay["t60_s"] is None


def test_noise_margin_t20_fallback_and_padding() -> None:
    fs = 16000
    x = 10 ** (-3 * np.arange(fs // 5) / (fs * 0.1))
    noise = np.random.default_rng(0).standard_normal(x.size)
    noise *= np.linalg.norm(x) / np.linalg.norm(noise)
    responses = [x + noise * 10 ** (-snr / 20) for snr in (40, 15)]
    good, poor = evaluate_rirs(np.pad(responses, ((0, 0), (0, fs))), fs)["channels"]
    decay = good["broadband"]
    assert decay["t30_s"] is None
    assert decay["t60_s"] == decay["t20_s"] == pytest.approx(0.1, rel=0.02)
    assert decay["edt_s"] == pytest.approx(0.1, rel=0.02)
    assert all(value is None for value in poor["broadband"].values())


def test_unresolved_decay_and_sparse_reflection_are_not_reverberation() -> None:
    fs = 16000
    t = np.arange(fs // 5) / fs
    x = 10 ** (-3 * t / 0.05) * np.cos(2 * np.pi * 125 * t)
    sparse = np.zeros_like(x)
    sparse[[0, 1000]] = [1, 0.1]
    fast, echo = evaluate_rirs([x, sparse], fs)["channels"]
    assert all(value is None for value in fast["octaves"]["125"].values())
    assert all(value is None for value in echo["broadband"].values())
    assert all(band["t60_s"] is None for band in echo["octaves"].values())


def test_onsets_and_half_open_energy_windows() -> None:
    x = np.zeros((2, 2000))
    # A very weak direct pulse precedes a stronger reflection. Include the pulse
    # via the explicit onset and ignore a spurious sample before it.
    for channel, onset in zip(x, (20, 300)):
        channel[onset + np.array([-1, 0, 15, 16, 799, 800])] = [9, 0.1, 2, -3, 4, 5]
    original = x.copy()
    result = evaluate_rirs(x, 16000, onsets=[20, 300], direct_window_s=np.float32(0.001))
    assert result["direct_window_samples"] == 16
    for channel, onset in zip(result["channels"], (20, 300)):
        assert channel["onset_sample"] == onset
        assert channel["drr_db"] == pytest.approx(10 * log10(4.01 / 50))
        assert channel["c50_db"] == pytest.approx(10 * log10(29.01 / 25))
    np.testing.assert_array_equal(x, original)


def test_msc_preserves_delays_and_averages_complex_spectra_before_squaring() -> None:
    # At Hann frame centers separated by a whole window, adjacent frames have
    # zero weight. The spectra reduce to these two coefficients times a common phase.
    length = 256
    x = np.zeros((4, length * 5))
    x[0, [0, length]] = [1, 1]
    x[1, [0, length]] = [1, 2]
    x[2, [2 * length, 3 * length]] = [1, 1]
    x[3, [0, length]] = [1, -1]
    result = evaluate_rirs(x, 16000)
    assert [c["onset_sample"] for c in result["channels"]] == [0, 0, 512, 0]
    msc = result["msc"]
    assert msc["frequency_hz"] == list(np.arange(129) * 62.5)
    expected = {(0, 1): 0.9, (0, 2): 0, (0, 3): 0, (1, 2): 0, (1, 3): 0.1, (2, 3): 0}
    assert [tuple(p["channels"]) for p in msc["pairs"]] == list(expected)
    for pair, value in zip(msc["pairs"], expected.values()):
        np.testing.assert_allclose(pair["values"], value, atol=1e-12)


def test_independent_stationary_noise_has_low_mean_coherence() -> None:
    fs = 16000
    noise = np.random.default_rng(1).standard_normal((2, 2 * fs))
    pair = evaluate_rirs(noise, fs, onsets=[0, 0])["msc"]["pairs"][0]
    assert 0 < np.mean(pair["values"]) < 0.02


def test_silence_and_single_impulse_are_json_safe() -> None:
    x = np.zeros((3, 2000), dtype=np.int16)
    # A lone off-center pulse contributes to two overlapping Hann windows.
    x[0:2, 53] = -32768
    report = evaluate_rirs(x, np.int64(16000))
    json.dumps(report, allow_nan=False)
    assert report["channels"][2]["onset_sample"] is None
    for c in report["channels"]:
        assert c["drr_db"] is None and c["c50_db"] is None
        assert c["broadband"]["t60_s"] is None
    for pair in report["msc"]["pairs"]:
        assert all(v is None for v in pair["values"])
    assert evaluate_rirs([[1]], 16000)["msc"]["pairs"] == []


@pytest.mark.parametrize(
    "x", [[], [[]], [1], [[[1]]], [[1j]], [[True]], [["a"]], [[np.inf]], [[np.nan]]]
)
def test_invalid_rirs(x: list) -> None:
    with pytest.raises(ValueError, match="rirs"):
        evaluate_rirs(x, 16000)


@pytest.mark.parametrize("fs", [True, 44100, 0, 16000.0])
def test_invalid_sample_rate(fs: int) -> None:
    with pytest.raises(ValueError, match="fs"):
        evaluate_rirs([[0]], fs)


@pytest.mark.parametrize(
    "onsets", [[1], [0.0, 0.0], [-1, 0], [0, 2], [True, False], [True, 0], [0, np.bool_(False)]]
)
def test_invalid_onsets(onsets: list) -> None:
    with pytest.raises(ValueError, match="onsets"):
        evaluate_rirs([[0, 1], [1, 0]], 16000, onsets=onsets)


@pytest.mark.parametrize("width", [True, 0, -0.5, 1e-10, np.nan, np.inf, 10**400])
def test_invalid_direct_window(width: float) -> None:
    with pytest.raises(ValueError, match="direct_window_s"):
        evaluate_rirs([[0]], 16000, direct_window_s=width)
