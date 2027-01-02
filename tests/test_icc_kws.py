"""Offline CPU unit tests for ICC closed-loop metrics and Multi-Mic KWS pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("h5py")
pytest.importorskip("scipy")

import numpy as np


@pytest.fixture
def icc_kws_mod(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    import benchmark_icc_kws

    return benchmark_icc_kws


def test_howl_margin_analytical_delay_loop(icc_kws_mod: ModuleType) -> None:
    """Flat-gain delayed feedback loop of amplitude g must yield MSG = -20*log10(g)."""
    rate = 16000
    taps = 512
    gain = 0.25  # -12.0412 dB -> MSG = +12.0412 dB
    fb = np.zeros((1, 1, taps), dtype=np.float64)
    fb[0, 0, 40] = gain

    res = icc_kws_mod.compute_howl_margin(fb, sample_rate_hz=rate, proc_delay_s=0.010)
    expected_msg_db = -20.0 * np.log10(gain)
    assert abs(res.msg_peak_db - expected_msg_db) < 0.05
    assert abs(res.msg_phase_db - expected_msg_db) < 0.05
    assert res.num_phase_crossings > 10
    assert 300.0 <= res.critical_freq_hz <= 6000.0


def test_beamforming_increases_howl_margin_for_spatially_separated_feedback(
    icc_kws_mod: ModuleType,
) -> None:
    """Delay-and-sum pickup steered to talker suppresses off-axis feedback -> positive ASG."""
    rate = 16000
    taps = 512
    # Two front mics: talker arrives simultaneously at both (sample 20),
    # while rear feedback arrives out-of-phase/delayed (sample 60 vs 72).
    pickup = np.zeros((2, taps), dtype=np.float64)
    pickup[0, 20] = 1.0
    pickup[1, 20] = 1.0

    fb = np.zeros((1, 2, taps), dtype=np.float64)
    fb[0, 0, 60] = 0.2
    fb[0, 1, 72] = 0.2

    freqs = np.fft.rfftfreq(8192, 1.0 / rate)
    w_das = icc_kws_mod.delay_and_sum_weights(pickup, freqs, sample_rate_hz=rate)
    howl_single = icc_kws_mod.compute_howl_margin(fb, sample_rate_hz=rate, pickup_weights=None)
    howl_das = icc_kws_mod.compute_howl_margin(fb, sample_rate_hz=rate, pickup_weights=w_das)
    # Equal-amplitude 2-mic DAS gives up to +3 dB spatial averaging reduction on delayed feedback.
    assert howl_das.loop_rms_db < howl_single.loop_rms_db - 0.5


def test_sii_monotonic_with_snr(icc_kws_mod: ModuleType) -> None:
    """ANSI S3.5 SII must lie in [0, 1] and increase strictly with SNR."""
    rng = np.random.default_rng(11)
    speech = rng.normal(size=16000)
    noise = rng.normal(size=16000)

    sii_low = icc_kws_mod.compute_sii_ansi(speech, noise * 10.0)  # -20 dB
    sii_mid = icc_kws_mod.compute_sii_ansi(speech, noise * 1.0)  # 0 dB
    sii_high = icc_kws_mod.compute_sii_ansi(speech, noise * 0.05)  # +26 dB

    assert 0.0 <= sii_low < sii_mid < sii_high <= 1.0
    assert sii_low < 0.05
    assert sii_high > 0.95


def test_evaluate_icc_zone_offline_synthetic(icc_kws_mod: ModuleType) -> None:
    """End-to-end closed-loop ICC evaluation runs offline with dynamic head-turn robustness."""
    rate = 16000
    taps = 1024
    rng = np.random.default_rng(99)
    t_sig = np.arange(rate, dtype=np.float64) / rate
    speech = 0.5 * np.sin(2.0 * np.pi * 350.0 * t_sig) + 0.3 * rng.normal(size=rate)

    # Weak natural front-to-rear leak, strong local pickup & rear speaker delivery, low feedback.
    h_nat = np.zeros(taps, dtype=np.float64)
    h_nat[120] = 0.04
    h_nat[200:] = rng.normal(scale=0.002, size=taps - 200) * np.exp(-np.arange(taps - 200) / 160.0)

    h_pick = np.zeros((2, taps), dtype=np.float64)
    h_pick[0, 30] = 0.45
    h_pick[1, 32] = 0.42

    h_rep = np.zeros((2, taps), dtype=np.float64)
    h_rep[0, 45] = 0.40
    h_rep[1, 48] = 0.38

    h_fb = np.zeros((2, 2, taps), dtype=np.float64)
    h_fb[0, 0, 140] = 0.03
    h_fb[0, 1, 148] = 0.028
    h_fb[1, 0, 145] = 0.029
    h_fb[1, 1, 152] = 0.031

    noise_by_speed = {
        0: rng.normal(scale=0.1, size=rate * 2),
        100: rng.normal(scale=0.4, size=rate * 2),
    }
    src_xyz = np.array([[0.8, -0.3, 1.0]])
    rec_xyz = np.array([[0.6, -0.2, 1.2], [0.6, 0.2, 1.2]])
    basis = icc_kws_mod._cardioid_basis_from_rir(
        h_pick[None, :, :], src_xyz, rec_xyz, sample_rate_hz=rate
    )

    res = icc_kws_mod.evaluate_icc_zone(
        clean_speech=speech,
        natural_rir=h_nat,
        pickup_rirs=h_pick,
        repro_rirs=h_rep,
        feedback_rirs=h_fb,
        noise_by_speed_kph=noise_by_speed,
        sample_rate_hz=rate,
        pickup_dynamic_basis=basis,
        seed=5,
    )
    assert res["howl_margin_at_operating_gain_db"] >= 5.99
    assert res["per_speed"]["100"]["snr_gain_db"] > 0.0
    assert res["per_speed"]["100"]["delta_sii"] >= 0.0
    assert "sii_sweep_60deg" in res["dynamic_head_turn"]

    # Verify unstable gain raises ValueError cleanly.
    with pytest.raises(ValueError, match="unstable"):
        icc_kws_mod.synthesize_closed_loop_icc_rir(
            h_nat,
            h_pick,
            h_rep,
            h_fb,
            gain_linear=10.0 ** (res["howl_beamformed"]["msg_phase_db"] / 20.0),
            sample_rate_hz=rate,
        )


def test_multimic_kws_features_and_loso_ridge_no_speaker_leakage(icc_kws_mod: ModuleType) -> None:
    """Multi-mic log-mel features, Macro-F1, and LOSO ridge respect strict speaker isolation."""
    rng = np.random.default_rng(7)
    audio_mc = rng.normal(scale=0.2, size=(4, 4800))
    spec = icc_kws_mod.extract_multimic_logmel(audio_mc, n_frames_out=32)
    assert spec.shape == (5, 24, 32)
    assert np.isfinite(spec).all()
    # Gain invariance: scaling all mics by 5x leaves normalized features identical.
    spec_scaled = icc_kws_mod.extract_multimic_logmel(audio_mc * 5.0, n_frames_out=32)
    np.testing.assert_allclose(spec, spec_scaled, atol=1e-12)

    vec = icc_kws_mod.spectrogram_to_ridge_vector(spec)
    assert vec.shape == (8 * 24 + 4 * 24,)

    # Macro-F1 exact check.
    assert icc_kws_mod.compute_macro_f1([0, 1, 2], [0, 1, 2], n_classes=3) == pytest.approx(1.0)
    assert icc_kws_mod.compute_macro_f1([0, 1, 2], [1, 2, 0], n_classes=3) == pytest.approx(0.0)

    # LOSO ridge strict speaker isolation check: corrupting speaker 0's training rows must not
    # change predictions on held-out speaker 0.
    n_spk, n_cls, per_cell, width = 4, 3, 6, 12
    n_tot = n_spk * n_cls * per_cell
    x_tr = rng.normal(size=(n_tot, width))
    y_tr = np.repeat(np.tile(np.arange(n_cls), n_spk), per_cell)
    spk_tr = np.repeat(np.arange(n_spk), n_cls * per_cell)
    # Inject class-dependent signal so accuracy is high.
    for c in range(n_cls):
        x_tr[y_tr == c, c] += 3.0

    x_te = x_tr.copy()
    preds_clean = icc_kws_mod.fit_predict_ridge_loso(
        x_tr, y_tr, spk_tr, {"c": x_te}, {"c": spk_tr}, n_speakers=n_spk, n_classes=n_cls
    )["c"]
    assert float(np.mean(preds_clean == y_tr)) > 0.9

    x_corrupt = x_tr.copy()
    x_corrupt[spk_tr == 0] = -1e4
    preds_corrupt = icc_kws_mod.fit_predict_ridge_loso(
        x_corrupt, y_tr, spk_tr, {"c": x_te}, {"c": spk_tr}, n_speakers=n_spk, n_classes=n_cls
    )["c"]
    np.testing.assert_array_equal(preds_clean[spk_tr == 0], preds_corrupt[spk_tr == 0])


def test_markdown_report_formatting(icc_kws_mod: ModuleType) -> None:
    """Markdown report formatter handles both ICC and KWS sections cleanly."""
    dummy_icc = {
        "vehicles": {
            "sedan": {
                "shoebox_ism": {
                    "front_to_rear": {
                        "howl_beamformed": {"msg_phase_db": 18.5},
                        "added_stable_gain_db": 2.1,
                        "howl_margin_at_operating_gain_db": 6.0,
                        "c50_natural_db": 12.0,
                        "c50_icc_db": 19.5,
                        "per_speed": {
                            "100": {
                                "snr_gain_db": 5.4,
                                "sii_natural": 0.42,
                                "sii_icc": 0.68,
                                "stoi_natural": 0.61,
                                "stoi_icc": 0.78,
                            }
                        },
                        "dynamic_head_turn": {"sii_drop_60deg": -0.04},
                    }
                }
            }
        }
    }
    dummy_kws = {
        "classifier": "ridge",
        "models": {
            "shoebox_ism": {
                "measured_0deg_clean": {
                    "accuracy": 0.75,
                    "macro_f1": 0.74,
                    "gains_vs_shoebox": 0,
                    "losses_vs_shoebox": 0,
                }
            }
        },
    }
    md = icc_kws_mod.format_markdown_report(dummy_icc, dummy_kws)
    assert "## 1. In-Car Communication (ICC) Benchmark" in md
    assert "## 2. Multi-Mic In-Car KWS Benchmark" in md
    assert "sedan" in md
    assert "75.00%" in md
    assert sys.version_info.major >= 3
