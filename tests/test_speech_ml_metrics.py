"""Offline unit tests for AEC, beamforming, WER and paired statistical metrics."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
import numpy as np

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def metrics(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _speech_ml import metrics as mod

    return mod


def test_erle_and_segmental_erle_analytic(metrics: ModuleType) -> None:
    echo = np.ones(640)
    residual = 0.1 * echo
    assert metrics.erle_db(echo, residual) == pytest.approx(20.0, abs=1e-12)
    assert metrics.segmental_erle_db(echo, residual, frame_len=160, hop=80) == pytest.approx(
        20.0, abs=1e-10
    )

    # Inactive silence prefix is excluded from segmental ERLE.
    echo_active = np.concatenate([np.zeros(320), np.ones(640)])
    res_active = np.concatenate([np.full(320, 10.0), 0.5 * np.ones(640)])
    seg = metrics.segmental_erle_db(echo_active, res_active, frame_len=160, hop=160)
    assert seg == pytest.approx(10.0 * np.log10(4.0), abs=1e-10)


def test_sdr_and_si_sdr_invariance(metrics: ModuleType) -> None:
    t = np.linspace(0, 1, 1000, endpoint=False)
    ref = np.sin(2 * np.pi * 5 * t)
    noise = 0.1 * np.cos(2 * np.pi * 13 * t)  # orthogonal to ref on integer cycles
    est = ref + noise
    expected = 10.0 * np.log10(np.dot(ref, ref) / np.dot(noise, noise))
    assert metrics.sdr_db(ref, est) == pytest.approx(expected, abs=1e-10)
    assert metrics.si_sdr_db(ref, est) == pytest.approx(expected, abs=1e-10)
    # Scaling estimate preserves SI-SDR identically while degrading standard SDR.
    assert metrics.si_sdr_db(ref, 3.5 * est) == pytest.approx(expected, abs=1e-10)
    assert metrics.sdr_db(ref, 3.5 * est) < expected


def test_sir_snr_and_bss_projection(metrics: ModuleType) -> None:
    t = np.linspace(0, 1, 1024, endpoint=False)
    tgt = np.sin(2 * np.pi * 4 * t)
    itf = np.sin(2 * np.pi * 9 * t)
    art = np.sin(2 * np.pi * 17 * t)
    assert metrics.sir_db(tgt, 0.5 * itf) == pytest.approx(10.0 * np.log10(4.0), abs=1e-12)
    assert metrics.delta_sir_db(tgt, itf, tgt, 0.25 * itf) == pytest.approx(
        10.0 * np.log10(16.0), abs=1e-12
    )
    assert metrics.delta_snr_db(tgt, itf, tgt, 0.5 * itf) == pytest.approx(
        10.0 * np.log10(4.0), abs=1e-12
    )

    est = 2.0 * tgt + 0.2 * itf + 0.1 * art
    bss = metrics.bss_sir_sdr(tgt, itf, est)
    assert bss.sir_db == pytest.approx(20.0, abs=1e-10)
    assert bss.sdr_db == pytest.approx(10.0 * np.log10(4.0 / (0.04 + 0.01)), abs=1e-10)
    assert bss.sar_db == pytest.approx(10.0 * np.log10((4.0 + 0.04) / 0.01), abs=1e-10)


def test_wer_and_cer_exact_edits(metrics: ModuleType) -> None:
    refs = ["Navigate to the airport!", "Turn left at Main Street."]
    hyps = ["navigate to airport", "turn right at old main street"]
    # Utt 1: 1 deletion ("the") out of 4 words.
    # Utt 2: 1 sub ("left"->"right"), 1 ins ("old") out of 5 words.
    res = metrics.word_error_rate(refs, hyps)
    assert (res.substitutions, res.deletions, res.insertions, res.reference_units) == (1, 1, 1, 9)
    assert res.rate == pytest.approx(3 / 9, abs=1e-12)

    perfect = metrics.word_error_rate(["Hello, World!"], ["hello world"])
    assert perfect.rate == 0.0

    cer = metrics.char_error_rate(["abc"], ["axc"])
    assert (cer.substitutions, cer.deletions, cer.insertions, cer.reference_units) == (1, 0, 0, 3)
    assert cer.rate == pytest.approx(1 / 3, abs=1e-12)


def test_paired_summary_ties_direction_and_determinism(metrics: ModuleType) -> None:
    base = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    cand = np.array([2.0, 2.0 + 1e-12, 2.5, 6.0, 7.0])
    a = metrics.paired_summary(cand, base, seed=13, n_bootstrap=500)
    b = metrics.paired_summary(cand, base, seed=13, n_bootstrap=500)
    assert a == b
    assert (a.n, a.wins, a.losses, a.ties) == (5, 3, 1, 1)
    assert a.median_delta == pytest.approx(1.0)
    assert a.ci95_low <= a.median_delta <= a.ci95_high

    # Lower-is-better metric (e.g., WER): negative delta is a win.
    wer_cmp = metrics.paired_summary(
        [0.10, 0.20, 0.15], [0.15, 0.18, 0.15], higher_is_better=False, seed=0
    )
    assert (wer_cmp.wins, wer_cmp.losses, wer_cmp.ties) == (1, 1, 1)


def test_invalid_metric_inputs_rejected(metrics: ModuleType) -> None:
    with pytest.raises(ValueError):
        metrics.erle_db([0.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        metrics.sdr_db([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        metrics.word_error_rate(["   "], ["hello"])
    with pytest.raises(ValueError, match="16000"):
        metrics.pesq_wb([1.0, 2.0], [1.0, 2.0], sample_rate_hz=8000)
