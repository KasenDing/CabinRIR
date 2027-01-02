"""Offline synthetic checks for AEC and beamforming mixture synthesis (Guardrail #5)."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")

import numpy as np

from cabinrir.augmentation import (
    AECMixture,
    BeamformingMixture,
    NonlinearPlaybackConfig,
    sample_nonlinear_playback,
    synthesize_aec_mixture,
    synthesize_beamforming_mixture,
)
from cabinrir.solvers.rir_tensor import RIRTensor

pytestmark = pytest.mark.solvers_cpu


def _synthetic_rir(rirs: np.ndarray, rate: int = 16000) -> RIRTensor:
    s, r, _ = rirs.shape
    return RIRTensor(
        rirs=rirs.astype(np.float32),
        sample_rate_hz=rate,
        metadata={
            "cabin_spec": {"body_class": "synthetic"},
            "material_spec": {"type": "synthetic"},
            "seed": 0,
            "solver_version": "synthetic-test",
            "direction": "forward",
            "c0": 343.0,
            "crossover_hz": None,
            "source_normalization": "green",
            "source_positions": [[0.5 + 0.1 * i, 0.0, 0.5] for i in range(s)],
            "receiver_positions": [[1.0 + 0.1 * j, 0.0, 1.0] for j in range(r)],
        },
    )


def test_aec_double_talk_preserves_dry_reference_and_calibrates_ser_snr() -> None:
    rate = 16000
    rng = np.random.default_rng(7)
    # 2 loudspeakers -> 3 microphones, 1 talker -> 3 microphones
    h_echo = np.zeros((2, 3, 64), dtype=np.float32)
    h_echo[0, :, 4] = [0.6, 0.4, 0.3]
    h_echo[1, :, 7] = [0.3, 0.5, 0.4]
    h_near = np.zeros((1, 3, 64), dtype=np.float32)
    h_near[0, :, 2] = [0.8, 0.7, 0.6]

    echo_tensor = _synthetic_rir(h_echo, rate)
    near_tensor = _synthetic_rir(h_near, rate)
    echo_before = echo_tensor.rirs.copy()

    n = 1600
    farend = rng.standard_normal((2, n)) * 0.5
    nearend = rng.standard_normal((1, n)) * 0.3
    noise = rng.standard_normal((3, n + 500)) * 0.1
    playback = sample_nonlinear_playback(2, seed=11)

    mix = synthesize_aec_mixture(
        echo_tensor,
        farend,
        sample_rate_hz=rate,
        seed=42,
        nearend_rir=near_tensor,
        nearend_dry=nearend,
        ser_db=3.0,
        playback=playback,
        noise=noise,
        noise_sample_rate_hz=rate,
        snr_db=12.0,
    )
    assert isinstance(mix, AECMixture)
    assert mix.mic_mix.shape == (3, n)
    # Guardrail #5: linear RIR tensor and dry far-end reference are never mutated or distorted.
    np.testing.assert_array_equal(echo_tensor.rirs, echo_before)
    np.testing.assert_array_equal(mix.farend_ref, farend)
    # Exact component decomposition.
    np.testing.assert_allclose(
        mix.mic_mix, mix.nearend_mic + mix.echo_mic + mix.noise_mic, atol=1e-14
    )
    # Exact SER and SNR calibration.
    ser = 10.0 * np.log10(np.sum(mix.nearend_mic**2) / np.sum(mix.echo_mic**2))
    snr = 10.0 * np.log10(np.sum(mix.nearend_mic**2) / np.sum(mix.noise_mic**2))
    assert ser == pytest.approx(3.0, abs=1e-11)
    assert snr == pytest.approx(12.0, abs=1e-11)
    assert mix.noise_offset_samples is not None

    # Deterministic replay across identical seeds.
    repeat = synthesize_aec_mixture(
        echo_tensor,
        farend,
        sample_rate_hz=rate,
        seed=42,
        nearend_rir=near_tensor,
        nearend_dry=nearend,
        ser_db=3.0,
        playback=playback,
        noise=noise,
        noise_sample_rate_hz=rate,
        snr_db=12.0,
    )
    np.testing.assert_array_equal(repeat.mic_mix, mix.mic_mix)
    assert repeat.echo_gain == mix.echo_gain
    assert repeat.noise_gain == mix.noise_gain
    assert repeat.noise_offset_samples == mix.noise_offset_samples

    # Nonlinear playback must change the echo waveform compared to linear playback.
    linear_mix = synthesize_aec_mixture(
        echo_tensor,
        farend,
        sample_rate_hz=rate,
        seed=42,
        nearend_rir=near_tensor,
        nearend_dry=nearend,
        ser_db=3.0,
        playback=None,
        noise=noise,
        noise_sample_rate_hz=rate,
        snr_db=12.0,
    )
    assert not np.allclose(mix.echo_mic, linear_mix.echo_mic)


def test_aec_single_talk_and_keep_tail() -> None:
    rate = 16000
    h = np.zeros((1, 2, 16), dtype=np.float32)
    h[0, :, 3] = [1.0, 0.5]
    tensor = _synthetic_rir(h, rate)
    far = np.zeros((1, 64))
    far[0, 10] = 0.8
    noise = np.random.default_rng(3).standard_normal((2, 200))

    mix = synthesize_aec_mixture(
        tensor,
        far,
        sample_rate_hz=rate,
        seed=5,
        noise=noise,
        noise_sample_rate_hz=rate,
        snr_db=20.0,
        keep_tail=True,
    )
    assert mix.mic_mix.shape == (2, 64 + 16 - 1)
    assert not np.any(mix.nearend_mic)
    assert mix.echo_gain == 1.0
    snr = 10.0 * np.log10(np.sum(mix.echo_mic**2) / np.sum(mix.noise_mic**2))
    assert snr == pytest.approx(20.0, abs=1e-11)


def test_beamforming_mixture_calibrates_sir_and_snr() -> None:
    rate = 16000
    rng = np.random.default_rng(9)
    h_tgt = np.zeros((1, 4, 32), dtype=np.float32)
    h_tgt[0, :, 5] = [0.8, 0.7, 0.6, 0.5]
    h_itf = np.zeros((1, 4, 32), dtype=np.float32)
    h_itf[0, :, 9] = [0.4, 0.6, 0.8, 0.5]

    n = 1200
    s_tgt = rng.standard_normal((1, n))
    s_itf = rng.standard_normal((1, n))
    noise = rng.standard_normal((4, n + 400))

    mix = synthesize_beamforming_mixture(
        _synthetic_rir(h_tgt, rate),
        s_tgt,
        sample_rate_hz=rate,
        seed=17,
        interferer_rir=_synthetic_rir(h_itf, rate),
        interferer_dry=s_itf,
        sir_db=-2.5,
        noise=noise,
        noise_sample_rate_hz=rate,
        snr_db=6.0,
    )
    assert isinstance(mix, BeamformingMixture)
    assert mix.mic_mix.shape == (4, n)
    np.testing.assert_allclose(
        mix.mic_mix, mix.target_mic + mix.interferer_mic + mix.noise_mic, atol=1e-14
    )
    sir = 10.0 * np.log10(np.sum(mix.target_mic**2) / np.sum(mix.interferer_mic**2))
    snr = 10.0 * np.log10(np.sum(mix.target_mic**2) / np.sum(mix.noise_mic**2))
    assert sir == pytest.approx(-2.5, abs=1e-11)
    assert snr == pytest.approx(6.0, abs=1e-11)


def test_sample_nonlinear_playback_determinism_and_validation() -> None:
    cfg_a = sample_nonlinear_playback(3, seed=99, memory_taps=4)
    cfg_b = sample_nonlinear_playback(3, seed=99, memory_taps=4)
    assert cfg_a.clip_mode == cfg_b.clip_mode
    assert cfg_a.clip_threshold == cfg_b.clip_threshold
    assert cfg_a.polynomial_coefficients is not None and cfg_b.polynomial_coefficients is not None
    np.testing.assert_array_equal(cfg_a.polynomial_coefficients, cfg_b.polynomial_coefficients)
    assert cfg_a.polynomial_coefficients.shape == (3, 3, 4)
    np.testing.assert_array_equal(cfg_a.polynomial_coefficients[:, 0, 0], np.ones(3))
    assert 0.65 <= cfg_a.clip_threshold <= 0.95

    with pytest.raises(ValueError, match="clip_mode and clip_threshold"):
        NonlinearPlaybackConfig(clip_mode="hard")
    with pytest.raises(ValueError, match="n_sources"):
        sample_nonlinear_playback(0, seed=0)
    with pytest.raises(ValueError, match="seed"):
        sample_nonlinear_playback(1, seed=-1)


def test_mixture_validation_rejects_mismatched_inputs() -> None:
    h = _synthetic_rir(np.ones((1, 2, 8), dtype=np.float32), 16000)
    h_bad_mics = _synthetic_rir(np.ones((1, 3, 8), dtype=np.float32), 16000)
    dry = np.ones((1, 32))

    with pytest.raises(ValueError, match="ser_db requires"):
        synthesize_aec_mixture(h, dry, sample_rate_hz=16000, seed=0, ser_db=0.0)
    with pytest.raises(ValueError, match="both be provided"):
        synthesize_aec_mixture(h, dry, sample_rate_hz=16000, seed=0, nearend_dry=dry)
    with pytest.raises(ValueError, match="receiver count"):
        synthesize_aec_mixture(
            h, dry, sample_rate_hz=16000, seed=0, nearend_rir=h_bad_mics, nearend_dry=dry
        )
    with pytest.raises(ValueError, match="sir_db requires"):
        synthesize_beamforming_mixture(h, dry, sample_rate_hz=16000, seed=0, sir_db=0.0)
    with pytest.raises(ValueError, match="noise_sample_rate_hz"):
        synthesize_beamforming_mixture(
            h, dry, sample_rate_hz=16000, seed=0, noise=np.ones((2, 64)), snr_db=5.0
        )
