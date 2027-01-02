"""Offline CPU tests for multi-vehicle corpus generation, models, and benchmark reporting."""

from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np

from cabinrir.geometry import load_cabin_spec
from cabinrir.materials import default_automotive_profile

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def speech_ml(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType, ModuleType]:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_sim2real_benchmark
    from _speech_ml import corpus, models

    return corpus, models, run_sim2real_benchmark


def test_seat_mouth_poses_valid_for_all_six_vehicle_presets(
    speech_ml: tuple[ModuleType, ModuleType, ModuleType],
) -> None:
    corpus, _, _ = speech_ml
    for name in corpus.ALL_VEHICLES:
        spec = load_cabin_spec(corpus.CONFIGS_DIR / "vehicles" / f"{name}.json")
        all_poses = corpus.seat_mouth_poses(spec, occupied_only=False)
        occ_poses = corpus.seat_mouth_poses(spec, occupied_only=True)
        assert len(all_poses) == sum(spec.interior.row_sizes)
        assert 1 <= len(occ_poses) <= len(all_poses)
        for pose in all_poses:
            pose.check_position(spec.envelope)


def test_profile_octave_table_strict_vs_clamp_provenance(
    speech_ml: tuple[ModuleType, ModuleType, ModuleType],
) -> None:
    corpus, _, _ = speech_ml
    profile = default_automotive_profile()
    tags = tuple(profile.surfaces)
    # Default automotive profile shares [500, 2000] Hz, so strict mode must reject 125/4000/8000 Hz.
    with pytest.raises(ValueError, match="Unsupported material bands"):
        corpus.profile_octave_table(profile, tags, 16000, out_of_band="strict")

    table, clamped = corpus.profile_octave_table(profile, tags, 16000, out_of_band="clamp")
    assert set(table) == set(tags)
    for tag, row in table.items():
        assert len(row["absorption"]) == 7 and len(row["scattering"]) == 7
        assert all(0.0 <= a <= 1.0 for a in row["absorption"])
    # Headliner declares [500, 2000] Hz -> 125, 250, 4000, 8000 Hz must be explicitly recorded.
    assert clamped["headliner"] == [125, 250, 4000, 8000]


def test_adaptive_nlms_aec_converges_single_talk_and_preserves_double_talk(
    speech_ml: tuple[ModuleType, ModuleType, ModuleType],
) -> None:
    _, models, _ = speech_ml
    rng = np.random.default_rng(123)
    n = 4000
    farend = rng.standard_normal(n) * 0.4
    true_rir = np.zeros(64)
    true_rir[[5, 12, 23]] = [0.7, -0.35, 0.15]
    echo = np.convolve(farend, true_rir)[:n]

    prior = models.rir_energy_prior(true_rir[None, :], 64, sigma_samples=2.0)[0]
    aec = models.AdaptiveNLMSAEC(filter_len=64, step_size=0.5, tap_prior=prior)
    res_single = aec.process(echo, farend)
    # Steady-state second half achieves strong echo suppression.
    erle_tail = 10.0 * np.log10(np.sum(echo[2000:] ** 2) / np.sum(res_single.estimate[2000:] ** 2))
    assert erle_tail > 15.0

    # Double-talk: with converged taps on the same plant, DTD freezes adaptation
    # so near-end speech is preserved cleanly while echo is cancelled.
    nearend = rng.standard_normal(n) * 0.6
    res_dt = aec.process(nearend + echo, farend, initial_taps=res_single.taps)
    err = res_dt.estimate - nearend
    sdr = 10.0 * np.log10(np.sum(nearend**2) / np.sum(err**2))
    assert sdr > 15.0


def test_frequency_domain_mvdr_suppresses_spatially_separated_interferer(
    speech_ml: tuple[ModuleType, ModuleType, ModuleType],
) -> None:
    _, models, _ = speech_ml
    rate = 16000
    n = 8000
    rng = np.random.default_rng(42)
    # 4-mic array: target arrives simultaneously across mics; interferer is delayed across mics.
    h_tgt = np.zeros((4, 32))
    h_tgt[:, 4] = 1.0
    h_itf = np.zeros((4, 32))
    for m in range(4):
        h_itf[m, 4 + 3 * m] = 1.0

    s_tgt = rng.standard_normal(n)
    s_itf = rng.standard_normal(n)
    tgt_mic = np.stack([np.convolve(s_tgt, h_tgt[m])[:n] for m in range(4)])
    itf_mic = np.stack([np.convolve(s_itf, h_itf[m])[:n] for m in range(4)])

    cov = models.FrequencyDomainMVDR.estimate_noise_covariance(itf_mic, sample_rate_hz=rate)
    mvdr = models.FrequencyDomainMVDR(
        h_tgt, sample_rate_hz=rate, ref_mic=0, diag_loading=1e-2, noise_cov=cov
    )
    out_tgt = mvdr.apply(tgt_mic)
    out_itf = mvdr.apply(itf_mic)
    in_sir = 10.0 * np.log10(np.sum(tgt_mic[0] ** 2) / np.sum(itf_mic[0] ** 2))
    out_sir = 10.0 * np.log10(np.sum(out_tgt**2) / np.sum(out_itf**2))
    assert out_sir - in_sir > 8.0


def test_report_formatting_and_atomic_write(
    speech_ml: tuple[ModuleType, ModuleType, ModuleType], tmp_path: Path
) -> None:
    _, _, bench = speech_ml
    rng = np.random.default_rng(7)
    n = 640
    far = rng.standard_normal(n)
    echo = 0.5 * far
    near = rng.standard_normal(n)
    cases = [
        bench.AECTestCase("c1", "single_talk", "mpv_3row", echo, far, echo_ref=echo),
        bench.AECTestCase(
            "c2", "double_talk", "mpv_3row", near + 0.2 * echo, far, nearend_ref=near
        ),
    ]
    base_res = bench.evaluate_aec_processor(cases, lambda y, x: y - 0.25 * x)
    cand_res = bench.evaluate_aec_processor(cases, lambda y, x: y - 0.45 * x)

    bf_case = bench.BeamformingTestCase(
        case_id="b1",
        vehicle="mpv_3row",
        mic_mix=np.stack([near + 0.5 * far, near - 0.4 * far]),
        target_mic=np.stack([near, near]),
        interferer_mic=np.stack([0.5 * far, -0.4 * far]),
        transcript="open the window",
    )
    _, models, _ = speech_ml
    h_steer = np.zeros((2, 16))
    h_steer[:, 0] = 1.0
    bf = models.FrequencyDomainMVDR(h_steer, sample_rate_hz=16000)
    bf_items, wer = bench.evaluate_linear_beamformer(
        [bf_case], lambda _c: bf, asr_fn=lambda waves: ["open window" for _ in waves]
    )
    assert wer == pytest.approx(1 / 3, abs=1e-12)

    md = bench.format_benchmark_report(
        title="Test Report",
        scope_note="Synthetic unit check.",
        aec_results={"shoebox_ism": base_res, "cabinrir_hybrid": cand_res},
        bf_results={"shoebox_ism": (bf_items, wer)},
    )
    assert "## Echo Cancellation (AEC)" in md
    assert "## Multi-Microphone Beamforming" in md
    assert "33.33%" in md

    out = tmp_path / "report.md"
    bench._write_new_file(out, md)
    assert out.read_text(encoding="utf-8") == md
    with pytest.raises(FileExistsError):
        bench._write_new_file(out, "overwrite attempt")


def test_end_to_end_shoebox_corpus_and_cpu_benchmark(
    speech_ml: tuple[ModuleType, ModuleType, ModuleType], tmp_path: Path
) -> None:
    pytest.importorskip("pyroomacoustics", minversion="0.11.1")
    corpus, _, bench = speech_ml
    corpus_dir = tmp_path / "corpus"
    manifest = corpus.build_vehicle_corpus(
        corpus_dir,
        generators=("shoebox_ism",),
        train_vehicles=("hatchback",),
        held_out_vehicles=("mpv_3row",),
        variants_per_vehicle=1,
        sample_rate_hz=16000,
        base_seed=10,
    )
    assert (corpus_dir / "manifest.json").is_file()
    assert len(manifest.entries) == 4
    reloaded = corpus.CorpusManifest.load(corpus_dir / "manifest.json")
    assert reloaded == manifest

    out_md = tmp_path / "bench.md"
    out_json = tmp_path / "bench.json"
    bench.main(
        [
            "--manifest",
            str(corpus_dir / "manifest.json"),
            "--output-md",
            str(out_md),
            "--output-json",
            str(out_json),
            "--filter-len",
            "256",
        ]
    )
    assert out_md.is_file() and out_json.is_file()
    text = out_md.read_text(encoding="utf-8")
    assert "shoebox_ism" in text and "Provenance" in text


def test_end_to_end_shoebox_vs_cpu_ga_on_occupied_cabins(
    speech_ml: tuple[ModuleType, ModuleType, ModuleType], tmp_path: Path
) -> None:
    pytest.importorskip("cadquery")
    pytest.importorskip("pyroomacoustics", minversion="0.11.1")
    corpus, _, bench = speech_ml
    corpus_dir = tmp_path / "corpus_ga"
    manifest = corpus.build_vehicle_corpus(
        corpus_dir,
        generators=("shoebox_ism", "cpu_ga"),
        train_vehicles=("hatchback",),
        held_out_vehicles=("coupe",),
        variants_per_vehicle=1,
        sample_rate_hz=16000,
        base_seed=21,
        n_rays=256,
    )
    assert len(manifest.entries) == 8
    md, payload = bench.run_cpu_smoke_benchmark(
        corpus_dir / "manifest.json", seed=0, filter_len=256
    )
    assert "shoebox_ism" in md and "cpu_ga" in md
    assert set(payload["aec"]) == {"shoebox_ism", "cpu_ga"}
    assert set(payload["beamforming"]) == {"shoebox_ism", "cpu_ga"}


def test_geometric_tdoa_gcc_phat_and_steered_mvdr_baselines(
    speech_ml: tuple[ModuleType, ModuleType, ModuleType],
) -> None:
    _, models, _ = speech_ml
    rate = 16000
    mics = np.array([[0.0, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.80, 0.0], [0.0, 0.84, 0.0]])
    src = np.array([0.22, 0.02, -0.30])
    tdoa = models.geometric_tdoa_seconds(src, mics, ref_mic=0, c0=343.0)
    assert tdoa.shape == (4,) and tdoa[0] == 0.0
    assert tdoa[2] > 0.001 and tdoa[3] > tdoa[2]

    # Verify GCC-PHAT sign & accuracy on known integer-sample delays.
    rng = np.random.default_rng(17)
    n = 8000
    base_sig = rng.standard_normal(n)
    true_lags = [0, 2, -5, 7]
    delayed = np.stack([np.roll(base_sig, lag) for lag in true_lags], axis=0)
    est_tdoa = models.estimate_gcc_phat_tdoa(delayed, sample_rate_hz=rate, ref_mic=0)
    np.testing.assert_allclose(est_tdoa, np.array(true_lags) / rate, atol=0.3 / rate)

    # Verify steered delay-and-sum & geometric MVDR improve SIR on 0 dB spatially separated sources.
    s_tgt = rng.standard_normal(n)
    s_itf = rng.standard_normal(n)
    tgt_lags = [0, 0, 12, 13]
    itf_lags = [0, -1, -14, -14]
    tgt_mc = np.stack([np.roll(s_tgt, lag) for lag in tgt_lags], axis=0)
    itf_mc = np.stack([np.roll(s_itf, lag) for lag in itf_lags], axis=0)
    mix_mc = tgt_mc + itf_mc
    tgt_tdoa = np.array(tgt_lags, dtype=np.float64) / rate

    out_ds = models.steered_delay_and_sum(mix_mc, tgt_tdoa, sample_rate_hz=rate)
    out_mvdr = models.geometric_mvdr_beamform(mix_mc, tgt_tdoa, sample_rate_hz=rate, ref_mic=0)
    assert out_ds.shape == (n,) and out_mvdr.shape == (n,)
    from _speech_ml.metrics import bss_sir_sdr

    in_sir = bss_sir_sdr(tgt_mc[0], itf_mc[0], mix_mc[0]).sir_db
    ds_sir = bss_sir_sdr(tgt_mc[0], itf_mc[0], out_ds).sir_db
    mvdr_sir = bss_sir_sdr(tgt_mc[0], itf_mc[0], out_mvdr).sir_db
    assert ds_sir > in_sir + 3.0
    assert mvdr_sir > in_sir + 6.0
