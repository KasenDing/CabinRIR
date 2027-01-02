"""Offline synthetic unit tests for PR 2 dataset loaders, complementary hybrid FIR, and dataset builders."""

import json
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("h5py")
import numpy as np
from scipy.io import wavfile

from cabinrir.solvers.rir_tensor import RIRTensor

pytestmark = pytest.mark.solvers_cpu


@pytest.fixture
def pr2_mods(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType, ModuleType]:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _speech_ml import corpus, datasets, trainer

    return corpus, datasets, trainer


def test_complementary_bandpass_filters_partition_of_unity(
    pr2_mods: tuple[ModuleType, ModuleType, ModuleType],
) -> None:
    corpus, _, _ = pr2_mods
    band, comp = corpus.complementary_bandpass_filters(
        sample_rate_hz=16000, low_hz=700.0, high_hz=1500.0, half_width=128
    )
    delta = np.zeros_like(band)
    delta[128] = 1.0
    np.testing.assert_allclose(band + comp, delta, atol=1e-14)

    # Identical wave (with 240-sample latency) and GA responses reconstruct GA identically.
    rng = np.random.default_rng(5)
    ga = rng.standard_normal((2, 3, 1920))
    wave = np.pad(ga, ((0, 0), (0, 0), (240, 0)))
    combined = corpus.combine_fullband_wave_and_ga(
        wave,
        ga,
        sample_rate_hz=16000,
        wave_latency_samples=240,
        band_low_hz=700.0,
        band_high_hz=1500.0,
    )
    np.testing.assert_allclose(combined, ga, atol=1e-12)


def test_librispeech_disjoint_speaker_splits_and_noise_allowlist(
    pr2_mods: tuple[ModuleType, ModuleType, ModuleType], tmp_path: Path
) -> None:
    _, datasets, _ = pr2_mods
    ls_root = tmp_path / "LibriSpeech"
    for spk in ("100", "200", "300", "400"):
        chap = ls_root / spk / "01"
        chap.mkdir(parents=True)
        utt_id = f"{spk}-01-0001"
        wavfile.write(chap / f"{utt_id}.wav", 16000, np.ones(1600, dtype=np.int16))
        (chap / f"{spk}-01.trans.txt").write_text(f"{utt_id} HELLO WORLD\n", encoding="utf-8")

    splits = datasets.load_librispeech_splits(
        ls_root, train_speakers=2, val_speakers=1, test_speakers=1
    )
    assert [u.speaker_id for u in splits["train"]] == ["100", "200"]
    assert [u.speaker_id for u in splits["val"]] == ["300"]
    assert [u.speaker_id for u in splits["test"]] == ["400"]
    assert splits["test"][0].transcript == "HELLO WORLD"

    # Public noise allowlist excludes non-public filenames.
    nse_dir = tmp_path / "noise"
    nse_dir.mkdir()
    for name in ("dns1_001.wav", "musan_002.wav", "private_internal_003.wav"):
        wavfile.write(nse_dir / name, 16000, np.ones(800, dtype=np.int16))
    found = [p.name for p in datasets.load_public_noise_paths(nse_dir)]
    assert found == ["dns1_001.wav", "musan_002.wav"]


def test_aec_challenge_loader_filters_abnormal_and_high_residual(
    pr2_mods: tuple[ModuleType, ModuleType, ModuleType], tmp_path: Path
) -> None:
    _, datasets, _ = pr2_mods
    (tmp_path / "mic").mkdir()
    (tmp_path / "ref").mkdir()
    rows = [
        {
            "idx": 1,
            "mic_in": "/raw/blind_test_set/interspeech2021/a.wav",
            "mic_out": "/out/mic/a_mic.wav",
            "ref_out": "/out/ref/a_ref.wav",
            "delay_sec": 0.01,
            "residual_sec": 0.005,
            "abnormal": False,
        },
        {
            "idx": 2,
            "mic_in": "/raw/blind_test_set/interspeech2021/b.wav",
            "mic_out": "/out/mic/b_mic.wav",
            "ref_out": "/out/ref/b_ref.wav",
            "delay_sec": 0.01,
            "residual_sec": 0.005,
            "abnormal": True,
        },
        {
            "idx": 3,
            "mic_in": "/raw/blind_test_set/interspeech2021/c.wav",
            "mic_out": "/out/mic/c_mic.wav",
            "ref_out": "/out/ref/c_ref.wav",
            "delay_sec": 0.01,
            "residual_sec": 0.050,
            "abnormal": False,
        },
    ]
    for r in rows:
        wavfile.write(
            tmp_path / "mic" / Path(r["mic_out"]).name, 16000, np.ones(160, dtype=np.int16)
        )
        wavfile.write(
            tmp_path / "ref" / Path(r["ref_out"]).name, 16000, np.ones(160, dtype=np.int16)
        )
    (tmp_path / "details.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    pairs = datasets.load_aec_challenge_real_pairs(tmp_path, max_residual_sec=0.015)
    assert len(pairs) == 1 and pairs[0].mic_path.name == "a_mic.wav"


def test_synthetic_dataset_builders_deterministic_shapes(
    pr2_mods: tuple[ModuleType, ModuleType, ModuleType],
) -> None:
    _, _, trainer = pr2_mods
    rng = np.random.default_rng(1)

    def _tensor(s: int, r: int) -> RIRTensor:
        rirs = np.zeros((s, r, 64), dtype=np.float32)
        for i in range(s):
            for j in range(r):
                rirs[i, j, 4 + i + j] = 0.6
        return RIRTensor(
            rirs=rirs,
            sample_rate_hz=16000,
            metadata={
                "cabin_spec": {"body_class": "synthetic"},
                "material_spec": {"type": "synthetic"},
                "seed": 0,
                "solver_version": "synthetic",
                "direction": "forward",
                "c0": 343.0,
                "crossover_hz": None,
                "source_positions": [[float(i), 0.0, 0.5] for i in range(s)],
                "receiver_positions": [[0.5, float(j), 1.0] for j in range(r)],
            },
        )

    echo_t = [_tensor(2, 4)]
    talk_t = [_tensor(3, 4)]
    speech = [rng.standard_normal(4000) * 0.2 for _ in range(4)]
    noise = [rng.standard_normal(6000) * 0.1 for _ in range(3)]

    aec_cfg = trainer.AECTrainConfig(clip_samples=2000, n_train_examples=6, n_val_examples=2)
    aec_a = trainer.build_synthetic_aec_dataset(
        echo_t, talk_t, speech, noise, n_examples=6, config=aec_cfg, seed=7
    )
    aec_b = trainer.build_synthetic_aec_dataset(
        echo_t, talk_t, speech, noise, n_examples=6, config=aec_cfg, seed=7
    )
    assert aec_a["mic"].shape == (6, 2000) and aec_a["far"].shape == (6, 2000)
    np.testing.assert_array_equal(aec_a["mic"], aec_b["mic"])

    bf_cfg = trainer.BFTrainConfig(
        n_mics=4, clip_samples=2000, n_train_examples=6, n_val_examples=2
    )
    bf_a = trainer.build_synthetic_bf_dataset(
        talk_t, speech, noise, n_examples=6, config=bf_cfg, seed=9
    )
    bf_b = trainer.build_synthetic_bf_dataset(
        talk_t, speech, noise, n_examples=6, config=bf_cfg, seed=9
    )
    assert bf_a["mic"].shape == (6, 4, 2000) and bf_a["target"].shape == (6, 2000)
    assert bf_a["target_tdoa_s"].shape == (6, 4)
    assert np.all(bf_a["target_tdoa_s"][:, 0] == 0.0)
    np.testing.assert_array_equal(bf_a["mic"], bf_b["mic"])
    np.testing.assert_array_equal(bf_a["target_tdoa_s"], bf_b["target_tdoa_s"])


def test_seek_segment_reader_and_aishell1_disjoint_loader(
    pr2_mods: tuple[ModuleType, ModuleType, ModuleType], tmp_path: Path
) -> None:
    _, datasets, _ = pr2_mods
    sig = (np.sin(2 * np.pi * 440.0 * np.arange(32000) / 16000.0) * 16000).astype(np.int16)
    wav_path = tmp_path / "tone.wav"
    wavfile.write(wav_path, 16000, sig)
    full = datasets.read_audio_mono_16k(wav_path, target_rate=16000)
    seg = datasets.read_audio_segment_16k(
        wav_path, start_seconds=0.5, duration_seconds=0.75, target_rate=16000
    )
    assert len(seg) == 12000
    np.testing.assert_allclose(seg, full[8000:20000], atol=1e-6)

    a1_root = tmp_path / "aishell1" / "data_aishell" / "wav" / "train"
    for spk in ("S0001", "S0002", "S0003"):
        d = a1_root / spk
        d.mkdir(parents=True)
        wavfile.write(d / f"{spk}_01.wav", 16000, sig[:1600])
    splits = datasets.load_aishell1_splits(
        tmp_path / "aishell1", train_speakers=2, val_speakers=1, max_utts_per_speaker=2
    )
    assert len(splits["train"]) == 2 and len(splits["val"]) == 1
    assert {p.parent.name for p in splits["train"]} == {"S0001", "S0002"}
    assert {p.parent.name for p in splits["val"]} == {"S0003"}
