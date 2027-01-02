# Paired steering and echo benchmark

Run [one command](../../scripts/benchmark_speech_ml.py) to compare predictions with the measured MPV in two tasks. It holds placement and sound speed fixed across tasks in each report. At the wave placement the 10 PPW hybrid beat the shoebox on **19 of 56** steering pairs. Its median echo reduction relative to the shoebox was **negative in all six speech splits**. Keep the shoebox as a control.

To [score the echo residual through the passenger beam](ECHO_REPLAY.md#does-cancellation-improve-after-steering), use the same recordings and nominal placement. For a trained recognizer, run the separate [spoken-digit comparison](SPOKEN_DIGITS.md). It holds out a speaker and tests all five training conditions on identical measured paths.

## Run from a checkout

Use Python 3.12 and a POSIX shell. Install from the repository root, obtain the [verified vehicle archive](IN_CAR_MCVAMPIRE.md#download-and-inspect) and download the [five original LibriTTS clips](ECHO_REPLAY.md#hold-the-test-utterances-fixed) with the loop there. The five filenames run from `gt1_orig.wav` through `gt5_orig.wav`. Skip the separate echo runs.

```bash
python -m pip install ".[geometry,solvers-cpu,calibration]"
python scripts/download_mcvampire.py
# With the original recordings in data/libritts/
mkdir -p data/reports
python scripts/benchmark_speech_ml.py --output data/reports/early.md
```

The default run needs no external wave engine. For the hybrid, follow the [pinned CPU setup](../specs/pffdtd_scene.md#run-the-cpu-reference) in a separate trusted directory. Set `trial` to the directory containing `env` and `pffdtd`. Each run uses eleven excitations and can take tens of minutes. Choose 10 or 12 points per wavelength (PPW).

```bash
CABINRIR_PFFDTD_TRIAL="$trial" python scripts/benchmark_speech_ml.py \
    --hybrid-ppw 10 --output data/reports/hybrid-10.md
```

For nondefault inputs pass the local ZIP as the first argument and use `--libritts-dir DIR`. The benchmark runs offline. It verifies the archive and all five clips before simulation. The hybrid run also checks the external imports. Choose a **new file** in an existing directory on a filesystem supporting hard links. The script publishes a complete report only on success. It records package versions, Python source digests, archive checksum, input hashes and credits. Keep recordings, trial directories and generated reports out of Git.

## Read a report

| Mode | Mic 1 height (m) | Sound speed (m/s) | Echo latency (ms) | Taps at 16 kHz | Steering median paired ΔSIR vs Box (dB) | Better |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early, MPV | 1.27 | 343.0 | 15 | 1840 | −0.80 | 17/56 |
| Hybrid run, MPV | 1.21 | 343.2 | 23 | 1968 | −0.52 | 19/56 |
| Hybrid run, Hybrid 10 | 1.21 | 343.2 | 23 | 1968 | −0.40 | 19/56 |

**Compare within a run.** The hybrid run lowers all endpoints by 60 mm for wave clearance. It recomputes the controls, crosses pressure at 1500 Hz and adds the same 8 ms crossover delay to the other echo paths. Only the last two rows share these conditions. The cabin has seats, no occupants and illustrative materials. Box uses pyroomacoustics images. MPV includes visible direct paths and up to two specular reflections.

- [Steering](BEAMFORMING.md#evaluate-all-ordered-seat-pairs) uses eight forward mouths and all 14 microphones. Score target and interfering transfer functions at 500–4000 Hz. Subtract the Box improvement within each ordered pair before taking the median. The [crossover checks](BEAMFORMING.md#check-the-overlap-before-scoring) report cancellation, M1 reciprocity and sensitivity to output rate.
- [Echo replay](ECHO_REPLAY.md#extend-adaptation-to-one-second) uses LS5 and LS6 to the same array at 400–6000 Hz. Adapt normalized LMS from zero on the first second of clip 1, 2 or 3. Freeze the resulting filter and score clips 4 and 5 separately from rest, including the tail. For each split, subtract Box ERLE from the candidate ERLE within each of 28 paths. Count wins above 10⁻¹⁰ dB. Positive changes favor the candidate.

| Mode and prior | 1 → 4 | 1 → 5 | 2 → 4 | 2 → 5 | 3 → 4 | 3 → 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early, MPV | −0.434 | −0.597 | −1.028 | −1.137 | −0.544 | −0.550 |
| Hybrid run, MPV | −0.522 | −0.901 | −1.688 | −1.740 | −0.614 | −0.565 |
| Hybrid run, Hybrid 10 | −0.217 | −0.270 | −0.175 | −0.472 | −0.118 | −0.320 |

Each cell is a median paired ERLE change in dB, indexed by pilot → test. The same paths recur across splits. At nominal height four MPV priors fall back to uniform weights (LS5/M3, LS5/M4, LS6/M1, LS6/M2). They account for **9 of the 15 wins** across six splits. The remaining 24 paths yield 6 wins in 144 comparisons. The shifted MPV has no uniform fallbacks. The last table in each report fixes these groups from simulated MPV weights before replay, including for the Hybrid comparison. An empty group reads `—` and `0/0`. All paths remain in the main table.

## Multi-vehicle sim-to-real harness

To compare matched multi-vehicle synthetic corpora (**Shoebox ISM**, **CPU geometric ray tracing**, and **CabinRIR Hybrid**) with literature-sourced materials (`default_automotive_materials.json` / `automotive_material_bounds()`), loudspeaker nonlinearity, and synchronized driving noise across held-out vehicles:

```bash
# Generate matched HDF5 RIR tensors strictly outside Git
python scripts/generate_sim2real_corpus.py --output-dir /path/outside/git/corpus \
    --generators shoebox_ism cpu_ga cabinrir_hybrid --variants-per-vehicle 2

# Run the offline/CPU AEC (ERLE, PESQ, SDR/SI-SDR) & Beamforming (SIR, SNR, WER) smoke harness
python scripts/run_sim2real_benchmark.py --manifest /path/outside/git/corpus/manifest.json \
    --output-md /path/outside/git/report.md --output-json /path/outside/git/report.json

# Train identical neural + adaptive AEC & 4-mic BF models on GPU and evaluate on real in-car benchmarks
python scripts/train_eval_sim2real_gpu.py \
    --manifest /path/outside/git/corpus/manifest.json \
    --librispeech-dir /path/outside/git/LibriSpeech/test-clean \
    --noise-dir /path/outside/git/noise \
    --mcvampire-zip /path/outside/git/In-Car_McVAMPIRE_V1_0.zip \
    --aec-challenge-dir /path/outside/git/aec_challenge \
    --aishell5-dir /path/outside/git/aishell5_dev \
    --output-dir /path/outside/git/eval_run \
    --device cuda --epochs 20 --train-samples 1200 --val-samples 160
```

The harness keeps core CabinRIR tests offline and CPU-only (`tests/test_mixtures.py`, `tests/test_speech_ml_metrics.py`, `tests/test_sim2real_pipeline.py`, `tests/test_sim2real_datasets.py`). Optional GPU neural models (`NeuralAECNet`, `NeuralMaskBeamformer`), wideband PESQ, and Whisper ASR scoring run in a separate speech-evaluation environment and write all artifacts strictly outside Git.

## Multi-vehicle GPU sim-to-real benchmarks (v0.4 → v1.0)

### Corpus, splits and verified channel audit

- **Synthetic multi-vehicle RIR corpus (60 matched 16 kHz HDF5 tensors)**: Three generators (`shoebox_ism`, `cpu_ga`, and `cabinrir_hybrid` v0.3 using 10 PPW Cartesian CUDA FDTD, 11-branch passive boundaries, 1500 Hz coherent crossover, `diffuse_tail=True`, and 0.12 s duration) rendered across four disjoint training vehicles (`hatchback`, `sedan`, `suv`, `pickup`) plus one held-out vehicle (`mpv_3row`) × 2 material variants sampled from `default_automotive_materials.json` / `automotive_material_bounds()` × 2 acoustic roles (`echo_speaker_to_mic`, `talker_to_mic`). `coupe` is excluded from 10 PPW Cartesian wave generation because its minimum microphone wall clearance (`34.8 mm`) falls below the `42.03 mm` stencil requirement.
- **Identical model training across RIR generators**: Disjoint speaker splits of LibriSpeech `test-clean` (24 train / 8 validation / 8 held-out test speakers; 300 train, 80 validation, 461 held-out test utterances), 80 public noise clips (`DNS-Challenge`, `MUSAN`), nonlinear loudspeaker playback (`sample_nonlinear_playback`), 1,200 training and 160 validation mixtures per generator, 20 epochs, seed 42, with per-clip / array-wide RMS gain normalization inside `NeuralAECNet` and 4-mic `NeuralMaskBeamformer` so differing RIR distance conventions (`1/r` vs. `1/(4πr)`) and hardware mic gains do not confound training. Best validation losses converged cleanly (`NeuralAECNet`: `0.5750` shoebox, `0.2309` cpu_ga, `0.4469` cabinrir_hybrid; `NeuralMaskBeamformer`: `0.5217` shoebox, `0.5940` cpu_ga, `0.5790` cabinrir_hybrid).
- **AISHELL-5 (OpenSLR 159) Dev channel and synchronization audit**: The 18-session Dev split (`001`–`018`, 4.81 h, 16 kHz / 16-bit PCM) provides 4 far-field microphones (`DX01C01.wav`–`DX04C01.wav`) and `DX01C01.TextGrid`. Six sessions (`004`, `007`, `008`, `009`, `012`, `018`) also include stereo playback reference channels (`DX05C01.wav`, `DX06C01.wav`) at low digital level (RMS `0.0008–0.0052`, peak `0.004–0.034`) matching `DX01` sample-for-sample. Cross-correlation verified causal `+7.2–9.4 ms` (`115–151` samples) echo delay with peak `r = 0.28–0.50` in 5 of 6 sessions (`004`, `007`, `008`, `012`, `018`), whereas session `009` had `r = 0.0116` and was excluded from AEC scoring. Close-talk headsets (`DA*`) exhibited large length mismatches relative to `DX01` (`−0.265 s` to `−805.4 s`) and are therefore not sample-synchronized near-end ground truth.

### 1. Real In-Car McVAMPIRE AEC

Mercedes V-Class measured RIRs (`LS5`/`LS6` and `S1`–`S4` → `M1`–`M4`) + real 50/100/130 km/h driving noise + nonlinear playback + held-out LibriSpeech speakers (32 single-talk and 32 double-talk mixtures). Paired ΔERLE vs. Shoebox reports median `[95% bootstrap CI]` and win count.

| Model | ERLE (dB) | ΔERLE vs Shoebox | Seg-ERLE (dB) | SDR (dB) | ΔSI-SDR (dB) | PESQ (WB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `unprocessed` | −0.184 | — | −2.337 | 5.607 | 0.000 | 1.334 |
| `nlms:shoebox_ism` | 2.885 | — | 2.274 | −0.451 | −10.860 | 1.110 |
| `neural:shoebox_ism` | 6.455 | — | 15.784 | −5.293 | 3.421 | 1.610 |
| `nlms:cpu_ga` | 3.308 | −0.158 [−0.277, −0.031] (9/32) | 2.095 | −0.445 | −10.556 | 1.111 |
| `neural:cpu_ga` | 6.463 | −1.159 [−1.773, −0.217] (9/32) | 13.986 | 10.009 | 3.781 | 1.587 |
| `nlms:cabinrir_hybrid` | 2.970 | −0.167 [−0.251, −0.049] (6/32) | 2.159 | −0.473 | −10.265 | 1.115 |
| `neural:cabinrir_hybrid` | 35.420 | +27.993 [+25.866, +29.411] (32/32) | 32.909 | −4.995 | 1.921 | 1.829 |

### 2. Real Recorded Hardware AEC (Microsoft AEC-Challenge)

Aligned real microphone/loopback pairs (`abnormal=False`, `residual ≤ 15 ms`): 40 single-talk real recordings plus 40 semi-synthetic 0 dB SER double-talk mixtures with held-out LibriSpeech speakers.

| Model | Real ERLE (dB) | ΔERLE vs Shoebox | Seg-ERLE (dB) | DT SDR (dB) | DT ΔSI-SDR (dB) | DT PESQ (WB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `unprocessed` | 0.000 | — | 0.000 | 0.000 | 0.000 | 1.156 |
| `nlms:shoebox_ism` | 2.639 | — | 3.835 | −3.803 | −10.066 | 1.067 |
| `neural:shoebox_ism` | 5.643 | — | 11.839 | −5.601 | 3.348 | 1.256 |
| `nlms:cpu_ga` | 3.049 | +0.033 [−0.025, +0.128] (25/40) | 3.863 | −3.650 | −9.704 | 1.063 |
| `neural:cpu_ga` | 11.175 | +3.887 [+0.866, +7.166] (30/40) | 17.722 | 4.853 | 4.107 | 1.289 |
| `nlms:cabinrir_hybrid` | 3.015 | +0.045 [+0.009, +0.134] (27/40) | 3.891 | −3.758 | −9.351 | 1.064 |
| `neural:cabinrir_hybrid` | 23.994 | +14.069 [+7.351, +18.957] (36/40) | 30.655 | −2.351 | −3.077 | 1.168 |

### 3. Real In-Car McVAMPIRE 4-Mic Beamforming

Four-microphone array (`M1`–`M4`) with a 0 dB SIR competing passenger, 5 dB SNR real driving noise (50/100/130 km/h), held-out LibriSpeech speakers (32 mixtures), and Whisper `base.en` English WER.

| Model | SIR (dB) | ΔSIR (dB) | Paired ΔSIR vs Shoebox | ΔSI-SDR (dB) | PESQ (WB) | WER |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `unprocessed_ch0` | −0.066 | 0.000 | — | 0.000 | 1.113 | 73.78% |
| `delay_sum_naive` | −2.503 | −0.751 | — | −4.141 | 1.112 | 72.35% |
| `neural_mvdr:shoebox_ism` | −0.062 | −0.602 | — | −0.739 | 1.163 | 72.49% |
| `neural_mvdr:cpu_ga` | −0.655 | −0.877 | +0.528 [−0.591, +1.666] (18/32) | −0.918 | 1.149 | 73.07% |
| `neural_mvdr:cabinrir_hybrid` | −0.636 | −1.072 | −0.825 [−1.559, +1.226] (14/32) | −1.053 | 1.239 | 78.51% |

### 4. Real Live In-Car AEC (AISHELL-5 Dev)

Live electric-hybrid vehicle recordings: 19 verified single-talk playback windows (`DX05`/`DX06` → `DX01`) across sessions `004`, `007`, `008`, `012`, and `018`.

| Model | Live Car ERLE (dB) | ΔERLE vs Shoebox | Seg-ERLE (dB) | Windows |
| --- | ---: | --- | ---: | ---: |
| `unprocessed` | 0.000 | — | 0.000 | 19 |
| `nlms:shoebox_ism` | 6.375 | — | 7.958 | 19 |
| `neural:shoebox_ism` | 6.413 | — | 7.950 | 19 |
| `nlms:cpu_ga` | 6.365 | −0.010 [−0.085, +0.061] (9/19) | 7.959 | 19 |
| `neural:cpu_ga` | 6.586 | −0.655 [−1.227, +0.720] (8/19) | 9.645 | 19 |
| `nlms:cabinrir_hybrid` | 6.414 | −0.003 [−0.037, +0.095] (9/19) | 7.932 | 19 |
| `neural:cabinrir_hybrid` | 17.966 | +9.690 [+8.394, +12.696] (19/19) | 23.408 | 19 |

### 5. Real Live In-Car 4-Mic Recordings (AISHELL-5 Dev)

Live electric-hybrid vehicle recordings: 48 utterances (705 Chinese reference characters) across 12 sessions, scored with Whisper `small` Chinese CER.

| Model | CER | S / D / I | Ref Chars | Utterances |
| --- | ---: | --- | ---: | ---: |
| `unprocessed_ch0` | 72.77% | 266/196/51 | 705 | 48 |
| `delay_sum_naive` | 57.30% | 254/110/40 | 705 | 48 |
| `neural_mvdr:shoebox_ism` | 75.60% | 291/208/34 | 705 | 48 |
| `neural_mvdr:cpu_ga` | 74.33% | 245/230/49 | 705 | 48 |
| `neural_mvdr:cabinrir_hybrid` | 68.65% | 257/199/28 | 705 | 48 |

### Honest analysis of sim-to-real transfer

- **Neural AEC echo suppression transfers strongly to held-out real vehicles and hardware**: Trained identically on four synthetic vehicle presets, `neural:cabinrir_hybrid` beat `neural:shoebox_ism` in single-talk ERLE on all three real benchmarks — `+27.99 dB` (`32/32`) on In-Car McVAMPIRE, `+14.07 dB` (`36/40`) on real Microsoft AEC-Challenge hardware pairs, and `+9.69 dB` (`19/19`) on live AISHELL-5 vehicle playback — and achieved the highest McVAMPIRE double-talk PESQ (`1.829`).
- **Double-talk preservation trade-off and NLMS parity**: `neural:cabinrir_hybrid` suppressed more aggressively during double talk than `neural:cpu_ga`, which achieved higher double-talk SDR (`+10.01 dB` on McVAMPIRE; `+4.85 dB` and `1.289` PESQ on AEC-Challenge). Adaptive NLMS priors alone remained essentially tied with Shoebox across all three real benchmarks, consistent with the earlier linear replay findings above.
- **Blind neural beamforming limitations**: On real live AISHELL-5 4-mic recordings, `neural_mvdr:cabinrir_hybrid` achieved the lowest CER among neural beamformers (`68.65%` vs. `75.60%` Shoebox, `74.33%` CPU GA, and `72.77%` unprocessed `ch0`) and the highest McVAMPIRE PESQ (`1.239`). However, without target-seat direction conditioning, blind mask-MVDR suffered target/interferer permutation ambiguity on 0 dB SIR McVAMPIRE mixtures (negative ΔSIR across all three neural models and `78.51%` WER for hybrid vs. `72.35%` for `delay_sum_naive`), and broadband `delay_sum_naive` (`57.30%` CER) still outperformed all English-trained blind neural beamformers on live AISHELL-5. Target-conditioned neural beamformers and double-talk-weighted AEC losses remain clear next steps.

## Scope and credits

The original paired benchmark covers a single measured vehicle, transfer-function steering and linear single-talk replay. The multi-vehicle GPU sim-to-real suite extends evaluation to held-out speakers, held-out real vehicles (Mercedes V-Class and live electric-hybrid vehicle), real hardware AEC recordings, wideband PESQ, SDR/SI-SDR, SIR, and Whisper WER/CER, while explicitly documenting double-talk and unconditioned-beamformer limitations.

Public datasets used (all kept outside Git):
- [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684) by Kaspar Müller and Tobias Wolff (Cerence GmbH, 2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [LibriTTS](https://www.openslr.org/60/) (Zen et al., 2019) / [LibriTTS-R](https://google.github.io/df-conformer/librittsr/#intermediate) (Koizumi et al., 2023) and [LibriSpeech](https://www.openslr.org/12/) (Panayotov et al., 2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Microsoft AEC-Challenge](https://github.com/microsoft/AEC-Challenge) and [DNS-Challenge](https://github.com/microsoft/DNS-Challenge) / [MUSAN](https://www.openslr.org/17/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [AISHELL-5](https://www.openslr.org/159/) (OpenSLR 159). Note: the distributed `Dev.tar.gz` archive does not include a LICENSE file; OpenSLR 159 lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) while the publisher portal (`opendata.aishelltech.com/aishell-5`) displays an academic-use notice.
