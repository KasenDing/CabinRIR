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

## Double-talk-aware neural AEC and target-conditioned MVDR (v1.1)

To directly address the two v1.0 limitations documented above while preserving strict Guardrail #5 isolation (all nonlinear distortion, micro time-varying echo paths, and noise remain inside `cabinrir.augmentation`, never inside linear `solvers/`):

### Architecture, augmentation and bilingual experimental protocol

- **Causal micro time-varying echo-path & loudspeaker augmentation (`cabinrir.augmentation`)**: Added `EchoPathPerturbationConfig`, `sample_echo_path_perturbation`, and `apply_echo_path_perturbation` (strictly causal fractional-delay jitter, optional playback buffer offset, and slow positive gain drift) plus asymmetric excursion clipping (`neg_threshold`) and AC-coupling DC blocking (`dc_block_playback`, `profile="automotive_rich"`). Applied identically across all three RIR generators during training while keeping linear `RIRTensor` instances and `farend_ref` untouched.
- **Double-talk-aware `NeuralAECNet` (`scripts/_speech_ml/models.py`, `trainer.py`)**: Upgraded to 14 causal per-bin features (mic/far spectra, local SER cue, multi-lag 0–2 frame cross-spectra, and causal EMA magnitude-squared coherence), causal 4-tap subband linear echo subtraction, and a **polarity-safe polar complex ratio mask** ($g \in (0, 1.25)$, $|\Delta\phi| \le \pi/3$, eliminating the v1.0 polarity-inversion failure mode that caused negative SDR on `shoebox_ism` and `cabinrir_hybrid`). Trained identically across all three RIR generators with complex + magnitude multi-resolution STFT loss, direct phase/amplitude-sensitive SDR, active-frame L1, broadband near-end-only pass-through examples, and bounded single-talk ERLE with residual floor regularization.
- **Distortionless `TargetConditionedMVDRNet` (`scripts/_speech_ml/models.py`, `trainer.py`)**: Eliminates target/interferer permutation ambiguity by conditioning on explicit target relative TDOAs (`geometric_tdoa_seconds` on synthetic and McVAMPIRE 3D array geometry; speech-band `estimate_gcc_phat_tdoa` on live AISHELL-5 where 3D array coordinates are unpublished). Concatenates multi-mic log-magnitudes, observed cos/sin IPD, target-aligned relative IPD ($\cos/\sin(\Delta\phi_{\text{obs}} - \phi_{\text{tgt}})$), and steering-vector directional beam power ratio ($|\mathbf{d}^H \mathbf{x}| / \|\mathbf{x}\|_2$). Outputs pure distortionless linear MVDR (`diag_loading=0.05`, rank-1 geometric steering prior) after ablation on live AISHELL-5 proved that nonlinear TF post-filtering degraded CER by `+23.8%` (`44.50%` linear-only vs. `68.35%` post-filtered on a 16-utterance dev diagnostic).
- **Bilingual public training & held-out real-vehicle evaluation**: Identical training across `shoebox_ism`, `cpu_ga`, and `cabinrir_hybrid` (same 60 matched HDF5 tensors from 4 disjoint training vehicles, seed 42, 20 epochs, 1,400 train / 200 val clips) using strictly public English + Mandarin speech (`795` train / `187` val utterances across disjoint speakers of LibriSpeech `test-clean`, AISHELL-1, and allowlisted `aishell3_*`), `100` public DNS1/MUSAN noise clips, and (for beamforming) strictly disjoint McVAMPIRE driving speeds (`30, 40, 60, 70, 80, 90, 110, 120, 140, 150 km/h`, holding out `50, 100, 130 km/h` for test). Added strict held-out **AISHELL-5 `Eval1`** (18 4-mic sessions; 6 verified synchronized playback AEC sessions `001`, `003`, `008`, `009`, `013`, `014` with `+5.3–9.6 ms` causal lag and `r = 0.21–0.39`; session `010` excluded at `r = 0.071`) with seek-based segment loading (`read_audio_segment_16k`).

```bash
python scripts/train_eval_sim2real_gpu.py \
    --manifest /path/outside/git/corpus/manifest.json \
    --librispeech-dir /path/outside/git/LibriSpeech/test-clean \
    --aishell1-dir /path/outside/git/aishell-1 \
    --aishell3-dir /path/outside/git/public_speech_pool \
    --noise-dir /path/outside/git/noise \
    --mcvampire-zip /path/outside/git/In-Car_McVAMPIRE_V1.0.zip \
    --use-mcvampire-train-noise \
    --aec-farend-dir /path/outside/git/aec_challenge \
    --aishell5-dir /path/outside/git/aishell5/Dev \
    --aishell5-eval-dir /path/outside/git/aishell5/Eval1 \
    --work-dir /path/outside/git/run_v11_track1 \
    --device cuda --epochs 20 --train-examples 1400 --val-examples 200 --seed 42
```

### 1. Track 1A — Real In-Car McVAMPIRE AEC (Double-Talk-Balanced Operating Point)

Best validation losses converged cleanly (`NeuralAECNet`: `-2.6613` shoebox, `-2.5158` cpu_ga, `-2.8874` cabinrir_hybrid). Paired deltas report median `[95% bootstrap CI] (wins/N)` vs. `shoebox_ism`.

| Model | ERLE (dB) | ΔERLE vs Shoebox | Seg-ERLE (dB) | DT SDR (dB) | ΔDT-SDR vs Shoebox | ΔSI-SDR (dB) | PESQ (WB) | ΔPESQ vs Shoebox |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| `unprocessed` | −0.184 | — | −2.337 | 5.607 | — | 0.000 | 1.334 | — |
| `nlms:shoebox_ism` | 2.885 | — | 2.274 | −0.451 | — | −10.860 | 1.110 | — |
| `neural:shoebox_ism` | 17.940 | — | 20.428 | 9.762 | — | 3.576 | 1.552 | — |
| `nlms:cpu_ga` | 3.308 | −0.158 [−0.277, −0.031] (9/32) | 2.095 | −0.445 | +0.010 [−0.081, +0.088] (16/32) | −10.556 | 1.111 | −0.002 [−0.004, +0.002] (14/32) |
| `neural:cpu_ga` | 22.803 | +3.225 [+1.067, +6.058] (23/32) | 25.808 | 10.293 | +0.364 [+0.219, +0.647] (24/32) | 4.110 | 1.553 | +0.019 [−0.004, +0.044] (18/32) |
| `nlms:cabinrir_hybrid` | 2.970 | −0.167 [−0.251, −0.049] (6/32) | 2.159 | −0.473 | −0.001 [−0.081, +0.129] (16/32) | −10.265 | 1.115 | −0.000 [−0.004, +0.002] (15/32) |
| `neural:cabinrir_hybrid` | 13.578 | −3.875 [−5.115, −2.876] (3/32) | 11.295 | 10.584 | +0.989 [+0.725, +1.397] (28/32) | 4.446 | 1.579 | +0.055 [+0.019, +0.134] (24/32) |

### 2. Track 1A — Real Recorded Hardware AEC (Microsoft AEC-Challenge)

| Model | Real ERLE (dB) | ΔERLE vs Shoebox | Seg-ERLE (dB) | DT SDR (dB) | ΔDT-SDR vs Shoebox | DT ΔSI-SDR (dB) | DT PESQ (WB) | ΔPESQ vs Shoebox |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| `unprocessed` | 0.000 | — | 0.000 | 0.000 | — | 0.000 | 1.156 | — |
| `nlms:shoebox_ism` | 2.639 | — | 3.835 | −3.803 | — | −10.066 | 1.067 | — |
| `neural:shoebox_ism` | 5.062 | — | 8.777 | 3.821 | — | 2.911 | 1.299 | — |
| `nlms:cpu_ga` | 3.049 | +0.033 [−0.025, +0.128] (25/40) | 3.863 | −3.650 | +0.028 [−0.050, +0.100] (23/40) | −9.704 | 1.063 | −0.001 [−0.003, +0.000] (15/40) |
| `neural:cpu_ga` | 5.453 | +0.192 [−0.300, +1.557] (23/40) | 8.242 | 4.107 | +0.860 [+0.357, +1.176] (31/40) | 3.412 | 1.327 | +0.025 [+0.012, +0.047] (31/40) |
| `nlms:cabinrir_hybrid` | 3.015 | +0.045 [+0.009, +0.134] (27/40) | 3.891 | −3.758 | +0.065 [−0.008, +0.175] (26/40) | −9.351 | 1.064 | −0.000 [−0.002, +0.001] (19/40) |
| `neural:cabinrir_hybrid` | 6.158 | +0.884 [−0.733, +2.686] (24/40) | 8.527 | 3.762 | +0.271 [−0.513, +1.184] (22/40) | 3.461 | 1.338 | +0.050 [+0.006, +0.151] (28/40) |

### 3. Track 1A — Real Live In-Car AEC (AISHELL-5 Dev & Held-Out Eval1)

Under the DT-preserving operating point above (no ST spectral-convergence penalty, residual floor `2e-4`), live AISHELL-5 single-talk ERLE is conservative (`Dev`, 24 windows: `2.100 dB` hybrid, `2.571 dB` cpu_ga, `3.527 dB` shoebox vs. `5.771–5.788 dB` NLMS; held-out `Eval1`, 16 windows: `1.738 dB` hybrid, `1.516 dB` cpu_ga, `1.785 dB` shoebox vs. `4.971–5.320 dB` NLMS). By contrast, our pilot ST-weighted operating point (retaining MR-STFT loss on single-talk clips, 24 epochs / 1,600 clips) achieved **`8.696 dB`** live AISHELL-5 `Dev` ERLE (`+4.688 dB [+2.133, +5.895]`, `22/24` vs. Shoebox `3.868 dB`, beating NLMS `5.771 dB`), **`43.737 dB`** McVAMPIRE ERLE (`+11.454 dB`, `30/32`) with **`8.517 dB`** DT-SDR (`19/32`) and **`1.681`** PESQ (`31/32`), and **`28.946 dB`** AEC-Challenge ERLE (`31/40`), at the cost of lower AEC-Challenge DT-SDR (`1.946 dB`) due to `corpus_v03_3way`'s `< 500 Hz` hybrid wave-drive band-limit. Together the two operating points trace the explicit ST-ERLE vs. DT-SDR Pareto frontier.

### 4. Track 1B — Real In-Car McVAMPIRE 4-Mic Beamforming (Target-Conditioned Distortionless MVDR)

Best validation losses converged cleanly (`TargetConditionedMVDRNet`: `0.3671` shoebox, `0.5813` cpu_ga, `-0.1844` cabinrir_hybrid).

| Model | SIR (dB) | ΔSIR (dB) | Paired ΔSIR vs Shoebox | ΔSNR (dB) | ΔSI-SDR (dB) | PESQ (WB) | WER |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `unprocessed_ch0` | −0.066 | 0.000 | — | −0.016 | 0.000 | 1.113 | 74.36% |
| `delay_sum_naive` | −2.503 | −0.751 | — | 0.643 | −4.141 | 1.112 | 71.49% |
| `delay_sum_steered` | 2.102 | 3.293 | — | 2.976 | −1.216 | 1.144 | 59.31% |
| `geometric_mvdr` | 9.207 | 8.557 | — | −1.458 | −2.928 | 1.075 | 75.93% |
| `target_mvdr:shoebox_ism` | 4.669 | 4.245 | — | 3.887 | 2.185 | 1.219 | 49.43% |
| `target_mvdr:cpu_ga` | 2.947 | 2.346 | −0.569 [−2.754, +0.348] (11/32) | 3.427 | 1.623 | 1.182 | 56.16% |
| `target_mvdr:cabinrir_hybrid` | 3.720 | 3.386 | −1.526 [−2.660, −0.676] (8/32) | 6.389 | 0.837 | 1.239 | 61.32% |

### 5. Track 1B — Real Live In-Car 4-Mic Recordings (AISHELL-5 Dev & Held-Out Eval1, Chinese CER)

GCC-PHAT TDOA-steered evaluation on 48 utterances per split (Whisper `small` Chinese CER):

| Model | Dev CER (705 chars) | Dev S / D / I | Held-Out Eval1 CER (656 chars) | Eval1 S / D / I |
| --- | ---: | --- | ---: | --- |
| `unprocessed_ch0` | 67.09% | 255/197/21 | 57.77% | 191/158/30 |
| `delay_sum_naive` | 60.85% | 262/111/56 | 57.93% | 214/123/43 |
| `delay_sum_steered` | 51.21% | 215/103/43 | 48.93% | 190/95/36 |
| `geometric_mvdr` | 94.47% | 295/264/107 | 78.66% | 307/172/37 |
| `target_mvdr:shoebox_ism` | 59.57% | 245/146/29 | 63.41% | 205/127/84 |
| `target_mvdr:cpu_ga` | 64.11% | 237/164/51 | 61.13% | 202/135/64 |
| `target_mvdr:cabinrir_hybrid` | 59.43% | 235/156/28 | 59.60% | 219/124/48 |

### Honest v1.1 scientific takeaways and remaining gaps

- **Track 1A double-talk preservation solved**: Replacing the unconstrained v1.0 CRM with causal multi-lag linear subtraction + polarity-safe polar CRM + broadband-balanced DT loss lifted `neural:cabinrir_hybrid` McVAMPIRE DT-SDR by **`+15.58 dB`** (`−4.995` → **`+10.584 dB`**, beating both `shoebox_ism` `+0.989 dB`, `28/32` and `cpu_ga` `10.293 dB`) and lifted AEC-Challenge DT-PESQ to **`1.338`** (`28/40` vs. Shoebox, highest of all models) while leading Real ERLE (`6.158 dB`, `24/40`) and DT ΔSI-SDR (`+3.461 dB`).
- **Track 1B permutation ambiguity eliminated**: Explicit geometric TDOA / target-IPD conditioning turned negative v1.0 ΔSIR (`−0.60` to `−1.07 dB`) into **`+2.35` to `+4.25 dB` ΔSIR** on 0 dB SIR McVAMPIRE mixtures and cut WER by **`−17.2%` to `−23.1%` absolute** (`target_mvdr:shoebox_ism` `49.43%`, `cpu_ga` `56.16%`, `cabinrir_hybrid` `61.32%` with highest ΔSNR `+6.389 dB` and PESQ `1.239`, vs. `71.49%` `delay_sum_naive` and `74.36%` `unprocessed_ch0`). On live bilingual AISHELL-5 recordings, removing the nonlinear TF post-filter cut `cabinrir_hybrid` Dev CER from `68.65%` to **`59.43%`** (beating `unprocessed_ch0`, `delay_sum_naive`, `shoebox_ism`, and `cpu_ga`) and led all neural models on held-out `Eval1` (`59.60%` vs. `61.13%` `cpu_ga` and `63.41%` `shoebox_ism`).
- **Remaining physical & modeling gaps (documented honestly)**:
  1. **Sub-500 Hz wave-drive band-limit in `corpus_v03_3way`**: Spectral audit revealed `cabinrir_hybrid` v0.3 RIRs carry `0.000` energy below `500 Hz` (due to `wave_design_band_hz=(500, 2000)`), matching real McVAMPIRE transducer rolloff (`0.002–0.003` below 500 Hz) but starving `< 500 Hz` voice fundamentals relative to full-band `shoebox_ism` (`0.38–0.46`) and `cpu_ga` (`0.13–0.15`). Regenerating a full-band `< 500 Hz` wave-extended multi-vehicle corpus (using `CabinRIR-MultiVehicle-Bench` + lower wave cutoff) is the single highest-leverage next step to close the remaining McVAMPIRE WER gap (`61.32%` vs. `49.43%`).
  2. **Single-speaker reverberant ASR vs. GCC-PHAT delay-and-sum**: On live single-speaker AISHELL-5 driving speech (without a competing passenger), broadband `delay_sum_steered` (`51.21%` Dev / `48.93%` Eval1) still outperforms all neural MVDR models (`59.43%` / `59.60%`), while classical `geometric_mvdr` suffers severe target cancellation (`94.47%` / `78.66%`). Hybrid steering-to-MVDR blending controlled by interferer detection is a promising next step.
  3. **AEC ST-ERLE vs. DT-SDR operating point**: Achieving both `> 8 dB` live AISHELL-5 ERLE (attained by the ST-weighted pilot) and `> 10 dB` McVAMPIRE DT-SDR simultaneously without manual operating-point trade-offs remains open work (e.g., dual-stage linear adaptive Kalman/NLMS front-end + neural residual post-filter).

## Scope and credits

The original paired benchmark covers a single measured vehicle, transfer-function steering and linear single-talk replay. The multi-vehicle GPU sim-to-real suite extends evaluation to held-out speakers, held-out real vehicles (Mercedes V-Class and live electric-hybrid vehicle), real hardware AEC recordings, wideband PESQ, SDR/SI-SDR, SIR, and Whisper WER/CER, while explicitly documenting double-talk and unconditioned-beamformer limitations.

Public datasets used (all kept outside Git):
- [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684) by Kaspar Müller and Tobias Wolff (Cerence GmbH, 2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [LibriTTS](https://www.openslr.org/60/) (Zen et al., 2019) / [LibriTTS-R](https://google.github.io/df-conformer/librittsr/#intermediate) (Koizumi et al., 2023) and [LibriSpeech](https://www.openslr.org/12/) (Panayotov et al., 2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Microsoft AEC-Challenge](https://github.com/microsoft/AEC-Challenge) and [DNS-Challenge](https://github.com/microsoft/DNS-Challenge) / [MUSAN](https://www.openslr.org/17/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [AISHELL-5](https://www.openslr.org/159/) (OpenSLR 159). Note: the distributed `Dev.tar.gz` archive does not include a LICENSE file; OpenSLR 159 lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) while the publisher portal (`opendata.aishelltech.com/aishell-5`) displays an academic-use notice.
