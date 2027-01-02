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
    --generators shoebox_ism cpu_ga --variants-per-vehicle 2

# Run the reproducible AEC (ERLE, PESQ, SDR/SI-SDR) & Beamforming (SIR, SNR, WER) harness
python scripts/run_sim2real_benchmark.py --manifest /path/outside/git/corpus/manifest.json \
    --output-md /path/outside/git/report.md --output-json /path/outside/git/report.json
```

The harness keeps core CabinRIR tests offline and CPU-only (`tests/test_mixtures.py`, `tests/test_speech_ml_metrics.py`, `tests/test_sim2real_pipeline.py`). Optional GPU neural models (`NeuralAECNet`, `NeuralMaskBeamformer`), wideband PESQ, and ASR WER scoring run in an isolated speech-evaluation environment and write all artifacts strictly outside Git.

## Scope and credits

The data cover a single measured vehicle, transfer-function steering and linear single-talk replay. Test recordings are held out. Speaker independence is unknown. Real microphone and playback synchronization, double talk, live AEC, word error rate and transfer to other vehicles or trained systems still need separate tests.

Derived from [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684) by Kaspar Müller and Tobias Wolff (Cerence GmbH, 2024), with translated coordinates and filtered impulse responses. Speech comes from [LibriTTS](https://www.openslr.org/60/) by Zen et al. (2019), resampled from the originals on the [LibriTTS-R comparison page](https://google.github.io/df-conformer/librittsr/#intermediate) by Koizumi et al. (2023). Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
