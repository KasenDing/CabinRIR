# Train on simulated paths and recognize digits through measured paths

Can a simulated cabin help a recognizer handle a new speaker over a measured vehicle path? In [this experiment](https://github.com/KasenDing/CabinRIR/issues/255) the third-order MPV got **four more decisions right than the shoebox out of 2400**. It helped three speakers and hurt three. The test uses only 300 original utterances, each replayed through eight measured responses. Keep both controls. There is little evidence here for preferring one cabin model.

## Run from a checkout

Use Python 3.12 from the repository root. Download the [vehicle archive](IN_CAR_MCVAMPIRE.md#download-and-inspect) once and keep both ZIPs under the ignored `data/` directory. The [benchmark](../../scripts/archive/benchmark_digits.py) runs offline. It checks both archives before rendering and prints Markdown. Use `--vehicle PATH` to select a different local copy of the same vehicle archive.

```bash
python -m pip install ".[geometry,solvers-cpu,calibration]"
python scripts/download_mcvampire.py
revision=d6938f9bf1545aa66d8489fc9f1385a7abd64282
mkdir -p data/fsdd
curl --fail --location "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/$revision" \
  --output "data/fsdd/$revision.zip"
python scripts/archive/benchmark_digits.py "data/fsdd/$revision.zip"
```

The Free Spoken Digit Dataset (FSDD) ZIP used here has 16,624,960 bytes and SHA-256 `0d768862a67744adaa5aa2dc5ca04520dde6e64d6f124eccec882ad739ae655f`. GitHub can repack generated archives. Report any mismatch with the revision, size and observed digest. Run the synthetic tests without either archive by installing the `dev` extra as well and running `python -m pytest tests/test_fsdd.py tests/test_digit_features.py tests/test_digit_benchmark.py`.

## Hold out a speaker and the measured paths

1. Read all 3000 full-length 8 kHz recordings of English digits. Follow the [official split](https://github.com/Jakobovski/free-spoken-digit-dataset/blob/d6938f9bf1545aa66d8489fc9f1385a7abd64282/README.md#usage) by repetition index. Also leave out one speaker per fold. Fit on repetitions 5–49 of the other five speakers (2250 clips). Score only repetitions 0–4 of the held speaker (50 clips). All replays of a clip stay together.
2. Use the [seated MPV placement](EARLY_WINDOWS.md#placement-assumptions) with M1 at 1.27 m and sound speed 343 m/s. These are simulation assumptions. Use the same eight forward mouth positions and centerline microphone M13 throughout. Every seat has a direct path in the model. The geometry uses the published relative layout. Measured impulse weights enter only the test replays.
3. Train five separate classifiers per fold. Dry uses one filtered copy per clip. Each other condition uses all eight seats (18,000 examples). Free uses direct sound. Box adds pyroomacoustics images through order two with 0.56 specular energy retained per bounce. MPV 2 and MPV 3 use the same omnidirectional paths through [two or three reflections](../specs/early_reflections.md#include-third-order-reflections) with illustrative materials. The test for all five uses the eight 85 ms measured responses, with no added noise.
4. Resample speech to 16 kHz and [convert the measured FIR weights](ECHO_REPLAY.md#verify-digital-transfer-gain) from 24 kHz. Give every path the same 400–6000 Hz band filter and 15 ms latency. Right-pad shorter responses to 1840 samples and convolve the full clip, retaining propagation delay and tail. The original speech bandwidth remains limited by the 8 kHz recording.
5. Compute [log mel features](../../scripts/_digit_features.py) with a periodic 20 ms Hann window, 10 ms hop and 512-point FFT. Zero-pad the last frame. Sum power in 24 triangular bands with mel-spaced edges from 400 to 3500 Hz. Divide by the replay peak band power, floor at 10⁻⁸ and take natural logs. Average within eight consecutive nearly equal groups of frames, then subtract the mean of the resulting 192 values. This removes overall gain.
6. Within each fold and condition, standardize each feature by its training mean and population standard deviation (use one below 10⁻¹²). Fit one-hot digit targets by minimizing mean squared vector error plus 0.1 times the sum of squared weights, with no intercept. Choose the highest scoring digit. Keep settings fixed across all folds and conditions.

## Paired results

A gain means Box was wrong and the candidate correct on the same speaker, digit, repetition and seat. A loss means the reverse. These counts give the net change when subtracted.

| Training | Correct | Accuracy | Gains vs Box | Losses vs Box |
| --- | ---: | ---: | ---: | ---: |
| Dry | 1490/2400 | 62.08% | 64 | 131 |
| Free | 1499/2400 | 62.46% | 66 | 124 |
| Box | 1557/2400 | 64.88% | 0 | 0 |
| MPV 2 | 1547/2400 | 64.46% | 127 | 137 |
| MPV 3 | 1561/2400 | 65.04% | 121 | 117 |

Correct decisions per held speaker out of 400.

| Speaker | Dry | Free | Box | MPV 2 | MPV 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| george | 252 | 253 | 265 | 275 | 276 |
| jackson | 330 | 333 | 336 | 331 | 335 |
| lucas | 96 | 100 | 110 | 131 | 127 |
| nicolas | 210 | 210 | 220 | 220 | 222 |
| theo | 317 | 320 | 334 | 325 | 325 |
| yweweler | 285 | 283 | 292 | 265 | 276 |

MPV 3 changes the correct counts by +11, −1, +17, +2, −9 and −16 in table order. Omitting one speaker's test results at a time without refitting gives differences from −13 to +20 out of 2000. The folds share training speakers. Replays share recordings and paths. The 2400 decisions cannot be treated as independent trials.

The six speakers are all listed as male in the dataset metadata. The word boundaries are known and every clip contains an eligible digit. The experiment covers one microphone, one measured vehicle and a known relative layout. It cannot establish continuous keyword detection, rejection of other speech, live in-car accuracy or transfer to a new vehicle. For a separate test of spatial agreement, see the [full measured array](EARLY_WINDOWS.md#relative-microphone-response).

Reference run with Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, pyroomacoustics 0.11.1, CadQuery 2.8.0 and trimesh 4.12.2.

## Data credits

- Jakobovski and contributors, [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/releases/tag/v1.0.10) (2020), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) per the [pinned README](https://github.com/Jakobovski/free-spoken-digit-dataset/blob/d6938f9bf1545aa66d8489fc9f1385a7abd64282/README.md#license). Resampled, filtered and convolved locally. Observe attribution and ShareAlike terms when distributing adapted recordings.
- Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), Zenodo (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Translated the layout and resampled and filtered the forward mouth responses.

Only aggregate results are published here. Keep recordings, rendered speech, features and weights outside Git.
