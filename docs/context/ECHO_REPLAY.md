# Does a simulated delay profile help echo cancellation?

In the first experiment the canceller learns from 250 ms of far-end speech played through a measured loudspeaker response. The simulation tells it which filter taps to update more quickly. We freeze the coefficients and replay a second utterance through the same channel. **The shoebox gave the largest median echo reduction in both splits.** The seated MPV beat it on 10 of 28 paths in one split and 5 of 28 in the other.

## Run the comparison

From a checkout, follow the [opt-in McVAMPIRE instructions](IN_CAR_MCVAMPIRE.md#download-and-inspect). Save the two official [LJ Speech examples](https://keithito.com/LJ-Speech-Dataset/) in a new directory. These commands use Python 3.12 and a POSIX shell.

```bash
python -m pip install -e ".[geometry,solvers-cpu,calibration]"
mkdir -p data/lj-speech
for id in LJ037-0171 LJ025-0076; do
  curl -fSL --max-filesize 1048576 "https://keithito.com/LJ-Speech-Dataset/$id.wav" \
    -o "data/lj-speech/$id.wav"
done
python scripts/archive/compare_echo.py
```

The [comparison](../../scripts/archive/compare_echo.py) runs offline. It accepts a local ZIP as a positional argument and a different directory via `--speech-dir`. It checks the [archive checksum](IN_CAR_MCVAMPIRE.md#download-and-inspect) and these SHA-256 values before processing. The recordings stay outside Git and CI.

| Speech file | SHA-256 |
| --- | --- |
| LJ037-0171.wav | `d4c1fdbe920c2efeb525dcc067ed01c7feaa07ded719a98bd7e62a8f277cd0cd` |
| LJ025-0076.wav | `b31133c05e9667a27db5be539ca089aa99e95ca7bef52040c902ff781680873a` |

## Measured paths and controls

Use the [nominal translation](EARLY_WINDOWS.md#placement-assumptions) of (0.635, −0.420, 1.270) m. Only LS5 and LS6 lie inside the seated MPV air volume. LS1 and LS2 fall outside the air near the dashboard. [LS3 and LS4](VEHICLE_CHECKS.md#check-point-spans-before-registration) exceed the cabin width. Keep all supplied coordinates. Test LS5 at (2.445, −0.700, 0.450) m and LS6 at (2.445, +0.700, 0.450) m separately against microphones 1–14 in file order. Their location inside a synthetic cabin cannot verify the real mounting or directivity.

For each path, use the complete 85 ms measured impulse response as the echo path. [Convert the impulse weights](#verify-digital-transfer-gain) from 24 to 16 kHz and convolve with the [early band filter](../../src/cabinrir/rendering/_early_signal.py) to match the simulated 400–6000 Hz passband and 15 ms filter delay. Keep all 1840 samples including the filter tail. Convert mono speech from PCM16 by dividing by 32768 and resample from 22,050 to 16,000 Hz. Both conversions use SciPy's polyphase resampler. Apply no level fitting or timing alignment.

Each method starts with zero coefficients. Only the tap weights differ.

- **Uniform** uses the same step size at every tap.
- **Free** uses unobstructed propagation. **Box** adds six first-order and 18 second-order images from [pyroomacoustics](BEAMFORMING.md#fixed-geometry-and-steering). [Both sets of impulses](../../scripts/_shoebox.py) use the MPV's 16 kHz path synthesis and 15 ms filter delay.
- **MPV** includes visible paths through two specular reflections with the [illustrative materials](../../configs/materials/illustrative_cabin.json) and seats without occupants. Four predictions contain no visible paths through this order. Use uniform weights for LS5/M3, LS5/M4, LS6/M1 and LS6/M2. Keep their measured echoes in all scores.

All simulations run forward with omnidirectional points at 343 m/s. Pad each 80 ms simulation with zeros to the measured filter length *L*. Square the taps and smooth with a unit-sum Gaussian of standard deviation 16 samples (1 ms), truncated at four standard deviations with zero extension. Normalize this smoothed energy to sum to one, giving *p*. The diagonal weights *d* = 0.5 + 0.5 *L p* have mean one. Both the 50% uniform component and the 1 ms smoothing are fixed experimental choices.

## Verify digital transfer gain

Run `python scripts/archive/check_measured_taps.py` with the calibration extra and the same verified archive. Supply the ZIP as the optional first argument. The [check](../../scripts/archive/check_measured_taps.py) uses all 28 LS5 and LS6 paths before the band filter.

A discrete impulse response represents weights in a convolution sum. Its transfer at DC is the **sum** of its samples. An audio resampler keeps a constant waveform at the same level, so its sum changes with the number of samples. Multiply the converted FIR weights by 24,000 divided by the output rate to account for this change in sampling interval. Leave speech and driving noise at their ordinary resampled amplitudes.

Zero-pad each 85 ms record to 100 ms at its own rate. Compare the complex transfer at 400, 410, …, 6000 Hz to the original 24 kHz result. The two level columns give the median across paths of 20 log₁₀ of the converted-to-original spectral norm ratio. The last two columns identify the largest ℓ₂ norm of the complex difference relative to the original after correction. Keep the original time origin and gain.

| Output | Audio conversion | FIR conversion | Worst relative error | Path |
| ---: | ---: | ---: | ---: | --- |
| 16 kHz | −3.516937 dB | +0.004888 dB | 0.00108491 | LS6/M9 |
| 48 kHz | +6.026493 dB | +0.005894 dB | 0.00090256 | LS6/M10 |

The remaining differences include finite resampling filter and endpoint effects. A common level change cancels from the noiseless linear echo reduction and [early energy ratios](EARLY_WINDOWS.md), but changes the level of a replay mixed with other signals. The correction preserves digital gain within the errors above. Absolute acoustic calibration still needs a transducer reference.

## Adapt once and test from rest

[Normalized LMS](../../scripts/_echo_filter.py) updates one filter per path. At each pilot sample (4000 by default or 16,000 in the [longer experiment](#extend-adaptation-to-one-second)), *u* contains the current playback sample followed by its *L* − 1 predecessors, initially zero. The target *y* is the current measured-path convolution. The product ⊙ acts elementwise.

```text
e = y − wᵀu
v = d ⊙ u
w ← w + 0.5 e v / (10⁻⁸ + uᵀv)
```

Discard the pilot history and freeze *w*. For the entire other utterance *x* and measured filter *h*, compute echo return loss enhancement (ERLE) including the final convolution tail. Here ∗ denotes linear convolution. Higher is better. Negative ERLE means cancellation increased energy.

```text
ERLE = 10 log₁₀ (‖x ∗ h‖² / ‖x ∗ (h − w)‖²) dB
```

## Results

Each row gives the median ERLE and count of negative scores across 28 paths. Subtract Box on each path before taking the median change. A win requires a change above 10⁻¹⁰ dB. The command also prints the best and worst changes and their path labels.

| Pilot → test | Prior | ERLE (dB) | Negative | Paired vs Box (dB) | Wins |
| --- | --- | ---: | ---: | ---: | ---: |
| LJ037 → LJ025 | Uniform | 0.408 | 0 | −1.763 | 0 |
| | Free | 1.659 | 0 | −0.493 | 0 |
| | Box | 2.171 | 0 | — | — |
| | MPV | 2.102 | 0 | −0.049 | 10 |
| LJ025 → LJ037 | Uniform | 1.209 | 0 | −0.245 | 10 |
| | Free | 0.035 | 14 | −1.729 | 1 |
| | Box | 1.456 | 4 | — | — |
| | MPV | 1.211 | 8 | −0.650 | 5 |

With the LJ037 pilot, the largest MPV loss against Box was 1.887 dB on LS5/M3, a uniform fallback. With the LJ025 pilot, it was 2.570 dB on LS6/M13, a modeled path. Keeping a control with no simulated delays exposes how a poor prior can hurt a short adaptation interval.

The two clips share one reader. Both splits reuse the same 28 measured responses and assume a common digital clock. This checks a fixed linear system with far-end speech only. It leaves live recordings, near-end speech, clock drift, [playback distortion](../specs/playback.md), [driving noise](../specs/noise.md) and hybrid propagation for separate tests. The scores cannot establish generalization to new speakers or vehicles.

## Compare hybrid priors on a shared clock

After the [speech and archive checks](#run-the-comparison), prepare the [pinned CPU environment](../specs/pffdtd_scene.md#run-the-cpu-reference). Use a trusted checkout and interpreter. From the repository root in the CabinRIR environment, run each grid separately.

```sh
export CABINRIR_PFFDTD_TRIAL="$trial"
python scripts/archive/compare_echo.py --hybrid-ppw 10
python scripts/archive/compare_echo.py --hybrid-ppw 12
```

The first four microphone points at the nominal height lie 5.61 mm from the nearest modeled surface. Use the [steering experiment's translation](BEAMFORMING.md#wave-and-early-steering-through-the-crossover) of (0.635, −0.420, 1.210) m for every source and receiver. This puts LS5 at (2.445, −0.700, 0.390) m and LS6 at (2.445, +0.700, 0.390) m. Each is 100 mm from the nearest surface. The minimum microphone clearance is 52.89 mm, enough for the two Cartesian grids. This is a synthetic placement in the seated MPV. No measured delays or levels enter the priors.

Recompute Free, Box and MPV at this placement and 343.2 m/s. The [experimental hybrid](../specs/crossover.md#render-an-experimental-hybrid-array) excites each loudspeaker once. Check its positions and counts through two specular reflections against MPV before weighting taps. Apply the same normalized energy rule to each simulated response. A path missing all specular contributions can still receive wave pressure.

The hybrid record includes 23 ms of filter delay. Prepend 128 zeros (8 ms) to the measured plant and each 15 ms control. Retain every hybrid sample. Use the resulting plant length of 1968 for **all** adaptive filters, including Uniform. Keep the same two 250 ms pilots and test once from rest in each direction. Compare methods within this experiment. The placement, sound speed, filter length and time available after onset differ from the default run.

Both grids used all 28 paths. Every MPV prior had nonzero modeled pressure. The controls agreed at the precision shown across the two runs. Each row gives median ERLE, number of negative scores and the paired change from Box. The last two columns compare only the hybrid rows to the early MPV control. Compute each difference on the same path before taking its median.

| Pilot → test | Prior | ERLE (dB) | Negative | Δ Box (dB) | Wins | Δ MPV (dB) | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ037 → LJ025 | Uniform | 0.237 | 0 | −1.302 | 0/28 | — | — |
|  | Free | 1.263 | 0 | −0.245 | 5/28 | — | — |
|  | Box | 1.586 | 0 | — | — | — | — |
|  | MPV | 1.413 | 2 | −0.047 | 9/28 | — | — |
|  | Hybrid 10 | 1.381 | 0 | −0.043 | 9/28 | −0.004 | 12/28 |
|  | Hybrid 12 | 1.376 | 0 | −0.042 | 9/28 | −0.003 | 11/28 |
| LJ025 → LJ037 | Uniform | 1.049 | 0 | −0.140 | 11/28 | — | — |
|  | Free | 0.091 | 12 | −1.611 | 3/28 | — | — |
|  | Box | 1.120 | 4 | — | — | — | — |
|  | MPV | 0.419 | 12 | −0.735 | 8/28 | — | — |
|  | Hybrid 10 | 1.359 | 4 | +0.049 | 15/28 | +0.264 | 22/28 |
|  | Hybrid 12 | 1.343 | 3 | +0.125 | 17/28 | +0.211 | 22/28 |

With LJ037 as the pilot, Hybrid beat Box on 9 of 28 paths at either resolution. Its worst loss against Box occurred on LS5/M3 (−0.449 and −0.485 dB at 10 and 12 PPW). With LJ025 as the pilot, Hybrid beat MPV on 22 of 28 paths on both grids. Against Box the gains were uneven. At 12 PPW the change ranged from −2.698 dB on LS5/M6 to +2.007 dB on LS6/M2. At 10 PPW the same paths gave the extremes of −2.704 and +1.927 dB.

The sign of the median change against Box depends on which clip supplied the pilot and which supplied the test. It stays the same across grids for each split. These two clips from one reader and the same 28 measured paths give no consistent advantage over Box. Keep both controls. The [fixed-test comparison](#hold-the-test-utterances-fixed) separates changes of pilot and test utterance. This experiment measures a linear single-talk replay. It leaves microphone synchronization, double talk and real-time device behavior untested.

## Hold the test utterances fixed

Swapping the two LJ Speech clips changes the pilot and the test simultaneously. To separate their effects, choose five original LibriTTS clips from the [LibriTTS-R comparison](https://google.github.io/df-conformer/librittsr/#intermediate) in their published order. Use the original speech column. Keep all five outside Git and CI. With the dependencies and measured archive [above](#run-the-comparison), this comparison needs no LJ Speech files.

```sh
mkdir -p data/libritts
for i in 1 2 3 4 5; do
  file="gt${i}_orig.wav"
  curl -fSL --max-filesize 1048576 "https://google.github.io/df-conformer/librittsr/data/$file" \
    -o "data/libritts/$file"
done
# Use the nominal placement and early controls without a wave engine.
python scripts/archive/compare_echo.py --libritts-dir data/libritts
# For the table below, use the shifted placement and the isolated CPU trial.
export CABINRIR_PFFDTD_TRIAL="$trial"
python scripts/archive/compare_echo.py --libritts-dir data/libritts --hybrid-ppw 10
```

The [offline script](../../scripts/archive/compare_echo.py) checks SHA-256, rate and PCM format before processing. Resample each complete mono recording from 24 to 16 kHz. For each prior and path, reset to zero before each of pilots 1–3. Use the first 4000 samples of that pilot with no onset adjustment. Freeze the coefficients once. Score tests 4 and 5 (4.31 and 4.80 s) separately from rest with the same coefficients and the full echo tail. Neither test enters adaptation. The split holds out recordings. Speaker independence is unverified.

The table uses the [10 PPW shifted setup](#compare-hybrid-priors-on-a-shared-clock), with all 28 paths and 1968 taps. The first five scores are median ERLE in dB. The last four columns give paired median changes in dB and strict win counts for Hybrid. The script also reports negative scores and the largest gain and loss on individual paths.

| Pilot → test | Uniform | Free | Box | MPV | Hybrid | Δ Box | Wins | Δ MPV | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 → 4 | 0.776 | 1.018 | 2.028 | 1.846 | 2.103 | −0.065 | 11/28 | +0.074 | 22/28 |
| 1 → 5 | 0.817 | 1.248 | 2.360 | 1.893 | 2.296 | −0.102 | 8/28 | +0.098 | 22/28 |
| 2 → 4 | 2.085 | 1.240 | 3.204 | 2.494 | 3.319 | −0.108 | 12/28 | +0.403 | 23/28 |
| 2 → 5 | 2.272 | 1.831 | 3.699 | 2.777 | 4.097 | −0.287 | 12/28 | +0.479 | 23/28 |
| 3 → 4 | 0.540 | 1.163 | 1.521 | 1.465 | 1.524 | −0.008 | 14/28 | +0.052 | 16/28 |
| 3 → 5 | 0.418 | 1.004 | 1.370 | 1.219 | 1.262 | −0.066 | 7/28 | −0.004 | 13/28 |

**Hybrid's paired median change against Box was negative in all six splits.** For 2 → 5, Hybrid has the higher median score, yet only 12 of 28 paths improved. The paired median change was −0.287 dB, ranging from −1.290 dB on LS6/M8 to +3.694 dB on LS6/M1. Subtracting the two overall medians would reverse the conclusion for a typical paired path. Against early MPV, Hybrid improved the paired median in five splits.

Count a reversal on a path only if its Hybrid minus Box change exceeds +10⁻¹⁰ dB in one condition and falls below −10⁻¹⁰ dB in another.

- Hold test 4 fixed and vary only the pilot. The sign reversed on 6/28 paths. For test 5 it reversed on 12/28.
- Hold each pilot fixed and switch only the test. The counts were 5/28, 0/28 and 9/28 for pilots 1, 2 and 3 respectively.

Both choices can affect individual rankings. The two axes have different numbers of opportunities for a reversal. The counts cannot rank the two sources of variation. Each split reuses the same vehicle and paths. These short, linear replays cannot establish performance on live calls.

Without `--hybrid-ppw`, the script reports MPV minus Box reversals instead. That run uses the nominal geometry and 1840 taps. Keep its results separate from the shifted experiment.

### Extend adaptation to one second

Keep the [fixed splits](#hold-the-test-utterances-fixed) and the trusted CPU trial. Run from sample zero for the first 16,000 samples of each resampled pilot. The default is 4000 samples (`--pilot-ms 250`). The one-second option requires the five verified LibriTTS examples. Each pilot must cover the entire interval.

```bash
CABINRIR_PFFDTD_TRIAL="$trial" python scripts/archive/compare_echo.py \
    --libritts-dir data/libritts --hybrid-ppw 10 --pilot-ms 1000
```

Use the same 28 measured paths, shifted array, 1968 taps and normalized LMS step size. Only the adaptation prefix changes. As before, reset for each pilot, freeze once, and score the two complete held-out recordings independently from rest with their full convolution tails. Each method column reports median ERLE in dB. Each Δ is the median of the 28 **paired** Hybrid differences in dB against the named control. Wins count paths above +10⁻¹⁰ dB.

| Pilot → test | Uniform | Free | Box | MPV | Hybrid | Δ Box | Wins | Δ MPV | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 → 4 | 2.476 | 1.091 | 3.490 | 2.840 | 3.756 | −0.217 | 11/28 | +0.330 | 23/28 |
| 1 → 5 | 3.237 | 1.161 | 3.916 | 2.764 | 4.747 | −0.270 | 11/28 | +0.423 | 22/28 |
| 2 → 4 | 6.196 | 4.190 | 7.390 | 6.304 | 7.695 | −0.175 | 13/28 | +0.892 | 22/28 |
| 2 → 5 | 6.049 | 4.573 | 7.884 | 6.520 | 8.048 | −0.472 | 13/28 | +0.891 | 25/28 |
| 3 → 4 | 3.469 | 2.553 | 4.385 | 3.594 | 4.708 | −0.118 | 13/28 | +0.568 | 22/28 |
| 3 → 5 | 3.336 | 2.547 | 3.851 | 3.241 | 4.572 | −0.320 | 12/28 | +0.578 | 22/28 |

**More adaptation improved the median ERLE of both Hybrid and Box in every split.** Relative to [250 ms](#hold-the-test-utterances-fixed), the paired median of Hybrid minus MPV increased in every split. Its paired deficit against Box also grew in every split. Hybrid won on 11–13 of 28 paths per split against Box and 22–25 against MPV.

The two overall medians rank Hybrid above Box in every row. On 1 → 5, for example, subtracting 3.916 from 4.747 gives +0.831 dB. Comparing the same path first gives a median of −0.270 dB. The paired changes span −1.585 dB on LS6/M8 to +4.443 dB on LS6/M1. LS6/M1 had the largest gain against Box in all six splits.

There were fewer reversals against Box. With test 4 or 5 held fixed, the counts across pilots fell from 6 and 12 to 2 and 3 paths respectively. With pilots 1–3 held fixed, switching tests yielded 2, 0 and 1 reversals, compared with 5, 0 and 9. Greater consistency on this vehicle does not establish a general advantage over Box.

The longer prefix adds different speech content as well as more updates. The six splits reuse the same vehicle and paths. This experiment does not measure live double talk or transfer to unseen vehicles.

## Compare hybrid reflection orders

Does adding the third-order paths help the canceller on the same microphone? Use the [five verified speech examples](#hold-the-test-utterances-fixed) and the [trusted CPU trial](../specs/pffdtd_scene.md#run-the-cpu-reference). From the repository root, run one comparison per grid.

```sh
export CABINRIR_PFFDTD_TRIAL="$trial"
for ppw in 10 12; do
    python scripts/archive/compare_echo.py --libritts-dir data/libritts \
        --hybrid-ppw "$ppw" --compare-orders --pilot-ms 250 --pilot-ms 1000
done
```

Each run excites LS5 and LS6 once each. **Hybrid** includes up to two reflections and **Hybrid 3** includes up to three. Both use the same [wave pressure and 1500 Hz crossover](../specs/crossover.md#choose-the-early-reflection-order). MPV stays at two reflections. Repeating `--pilot-ms` reuses all simulated tap weights. The adaptive filter starts from zero for each pilot and duration. Omit `--compare-orders` for the original controls alone.

The [10 PPW replay](https://github.com/KasenDing/CabinRIR/issues/13#issuecomment-8255637292) identified LS5/M3, LS5/M4, LS6/M1 and LS6/M2 as losses on all six one-second splits. We [fixed those IDs](https://github.com/KasenDing/CabinRIR/issues/348) before computing the 12 PPW result. Each has one second-order path and six third-order paths at the shifted placement. All four have nonuniform MPV weights here. Their [uniform fallback](#measured-paths-and-controls) applies at the nominal height.

For each pilot and test, subtract Hybrid ERLE from Hybrid 3 ERLE on each path. Each cell gives the median difference in dB and the number of wins out of 28 in parentheses.

| Pilot → test | 250 ms, 10 PPW | 250 ms, 12 PPW | 1 s, 10 PPW | 1 s, 12 PPW |
| --- | ---: | ---: | ---: | ---: |
| 1 → 4 | +0.083 (27) | +0.079 (27) | +0.112 (23) | +0.114 (23) |
| 1 → 5 | +0.080 (22) | +0.081 (22) | +0.165 (21) | +0.171 (21) |
| 2 → 4 | +0.095 (24) | +0.095 (24) | +0.182 (19) | +0.173 (19) |
| 2 → 5 | +0.125 (22) | +0.123 (22) | +0.141 (21) | +0.145 (18) |
| 3 → 4 | +0.014 (16) | +0.014 (16) | +0.143 (22) | +0.142 (21) |
| 3 → 5 | +0.003 (15) | +0.001 (14) | +0.156 (22) | +0.162 (21) |

**The four flagged paths lost again on all six one-second splits at 12 PPW.** The largest drop on both grids was on LS6/M1 for 1 → 5 (−1.360 and −1.342 dB respectively). LS5/M13 also lost on every one-second split at 12 PPW. This fifth path was sensitive to the grid. With pilot 3 its two gains at 10 PPW (+0.049 and +0.069 dB) became losses (−0.032 and −0.083 dB).

At 250 ms no path lost on every split on either grid. The smallest positive median, +0.001 dB for 3 → 5 at 12 PPW, came with wins on exactly half the paths.

Against Box, the paired median for Hybrid was negative on every split on both grids. Hybrid 3 was ahead on four of six splits at 250 ms (behind on 1 → 5 and 3 → 5) and all six at one second on both grids. These results cover single-talk replay on the same vehicle. Keep the second-order default for comparison until testing on independent recordings and vehicles.

## Does cancellation improve after steering?

**The shoebox prior keeps its advantage when the microphone outputs are combined.** On this minivan it beats the MPV prior in median paired ERLE on each of six speech splits for all four steering methods. With the MPV beam fixed, the MPV prior wins 8 of 96 comparisons. Keep the shoebox control when evaluating a new canceller.

Use the [nominal placement and CPU extras](#run-the-comparison), the verified vehicle archive and the [five original LibriTTS clips](#hold-the-test-utterances-fixed). Skip the LJ Speech download. From the repository root, run

```sh
python scripts/archive/compare_beam_echo.py
```

To use other paths, pass the ZIP first and `--libritts-dir DIR`. The [script](../../scripts/archive/compare_beam_echo.py) verifies the local files before replay. It uses the released microphone signs, M1 at 1.27 m and 343 m/s. It keeps all four [uniform fallbacks](#measured-paths-and-controls).

**Change one thing at a time.** The tap prior controls how fast each echo filter coefficient adapts. The steering weights combine the 14 microphone outputs for a given seat. For example, the MPV row compares all four tap priors under the same MPV steering weights. Every beam uses the same [eight forward target responses](BEAMFORMING.md#evaluate-all-ordered-seat-pairs) to check target gain independently. With MPV steering, the target gains range from +4.617 to +8.418 dB relative to the average microphone power.

For each pilot, [adapt once](#adapt-once-and-test-from-rest) for one second and freeze. Start each test from rest. For LS5 and LS6 separately form the full 16 kHz echo and residual waveforms, including the convolution tails. To retain the relative phases, apply the same window to every microphone. Use 1600 samples per frame, hop 800, and window sin(π(*n* + 0.5)/1600) for *n* from 0 to 1599. Start the first frame 800 samples before the recording and zero-pad through the last frame starting within it. Each sample enters two frames with squared weights summing to one.

Let *E* and *D* be the vectors of echo and residual spectra at one frame and bin. For each unit steering vector *w*, sum across microphones **before** taking power. Sum the powers across all frames and the 351 bins from 500 to 4000 Hz.

```text
ERLE = 10 log₁₀ (Σ |wᴴ E|² / Σ |wᴴ D|²) dB
```

The single-microphone control uses the same frames and band. This changes the scoring band from the full-waveform experiment above. For S1–S8, Nearest selects M1, M4, M6, M13, M8, M10, M14 and M12 respectively. Each score agrees with the selected microphone. [Offline tests](../../tests/test_beam_echo.py) cover phase, the last sample, cancellation losses and late echoes.

Within each output, speaker and split, subtract Box ERLE from MPV ERLE. Count changes beyond ±10⁻¹⁰ dB as wins or losses. Read the wins, losses and median change from the `All` rows, which pool individual differences before rounding. The last column below gives the range of the **six split medians**. Two speakers and eight seats give 16 comparisons per split for each steering method.

| Fixed output | Wins | Losses | Median change (dB) | Split medians (dB) |
| --- | ---: | ---: | ---: | ---: |
| Individual microphones | 18 | 150 | −0.629 | −1.195 to −0.504 |
| Nearest | 13 | 83 | −0.541 | −0.980 to −0.444 |
| Free | 9 | 87 | −0.781 | −1.638 to −0.584 |
| Box | 1 | 95 | −0.830 | −1.553 to −0.696 |
| MPV | 8 | 88 | −0.818 | −1.429 to −0.581 |

The differences can change sign within a split. With MPV steering on 2 → 4, the paired median is −1.429 dB, yet four of the sixteen outputs improve and one gains 1.725 dB. The rows reuse channels and speech in one vehicle. The target gain check is separate from this single-talk replay. Real double-talk, speech quality and generalization to another vehicle remain open.

## Sources

- Kaspar Müller and Tobias Wolff (Cerence GmbH), [*In-Car McVAMPIRE V1.0*](https://doi.org/10.5281/zenodo.12806684), Zenodo (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We translated the coordinates, resampled and filtered impulse responses, and used them for speech replay.
- Keith Ito and Linda Johnson, [*The LJ Speech Dataset*](https://keithito.com/LJ-Speech-Dataset/) (2017). The authors describe the audio, texts and annotations as public domain in the US. Check local terms before downloading.
- Heiga Zen et al., [*LibriTTS: A Corpus Derived from LibriSpeech for Text-to-Speech*](https://www.openslr.org/60/) (2019), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We resampled and replayed five original examples published with Yuma Koizumi et al., [*LibriTTS-R: Restoration of a Large-Scale Multi-Speaker TTS Corpus*](https://google.github.io/df-conformer/librittsr/) (2023).
