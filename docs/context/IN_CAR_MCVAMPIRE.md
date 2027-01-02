# In-Car McVAMPIRE measurements

[In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684) contains impulse responses measured in an eight-seat minivan with 14 overhead microphones. The authors measured a mouth simulator in 11 orientations at each of eight seats and six built-in loudspeakers. The record also includes driving noise at several speeds.

For phase-sensitive work, review the [M13 polarity check](#does-m13-have-the-same-relative-polarity) before interpreting array results.

## Download and inspect

Run the [standalone script](../../scripts/download_mcvampire.py) from the repository root with Python 3.10 or newer. It uses the standard library. The first command displays the destination, size, checksum and attribution offline. The second requests the archive from Zenodo if needed.

```bash
python scripts/download_mcvampire.py --dry-run
python scripts/download_mcvampire.py
```

[Zenodo record 12806684](https://zenodo.org/api/records/12806684) publishes a single file, `In-Car_McVAMPIRE_V1.0.zip` (256,172,199 bytes, MD5 `187b2d91cb8a3b0ea0ae397a3de8afe0`). The script pins this version and checks both the size and Zenodo's transfer checksum. Individual recordings cannot be selected for download from this record.

The default destination is `data/mcvampire/`. Use `--output-dir PATH` to choose another directory. Run the same command after an interruption to resume the `.part` file. If the server sends the full archive again, the script compares the saved bytes before appending. It publishes the verified file using a hard link so an existing archive cannot be overwritten. Choose a local filesystem that supports hard links. If an existing archive or partial file fails verification, inspect it and move it aside before retrying.

To inspect a subset, run either command below against the local ZIP. The optional case-sensitive glob matches full member paths. These commands verify the archive and print names without network access or extraction.

```bash
python scripts/download_mcvampire.py --list-members
python scripts/download_mcvampire.py --list-members "*.wav"
```

## Evaluate the measurements

Install the optional calibration dependencies. With the verified archive in the default directory, run the following command from the repository root.

```bash
python -m pip install -e ".[calibration]"
python scripts/measure_mcvampire.py
```

An optional positional argument selects a different local ZIP. The [script](../../scripts/measure_mcvampire.py) checks the pinned checksum before reading the geometry and 94 IR files in memory. It never downloads, extracts or reads driving noise. [Offline tests](../../tests/test_mcvampire.py) use invented microphone positions and PCM impulses.

### Channel order and coordinates

The source is Müller and Wolff's V1.0 archive cited below, especially `In-Car_McVAMPIRE docu.pdf` (Figure 1, Table 1, Sections 1–2), `geometry.mat` and the WAV headers. The experiment used a Mercedes V-Class. The authors band-limited the responses to 40 Hz–12 kHz and downsampled from 48 to 24 kHz. Each published file has 2,040 frames (85 ms) and 14 synchronized microphone channels. Section 1.1 mentions 32 microphones once. The released WAVs, MAT entries, Table 1 and Section 2 agree on 14.

The [reader](../../src/cabinrir/calibration/mcvampire.py) yields one `MeasuredResponse` per source condition, with a `float64` array of shape `(14, 2040)` in PCM full-scale units. It preserves the original timing and microphone order. File and MAT indices below start at 1.

- Built-in speakers 1–6 form three left/right pairs from front to rear. Read `ir/ir_ls{index}.wav` with the corresponding `ls.pos` and `ls.orientation_XYZ`.
- Mouth positions 1–2 are driver and passenger, 3–5 the second row and 6–8 the third, ordered left to right within a row. Match `ir/ir_mouth_pos{index}_{angle}.wav` by signed azimuth in `mouth.orientations_AzEl`. Check the corresponding unit vector in `orientations_XYZ`. Positive angles turn left from forward. Each seat has 0° and both signs of 15°, 30°, 45°, 60° and 90°. ZIP order differs from the MAT order.
- Microphones 1–4 form two lateral pairs in front. Pairs 5–6 and 7–8 lie over row two, 9–10 and 11–12 over row three. Microphones 13 and 14 lie on the centerline. WAV column *i* maps to `mic.pos` entry *i*.

Figure 1 uses +X forward and +Y left in meters. The microphone and mouth heights in the MAT file are consistent with +Z up. Rotate vectors with Q = diag(−1, −1, 1) to obtain [cabin axes](../adr/0002-cabin-coordinate-frame.md). For each position *p* we return `Q @ (p - mic1)`. The windshield and floor origin is unknown. These relative coordinates require a separate translation before use in a registered cabin.

The mouth reference point is approximately 0.07 m ahead of the center along each direction. `source_m` includes this correction for mouth files only. The measurement angles remain available in the authors' convention as `mouth_angle_deg`. Built-in speakers use the supplied positions and have no mouth angle.

### Measured results

The following medians are calculated from the released responses using the [metric conventions](../specs/rir_metrics.md) at 24 kHz. Each parenthesis gives the number of usable results and the total in that group. A dash denotes no estimate. The four decimals facilitate reproduction. They do not express measurement precision.

| Metric | Mouth (valid/total) | Built-in (valid/total) |
| --- | ---: | ---: |
| Broadband EDT (ms) | 102.7520 (1129/1232) | 111.3307 (83/84) |
| Broadband T60 (ms) | 84.0704 (464/1232) | 89.9678 (9/84) |
| Broadband T30 (ms) | 75.6022 (6/1232) | — (0/84) |
| DRR (dB) | -1.9843 (1232/1232) | -3.0558 (84/84) |
| C50 (dB) | 32.4508 (1232/1232) | 29.8311 (84/84) |
| T60 at 125 Hz (ms) | 100.7009 (8/1232) | — (0/84) |
| T60 at 250 Hz (ms) | 76.8932 (130/1232) | 67.9972 (1/84) |
| T60 at 500 Hz (ms) | 80.0305 (767/1232) | 79.2449 (26/84) |
| T60 at 1000 Hz (ms) | 90.0216 (656/1232) | 93.2619 (16/84) |
| T60 at 2000 Hz (ms) | 88.7744 (400/1232) | 99.5505 (6/84) |
| T60 at 4000 Hz (ms) | 84.8942 (340/1232) | 93.0729 (6/84) |
| T60 at 8000 Hz (ms) | 82.3055 (609/1232) | 89.4803 (18/84) |
| DRR, broadband T60 resolved (dB) | 2.3360 (464/464) | 1.2000 (9/9) |
| DRR, broadband T60 unresolved (dB) | -3.7935 (768/768) | -3.2237 (75/75) |
| MSC at 1000 Hz | 0.3426 (8008/8008) | 0.2782 (546/546) |
| MSC at 1000 Hz, under 5 cm | 0.9599 (528/528) | 0.9534 (36/36) |
| MSC at 1000 Hz, at least 5 cm | 0.3199 (7480/7480) | 0.2516 (510/510) |
| Acoustic reference timing error (ms) | 0.0377 (1232/1232) | 0.0751 (84/84) |
| Mouth center timing error (ms) | 0.0889 (1232/1232) | — |

**Interpreting the checks**

- Each group pools microphone paths across the 88 mouth conditions or six built-in speakers. The authors compensated the mouth simulator response. The two source types can have different spectra and directivity.
- The first −20 dB crossing sets the onset on each channel. DRR uses a 2.5 ms gate. C50 includes late energy only up to the end of the short file. A longer simulation needs comparable bandwidth, timing and truncation before these values can be compared.
- T60 uses T30 where resolved and T20 otherwise. Both are extrapolations. Only 464 of 1,232 mouth paths and 9 of 84 built-in paths support a broadband estimate. The mouth paths retained for T60 have a much higher median DRR than those excluded. Treat these medians as conditional on the fit checks. The approximate 90 ms in Table 1 gives context only.
- MSC pools all 91 microphone pairs per file at the 1 kHz bin. The 5 cm split separates the six close pairs (3–4 cm) from the other 85. Compare like spacings and keep the original common clock.
- For timing, subtract source-to-microphone distance divided by 343 m/s from each onset time, then subtract the median residual of that file to remove its common delay. Report the pooled median absolute residual. Skip incomplete sweeps. Using the mouth reference point reduces this statistic from 0.0889 to 0.0377 ms. The check supports the relative geometry and offset convention. It cannot determine a global translation, verify absolute latency or prove the order of every closely spaced pair.

The results describe these measurements only. The [point span check](VEHICLE_CHECKS.md#check-point-spans-before-registration) shows why a shared translation alone cannot place all six built-in loudspeaker coordinates strictly inside the generic MPV.

## Which low-frequency peaks recur?

The clearest shared feature lies near **145 Hz**. A weaker match near 303 Hz depends on the prominence threshold. The following comparison uses all 94 source conditions from the [verified local archive](#download-and-inspect). With the `calibration` extra installed, run

```bash
python scripts/archive/check_measured_peaks.py
```

Derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), Zenodo (2024), https://doi.org/10.5281/zenodo.12806684, CC-BY-4.0.

### Compare source families

1. Use the first 85 or 60 ms of each path from the original time origin at 24 kHz. Keep the onset intact. For the tapered runs multiply the final 240 samples by the second half of a symmetric 480-sample Hann window.
2. Evaluate squared DFT magnitude from 40 to 400 Hz inclusive. Zero padding to one second gives a 1 Hz **evaluation grid**. The reciprocal record lengths are 11.76 and 16.67 Hz. Close modes can merge. Divide each path by its mean power on this grid to compare spectral shape independently of overall gain.
3. Average linear power within each of the six microphone pairs. Count each pair and each centerline microphone as one of eight receiver sites. Weight sites, source positions and mouth angles equally within each source family. The forward control uses only 0° at each seat.
4. Apply [SciPy peak detection](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html) to 10 log₁₀ of the pooled power. Require the listed minimum prominence and a separation of at least one reciprocal record length rounded up (12 or 17 Hz). Discard candidates closer than this to either analysis edge.
5. Match built-in and all-angle mouth peaks one to one within half a reciprocal record length rounded up (6 or 9 Hz). Maximize the number of matches, then minimize total absolute frequency difference.

| Record (ms) | End fade (ms) | Minimum (dB) | Built-in (Hz) | Mouth (Hz) | Forward (Hz) | Built-in / mouth matches (Hz) |
| ---: | ---: | ---: | --- | --- | --- | --- |
| 85 | 0 | 0.5 | 73, 149, 181, 225, 303 | 144, 304 | 144, 302 | 149/144, 303/304 |
| 85 | 0 | 1.0 | 149 | 144, 304 | 144, 302 | 149/144 |
| 85 | 10 | 0.5 | 73, 149, 181, 225, 302 | 145, 304 | 145, 302 | 149/145, 302/304 |
| 85 | 10 | 1.0 | 149 | 145, 304 | 145, 302 | 149/145 |
| 60 | 0 | 0.5 | 141, 224, 302 | 145, 304 | 145, 302 | 141/145, 302/304 |
| 60 | 0 | 1.0 | 141 | 145, 304 | 145, 302 | 141/145 |
| 60 | 10 | 0.5 | 144, 226, 301 | 145, 304 | 145, 302 | 144/145, 301/304 |
| 60 | 10 | 1.0 | 144 | 145, 304 | 145, 302 | 144/145 |

### Check support across positions

Use the 85 ms untapered record and 0.5 dB minimum prominence. Average over all axes except the one under test, then match each resulting spectrum to its own family's pooled peaks. For example, for the first mouth peak at 144 Hz, six seat averages have a peak within 6 Hz and all eight within 12 Hz. Each entry lists **counts within 6 Hz, then 12 Hz**. An angle count of 11 means that each of the eleven averages over seats and sites has a match. Individual paths can still lack that peak. These overlapping groups are descriptive checks on one vehicle.

| Source | Hz | Prominence (dB) | Positions | Receiver sites | Angles |
| --- | ---: | ---: | --- | --- | --- |
| Built-in | 73 | 0.89 | 5, 6 of 6 | 6, 6 of 8 | — |
| Built-in | 149 | 3.05 | 3, 5 of 6 | 6, 6 of 8 | — |
| Built-in | 181 | 0.76 | 3, 3 of 6 | 3, 3 of 8 | — |
| Built-in | 225 | 0.82 | 2, 4 of 6 | 4, 5 of 8 | — |
| Built-in | 303 | 0.63 | 3, 4 of 6 | 4, 6 of 8 | — |
| Mouth | 144 | 3.40 | 6, 8 of 8 | 7, 8 of 8 | 11, 11 of 11 |
| Mouth | 304 | 2.24 | 4, 5 of 8 | 4, 6 of 8 | 11, 11 of 11 |

On full records, the two matched peaks are 154 Hz apart in the loudspeaker average and 160 Hz apart in the mouth average. The loudspeaker average also has peaks between them. Only the lower match survives every window and threshold. The mouth spectra share excitation and compensation, and individual positions can emphasize or suppress different modes.

A [two-pulse control](../../tests/test_measured_peaks.py) shows why the distinction matters. Put a half-amplitude echo 160 samples after an impulse. Its power is 1.25 + cos(2π*f*/150) at 24 kHz. It produces recurrent 150 and 300 Hz peaks in all four windows without a resonant tail. The measured spacings cannot establish adjacent eigenfrequencies. A [rigid box mode check](../specs/wave_grid.md#check-rigid-cavity-modes) uses full-field projections unavailable in these recordings. The [rigid MPV calculation](../specs/wave_grid.md#check-the-rigid-mpv-spectrum) finds sub-hertz gaps among low modes on the finest grid. In the [driven rigid MPV](../specs/wave_grid.md#drive-the-rigid-mpv), the close pair produces a single maximum in each short window, even on a 0.01 Hz evaluation grid without a minimum peak separation. Comparing modes in a vehicle still requires matching its geometry, boundaries and source and receiver coupling.

A [spatial sampling check](../specs/wave_grid.md#can-the-microphone-layout-distinguish-nearby-modes) uses the fourteen microphones to separate simulated mode shapes. The most informative sites change when a third nearby mode is included. In a [separate pressure test](../specs/wave_grid.md#can-the-rigid-modes-predict-another-microphone-site), those three patterns predicted an omitted site better than zero in only two of eight forward mouth sweeps and one of six loudspeaker sweeps.

### Do the peaks share a pressure pattern?

**A single pressure pattern captured less than 40% of either family's normalized energy on average in each measured band.** Spherical spreading alone produced about as much overlap between built-in speakers and forward mouths at 140–160 Hz. The two spectral peaks still leave the mode spacing unresolved.

Run this with the same local archive and `calibration` extra. The default command above still reports pooled power.

```bash
python scripts/archive/check_measured_peaks.py --patterns
```

Use the two [four-path comparison](#what-remains-after-cancelling-microphone-and-source-gains) bands. Preserve relative microphone phase and amplitude in the untapered records. At each integer Hz, give each receiver site equal weight and normalize each source across the array. Compute the [best single-pattern share and cross-family overlap](../specs/rir_metrics.md#pressure-patterns-across-sources) before averaging the 21 scores in each band. The eight forward mouths give 48 comparisons with the six built-ins per frequency. Including all eleven angles gives 528.

Direct uses exp(−2πi*f r* / *c*) / *r*, with *c* = 343.2 m/s and distance *r* from each [source reference point](#channel-order-and-coordinates) to each microphone. This analytical control has no walls or directivity. The measurements below use forward mouths. For the last column, omit each of the eight sites in turn, renormalize both fields and subtract Direct overlap from measured overlap.

| Hz | Field | Built-in share | Mouth share | Overlap | Omit one site, overlap difference |
| --- | --- | ---: | ---: | ---: | --- |
| 140–160 | Direct | 0.39024 | 0.35697 | 0.20781 | — |
| 140–160 | 85 ms | 0.37231 | 0.38148 | 0.20336 | −0.02626 to +0.02101 |
| 140–160 | 60 ms | 0.36827 | 0.38068 | 0.19956 | −0.02955 to +0.01754 |
| 293–313 | Direct | 0.40541 | 0.31608 | 0.16475 | — |
| 293–313 | 85 ms | 0.31305 | 0.39511 | 0.14907 | −0.03545 to −0.00349 |
| 293–313 | 60 ms | 0.31266 | 0.39513 | 0.14928 | −0.03528 to −0.00331 |

At 140–160 Hz the sign of the difference depends on the omitted site. At 293–313 Hz measured overlap stays below Direct for every omission. Both findings hold with all mouth angles included (85 ms overlaps of 0.20460 and 0.14639). The ranges describe sensitivity to site selection in one vehicle. Several modes, early paths or source directivity could all spread energy across patterns. The scores cannot distinguish those causes or establish that Direct predicts individual paths.

## Can low-frequency wave responses predict an omitted site?

**The reference MPV beat spherical spreading at all eight source positions. Its smaller advantage over the shoebox depended on the seat.** At 85 ms, both grids beat the shoebox at six of eight mouths, yet neither beat a zero prediction for any second-row mouth. A [single-channel polarity check](#does-m13-have-the-same-relative-polarity) changes that result. The receiver layout, seat geometry and walls still need independent checks.

Use the [verified local archive](#download-and-inspect), [MPV export](../specs/wave_grid.md#check-the-rigid-mpv-spectrum) and [pinned Python CPU environment](../specs/pffdtd_scene.md#run-the-cpu-reference). Run the shoebox in the CabinRIR environment with the `solvers-cpu` and `calibration` extras. It needs only the archive. The wave comparison also needs the export and isolated engine. Keep Python assertions enabled. The [offline tests](../../tests/test_field_prediction.py) use synthetic fields without the archive or external solver.

```sh
archive=data/mcvampire/In-Car_McVAMPIRE_V1.0.zip
python scripts/archive/compare_low_frequency.py --box "$archive"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/compare_low_frequency.py --wave "$trial/mpv-scenes" "$archive"
```

### What the engine computes

The [CPU run](../../scripts/archive/compare_low_frequency.py) uses the seated MPV, eight forward mouth positions and all fourteen microphones. Keep the [assumed translation](../specs/wave_grid.md#can-the-microphone-layout-distinguish-nearby-modes) placing M1 at (0.635, −0.420, 1.21) m. Only the 16 and 20 PPW grids at 500 Hz support every point. Check all interpolation corners against the enclosed air region and exclude wall nodes. Use 343.2 m/s and omnidirectional points in both directions.

Keep the [reference resistors](../specs/pffdtd_scene.md#what-the-experiment-checks) at 1000 + 100*i* Pa·s/m for alphabetical tag index *i* starting at zero. Repeat with **ten times** those values on identical links. Both sets are synthetic. These resistances exceed the air impedance, so increasing them reduces normal-incidence absorption. Neither setting uses the measured paths for tuning.

Drive the first two updates with opposite signs and the original point weights. Record from time zero through 85 ms. Step the pinned engine one update per call so the energy calculation reads the correct previous field. Check work, losses, stored energy, both exterior fields and the worst reciprocal waveform error among all 112 pairs. Each setting needs eight forward and fourteen reverse drives. The energy fraction compares the last sample with the first after excitation and takes the maximum over all drives.

| MPV | Maximum final energy fraction | Worst reciprocal error (dB) |
| --- | ---: | ---: |
| 16 PPW, 1× | 0.000582 | -272.74 |
| 16 PPW, 10× | 0.045082 | -268.14 |
| 20 PPW, 1× | 0.001271 | -272.12 |
| 20 PPW, 10× | 0.059975 | -263.30 |

### How the comparison works

Reuse the [rigid pattern experiment](../specs/wave_grid.md#can-the-rigid-modes-predict-another-microphone-site) frequency grid, windows and eight receiver sites. Evaluate complex pressure every 1 Hz from 140 to 160 Hz on each signal's own clock with 0 ≤ *t* < 85 or 60 ms. The measured interval was selected after examining the spectra. Frequency bins and windows overlap.

For each source and frequency, predict one whole site from the other seven. Let *x* be the modeled pressures and *y* the measured pressures. Weight each member of a pair by ½ and each singleton by 1. The [fit](../../scripts/_field_prediction.py) uses one complex gain

```text
g = Σ w conjugate(x) y / Σ w |x|²
```

over the retained microphones. Predict *g x* on the omitted site. After holding out every site once, divide the weighted residual norm across microphones and frequencies by the measured norm for that source. Average the eight relative errors. A zero prediction scores 1. **Direct** uses exp(−2πi *f r* / *c*₀) / *r* at the same points. **Box** reuses the [second-order image reference](../../scripts/_shoebox.py) with the MPV length, shoulder width and height (3.32 × 1.60 × 1.42 m). Use 25 images including the direct path and a retained energy fraction of 0.56 per reflection. **Magnitude only** replaces *x* with |*x*| before fitting. The gain stays complex and the target keeps its phase. This removes relative phase across microphones from the model while leaving the source free to change gain and phase.

Both commands print per-source errors. The table gives mean relative error. Counts compare each source with zero and with the direct field at 85 ms using complex predictions.

| Model | 85 ms | 60 ms | Magnitude only 85 ms | Below 1 | Below direct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 1.10282 | 1.10239 | 1.10282 | 0/8 | 3/8 |
| Direct | 0.97392 | 0.97358 | 1.22613 | 5/8 | 0/8 |
| Box | 0.83414 | 0.83346 | 1.16775 | 5/8 | 7/8 |
| 16 PPW, 1× | 0.81778 | 0.81837 | 1.24211 | 5/8 | 8/8 |
| 20 PPW, 1× | 0.82389 | 0.82361 | 1.23713 | 5/8 | 8/8 |
| 16 PPW, 10× | 0.97529 | 0.97346 | 1.23037 | 2/8 | 5/8 |
| 20 PPW, 10× | 0.98983 | 0.98879 | 1.25319 | 2/8 | 5/8 |

- **Seat sensitivity.** Subtract the 1× error from Box at each seat. At 20 PPW and 85 ms, the largest gain is +0.10815 at S7 (third-row center), the largest loss −0.09553 at S4 (second-row center). Drop one source at a time and average over the other seven. The range is −0.00374 to +0.02536. Dropping S7 reverses the ranking, also at 60 ms. At 16 PPW the 85 ms range stays positive at +0.00320 to +0.03013. This is a sensitivity check on eight positions in one car.
- **Wall and phase sensitivity.** Multiplying resistance by ten erases the mean advantage over Box on both grids. The 1× models retain their advantage over Direct at all eight sources in both windows. Removing relative phase from either 1× model leaves just one source below 1 at 85 ms. The comparison changes both the wall and propagation model relative to Box, so the small mean difference cannot isolate the effect of geometry.

The gain can absorb a common source response at each frequency. It cannot undo truncation, the broadband drive's spectral leakage, directionality, relative microphone phase errors or incorrect registration. These are held-out sites from one minivan, with the measured source available at other sites. The comparison cannot validate absolute pressure, identify an installed material or infer adjacent modes.

Derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Does M13 have the same relative polarity?

**In the released minivan recordings, microphone 13 often starts with the opposite sign to the other microphones.** This can change conclusions about the [second row](#can-low-frequency-wave-responses-predict-an-omitted-site). Keep the WAV data intact. The reader, baseline comparisons and simulated fields all retain their original signs. All microphone labels here start at 1.

### Check the recordings without a solver

Run the [diagnostic](../../scripts/archive/check_microphone_polarity.py) with the `calibration` extra. It checks the local archive and reads one speed at a time. For the optional comparison, download `Anechoic_McVAMPIRE_V1.0.zip` from the [companion record](https://doi.org/10.5281/zenodo.12818781) outside Git. The second command verifies its [published size and checksum](https://zenodo.org/api/records/12818781/files) and adds the HATS results.

```bash
archive=data/mcvampire/In-Car_McVAMPIRE_V1.0.zip
python scripts/archive/check_microphone_polarity.py "$archive"
python scripts/archive/check_microphone_polarity.py "$archive" --anechoic data/mcvampire/Anechoic_McVAMPIRE_V1.0.zip
```

For each channel, find the first sample reaching 10% of its own absolute peak. Take 12 signed samples starting there (0.5 ms at 24 kHz). Normalize each snippet to unit length. Compute its cosine with the sum of the **other 13** unit snippets from that sweep. A negative cosine indicates opposing waveforms. Only this local diagnostic aligns onsets. The prediction and noise checks retain the synchronized clocks.

| Recordings | M13 negative | Most negatives on any other channel | M13 median cosine | Lowest other median |
| --- | ---: | ---: | ---: | ---: |
| In-car turned mouths | 79/80 | 4/80 | −0.57384 | +0.59755 |
| In-car built-in speakers | 6/6 | 4/6 | −0.59609 | −0.11951 |
| In-car forward mouths | 8/8 | 1/8 | −0.59002 | +0.42989 |
| Anechoic HATS | 6/88 | 7/88 | +0.70541 | +0.63638 |

- **Threshold and duration.** With 6, 12 or 24 samples and either a 10% or 20% crossing, M13 is negative in 78–80 of the 80 turned-mouth sweeps. No other microphone exceeds 5/80. Built-in speakers give less separation. At 20% and 12 samples, M13 is negative in 5/6 and another channel reaches 3/6.
- **Separate room.** At 20% and 12 samples, all 88 anechoic sweeps give positive M13 cosines. The head and torso simulator (HATS), geometry and recording duration differ. For example, M5–M7 span 1.40 m there and 1.13 m in the vehicle. Use the 14 WAV channels and the companion's Table 1 and §2 (600 samples), despite the mention of 24 microphones in §1.1. Channel numbers alone cannot establish identical hardware.
- **Driving noise.** Use 20–39 Hz, above the 16 Hz noise high-pass cutoff and below the 40 Hz sweep band. Multiply each of the thirty one-second blocks by the same symmetric Hann window. Flatten the 20 complex Fourier bins across all blocks per microphone, normalize to unit length and take the median real inner product with the other 13 microphones. M13 is negative at all 14 speeds (−0.79652 to −0.40306). It has the lowest median at 13 speeds. At 140 km/h another microphone reaches −0.45199. Pressure can vary across the cabin, and some files contain repeated segments.

### What changes if one channel is reversed?

Append `--polarity` to the [Box or wave command](#can-low-frequency-wave-responses-predict-an-omitted-site). Reverse one measured microphone at a time for all eight forward mouths. Refit the complex gain on each seven-site training set before scoring the omitted site. The **other** range covers the mean errors from reversing each of the other 13 channels separately. As a separate check, exclude M13 from both fitting and scoring, leaving six training sites and one test site in each fold. Compare models within this smaller set.

| Model | Released, 85 ms | Reverse M13, 85 ms | Reverse M13, 60 ms | Reverse other, 85 ms | Exclude M13, 85 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.97392 | 0.61362 | 0.61300 | 1.00076–1.10681 | 0.59809 |
| Box | 0.83414 | 0.70181 | 0.70113 | 0.88018–0.95227 | 0.67557 |
| 16 PPW, 1× | 0.81778 | 0.51082 | 0.50972 | 0.88942–0.95433 | 0.45796 |
| 20 PPW, 1× | 0.82389 | 0.51369 | 0.51335 | 0.89423–0.96053 | 0.45983 |
| 16 PPW, 10× | 0.97529 | 0.78387 | 0.78214 | 0.96899–1.10286 | 0.82596 |
| 20 PPW, 10× | 0.98983 | 0.76452 | 0.76016 | 0.98740–1.11590 | 0.80927 |

Under the M13 reversal, both 1× grids beat Direct and Box for all eight mouths in both windows. At 20 PPW and 85 ms the three second-row errors change from 1.00195, 1.22481 and 1.02583 to **0.47968, 0.44244 and 0.47021**. S2 worsens slightly (0.74102 to 0.74370). Direct also improves enough to overtake Box on average.

We examined the forward sweeps before choosing M13. The turned mouths and driving noise offer separate checks within the same recording setup. The comparisons are exploratory. A sign change cannot distinguish wiring, electronics, post-processing or propagation effects. Confirm the full recording chain against a known common pressure reference before applying a correction or fitting wall losses. The [headrest positions](VEHICLE_CHECKS.md#can-the-mouth-centers-align-with-the-headrests) remain a separate uncertainty. See also the [speech-band steering check](BEAMFORMING.md#how-sensitive-is-steering-to-m13-polarity) with fixed weights and matching noise polarity.

Derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684) and [Anechoic McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12818781), Zenodo 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only aggregate comparisons are reproduced here.

## What remains after cancelling microphone and source gains?

**The reference MPV beats Direct near the lower peak and loses near the upper one.** This comparison keeps all fourteen recorded channels. Reversing M13 has no effect on the score. It asks whether the *change* in relative microphone pressure between two mouths agrees with the model.

Append `--cross-ratios` to each [Box and wave command](#can-low-frequency-wave-responses-predict-an-omitted-site) to run this diagnostic in place of the omitted-site prediction. Use the same eight forward mouths, points, wall settings and clocks. Compare the original 140–160 Hz band and a second 21-point band around the [weaker peak near 303 Hz](#which-low-frequency-peaks-recur). Both bands were informed by these recordings.

For each frequency take two mouths *s*, *t* and two microphones *i*, *j* at different sites. Form the two products A = H(*s*, *i*) H(*t*, *j*) and B = H(*s*, *j*) H(*t*, *i*). A fixed complex response per mouth and microphone multiplies both products by the same factor. Any such nonzero factor cancels in the ratio A/B, including a polarity reversal.

The [script](../../scripts/_cross_ratios.py) normalizes (A, B) to unit length separately for model and measurement. Call the resulting pairs (*a*, *b*) and (*c*, *d*). Their chordal distance is |*ad* − *bc*|. Zero is a match and one is the maximum. A single zero product is valid because no individual path is a denominator. If both products vanish, the comparison stops. The [offline tests](../../tests/test_cross_ratios.py) check arbitrary complex gains, a single reversed path and zero responses.

Average distances over 21 frequencies and all microphone combinations for the two sites. Give each of the 28 mouth pairs and 28 site pairs equal weight. The last two columns count combinations with a smaller error than Direct at 85 ms. The 784 combinations share paths and the frequency samples share a short record.

| Model | 140–160 Hz, 85 ms | 60 ms | 293–313 Hz, 85 ms | 60 ms | Below Direct, lower | Upper |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0.65769 | 0.65731 | 0.62483 | 0.62481 | 153 | 186 |
| Direct | 0.38951 | 0.38828 | 0.39541 | 0.39542 | — | — |
| Box | 0.54270 | 0.54230 | 0.55641 | 0.55646 | 183 | 227 |
| 16 PPW, 1× | 0.34236 | 0.34158 | 0.41666 | 0.41662 | 603 | 328 |
| 20 PPW, 1× | 0.34592 | 0.34533 | 0.41212 | 0.41244 | 595 | 334 |
| 16 PPW, 10× | 0.51326 | 0.51178 | 0.61190 | 0.61216 | 266 | 179 |
| 20 PPW, 10× | 0.53882 | 0.54710 | 0.61181 | 0.61307 | 250 | 178 |

Remove every pair involving one mouth or one site in turn. Both reference grids still beat Direct in the lower band and lose in the upper band at both durations. For example, at 20 PPW and 85 ms the mean advantage over Direct after omitting one site ranges from +0.04001 to +0.04721 below and −0.03486 to −0.00481 above. Increasing wall resistance tenfold removes the lower-band advantage.

These ratios use all four paths. They cannot predict a missing measurement or establish the physical polarity of M13. The cancellation assumes separable gains on the windowed spectra. Truncation, noise on weak paths, source orientation and placement errors can all affect the result. This single vehicle cannot establish modal spacing or wall parameters.

Derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Compare the early response with the MPV

The [early energy comparison](EARLY_WINDOWS.md) selects the eight 0° mouth sweeps, keeps all 14 microphones and tests three assumed placements of the entire array. It reports which paths share direct visibility in the model and compares first and second reflections using the same windows. A match in relative geometry leaves the distance to each cabin surface uncertain.

The [wave clearance report](VEHICLE_CHECKS.md#check-all-mouth-positions-against-the-wave-grid) uses all eleven angles per seat. It lists which channels are too close to a surface for each grid.

The [turning-source comparison](EARLY_WINDOWS.md#does-turning-the-source-delay-a-blocked-arrival) pairs adjacent mouth angles on one microphone when a seat changes modeled visibility. It checks measured onset differences without fitting a delay to that channel.

The [beamforming check](BEAMFORMING.md) uses the same three placements and retains all channels, including modeled obstructions. It measures how well simulated steering separates two seats using the measured responses.

The [roof fit](HEADLINER_FIT.md) uses four seats to select one effective thickness and the other four to test it against the original profile and visible direct sound.

## Replay loudspeaker echoes

The [echo cancellation comparison](ECHO_REPLAY.md) replays two speech clips through the measured LS5 and LS6 responses. It keeps all 14 microphones, including four paths where the early MPV model predicts silence.

## Driving noise

After verification, [read one speed and mix a synchronized segment](../specs/noise.md#replay-a-measured-driving-condition) on the measured array. A separate [array comparison](BEAMFORMING.md#driving-noise) covers all 14 speeds. The original 30-second recordings may contain repeated excerpts. Keep these distinct from independent trials.

## 3D TDOA array registration, M13 phase-delay physics, and bounded SI sensitivity

The deterministic diagnostic module [`src/cabinrir/calibration/registration.py`](../../src/cabinrir/calibration/registration.py) (exercised offline in [`tests/test_array_registration.py`](../../tests/test_array_registration.py) and on the verified local archive via `scripts/check_hybrid_crossover.py --mcvampire-zip "$MCVAMPIRE_ZIP" --mcvampire-diagnostics --skip-base`) adds three reproducible checks without mutating any released WAV data:

### Joint 3D direct-arrival TDOA offset and LOMO cross-validation

Using sub-sample −20 dB direct-arrival onsets across all 88 mouth sweeps and 14 microphones (`estimate_direct_tdoa_offset`), variable projection removes per-source emission clocks analytically and evaluates held-out prediction by leaving each microphone out in turn (LOMO CV):

| Fit mode (88 mouths × 14 mics) | Estimated offset Δ(X, Y, Z) (mm) | Fitted *c*₀ (m/s) | Baseline LOMO med. (ms) | Fitted LOMO med. (ms) |
| --- | --- | ---: | ---: | ---: |
| Fixed *c*₀ = 343.2 m/s | (−2.9, +1.9, +52.5) | 343.20 | 0.0435 | 0.0386 |
| Joint offset + *c*₀ | (−6.1, +1.9, −28.8) | 356.81 | 0.0435 | 0.0291 |

- **Honest geometric identifiability finding**: Horizontal `(X, Y)` relative array offset is tightly constrained within `±3–6 mm`, confirming the relative `geometry.mat` layout. Because all 14 microphones sit in a nearly horizontal roof plane above the mouths, vertical `ΔZ` is strongly collinear with sound speed `c0` and onset-threshold lag. Applying the unconstrained `+52.5 mm` Z offset onto the `Z_M1 = 1.24 m` placement pushes overhead microphones outside the generic `mpv_3row` roof (`min_clearance = −13.89 mm`), whereas the feasible nominal placements `(0.635, −0.420, {1.27, 1.24, 1.21}) m` retain `5.61`, `29.25`, and `52.89 mm` clearance (`110/112`, `104/112`, `90/112` direct paths).

### Cross-frequency M13 polarity and relative group-delay mechanism

`diagnose_channel_polarity` evaluates distance-compensated leave-one-out spectral cosines across 80–8000 Hz together with a joint `(sign ∈ {+1, −1}, delay_s)` coherence fit over 140–2500 Hz across all 88 mouth sweeps:

| Band (Hz) | M13 median cosine | M13 negative sweeps | Other 13 mics median range |
| --- | ---: | ---: | --- |
| 80–140 | −0.9017 | 88/88 | +0.8342 to +0.9198 |
| 140–250 | −0.8850 | 77/88 | +0.6879 to +0.8974 |
| 250–500 | −0.6975 | 88/88 | +0.6404 to +0.7804 |
| 500–1000 | −0.5284 | 88/88 | +0.5503 to +0.7095 |
| 1000–2000 | −0.3205 | 87/88 | +0.4335 to +0.5686 |
| 2000–4000 | −0.0788 | 54/88 | +0.1519 to +0.4180 |
| 4000–8000 | +0.0120 | 41/88 | +0.0713 to +0.2643 |

- Across all 14 channels on the 88 mouth sweeps, **M13 is the sole flagged inverted and delayed channel**: `estimated_sign = −1` combined with a **`+92.9 µs` (`+2.23 samples` @ 24 kHz)** relative arrival lag (raising 140–2500 Hz distance-compensated coherence from `−0.6258` to **`+0.9620`**, matching M01–M12; M14 shows `+46.3 µs` with `+1` polarity). On the 6 built-in loudspeakers, M13 is likewise `6/6` negative across 80–500 Hz (`−0.70` to `−0.78`), while broadband 140–2500 Hz coherence is low (`0.36`) due to seat/console occlusion.
- **Physical resolution of the band-reversal paradox**: A `+92.9 µs` lag adds `360° × f × 92.9 µs` of linear phase — negligible (`< 17°`) below 500 Hz, moderate (`~60°`) near 1.8 kHz, and exceeding `90°` above 2.7 kHz (crossing back toward `0°` near 5.4 kHz). This explains why reversing M13 alone improved 140–160 Hz and 700–1800 Hz comparisons yet worsened 1700–3800 Hz in [EARLY_WINDOWS.md](EARLY_WINDOWS.md#compare-the-seven-zone-example-with-the-measured-array). Keep the released recordings unmodified unless a hardware calibration reference confirms the channel chain.

### Bounded physical-SI parameter sensitivity (`AUTOMOTIVE_SI_LIMITS`)

Evaluating every literature-sourced zone construction in `automotive_material_bounds()` (all verified strictly within `AUTOMOTIVE_SI_LIMITS`, zero unphysical parameters, zero cross-paper mixing):

- **1–8 kHz octave T60 sensitivity on occupied `mpv_3row` vs McVAMPIRE mouth medians (`[90.02, 88.77, 84.89, 82.31] ms`)**:
  - Uniform Eyring baseline RMSE is `38.90 ms`, and the best-in-bounds combination reaches only `36.24 ms` (confirming uniform-mixing Eyring cannot match high-frequency cabin T60 within physical automotive material limits).
  - Two-zone + ISO 9613-1 air attenuation drops baseline RMSE to **`11.22 ms`** (`[73.71, 91.29, 94.75, 93.90] ms`) and best-in-bounds RMSE to **`7.38 ms`** (`[84.87, 94.01, 76.97, 72.25] ms`), leaving honest band residuals of `−5.15 / +5.24 / −7.93 / −10.06 ms`.
  - Per-zone T60 sensitivity spans across `AUTOMOTIVE_SI_LIMITS`: **`headliner`** dominates 2–8 kHz (`23.47 / 30.12 / 29.67 ms` across 4 sourced constructions because it is the sole porous absorber in the upper glazing zone), **`seat_fabric`** dominates 1 kHz (`13.18 ms`), `occupant` (`1.70–5.68 ms`) and `carpet` (`0.18–2.99 ms`) contribute modestly, and glass/door/dashboard trim panels shift T60 by `< 0.1 ms`.
- **Held-out seat spatial-loss sensitivity (`700–1800 Hz`, train odd seats 1, 3, 5, 7 / test even seats 2, 4, 6, 8 across all 5 sourced `automotive_material_bounds()` profiles at `Z_M1 = 1.24 m`)**:
  - Released polarities: held-out spatial loss improves modestly from `0.6698` (default) to `0.6540` (`automotive_profile_3`, Δ = `−0.0158`).
  - Read-only M13 sign diagnostic: held-out spatial loss moves from `0.6289` to `0.5974` (Δ = `−0.0315`).
  - **Honest remaining residual**: High held-out spatial loss (`~0.60–0.65`) persists across all SI-bounded materials, confirming that unregistered V-Class window/seat geometry and unmodeled mouth radiation — not unphysical material parameters — dominate the remaining early spatial-phase discrepancy.

## Attribution and reuse

Kaspar Müller and Tobias Wolff (Cerence GmbH), 2024. *In-Car McVAMPIRE – In-Car Multichannel Varying Mouth Position Impulse Response Dataset*, V1.0. Zenodo. [doi:10.5281/zenodo.12806684](https://doi.org/10.5281/zenodo.12806684).

The dataset is licensed under [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/). When sharing the data or adaptations, credit the authors, link to the source and license, and indicate changes. Keep all downloaded files and recordings out of Git. CabinRIR's MIT license applies to the downloader.

The [offline tests](../../tests/test_download_mcvampire.py) use a synthetic ZIP and simulated responses. Run them with `python -m pytest tests/test_download_mcvampire.py`.
