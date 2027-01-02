# Simulated steering on measured minivan responses

Which simulated transfer functions help an overhead array isolate a passenger? In this test the **nearest microphone** gives the largest median improvement in signal-to-interference ratio (SIR) at **8.15 dB**. Free-space steering gives 7.77 dB. At the nominal placement the rectangular room gives 5.64 dB and the seated MPV through two reflections gives 4.90 dB. The MPV beats the box on 17 of 56 ordered seat pairs. These are frequency-domain calculations on measured impulse responses in one vehicle. The [turning test](#hold-the-beam-fixed-while-either-passenger-turns) checks what changes when the target or interferer faces another direction. [Updating the target point](#update-the-target-mouth-position) tests how much a known position helps.

These results use the released microphone signs. See [how reversing M13 changes the comparison](#how-sensitive-is-steering-to-m13-polarity) before interpreting small differences.

## Reproduce the comparison

Use the [opt-in download](IN_CAR_MCVAMPIRE.md#download-and-inspect). Then run the [offline comparison](../../scripts/archive/compare_beamforming.py) from the repository root. An optional positional argument selects another local ZIP. The command verifies its checksum before reading any recordings.

```bash
python -m pip install -e ".[geometry,solvers-cpu,calibration]"
python scripts/archive/compare_beamforming.py
```

## Fixed geometry and steering

Use the [three placements](EARLY_WINDOWS.md#placement-assumptions) of the same eight forward-facing mouth positions and 14 microphones. The nominal height of microphone 1 is 1.27 m. Lower the whole configuration by 30 and 60 mm as a sensitivity check. All models use the same coordinates at each height. Only the evaluation uses the measured audio. Keep all channels, including those with no modeled direct path.

- **Nearest** selects the microphone closest to the target acoustic point, using microphone order to break ties. This measures how much separation proximity alone can provide.
- **Free** uses the unobstructed outgoing pressure exp(−j2πfr/c₀)/(4πr) at each distance *r*, with *c*₀ = 343 m/s. This gives closer microphones more weight.
- **Box** uses [pyroomacoustics 0.11.1](../../scripts/_shoebox.py) to generate one direct, six first-order and 18 second-order images per source. Use the MPV length, shoulder width and height (3.32 × 1.60 × 1.42 m), centered about Y = 0. Apply the [CPU example's](../specs/cpu_ray_tracing.md#compare-two-hatchback-configurations) illustrative energy absorption 0.3 and scattering 0.2. Each reflection retains 0.7 × 0.8 = 0.56 specular energy. Supply 0.44 as the combined loss so the image pressure factor is √0.56 per bounce. Sum the complex pressures with the same propagation law as Free. Retain the original direct coordinates and the engine's single-precision image coordinates and gains for reflections. There is no random displacement, diffuse tail or air attenuation.
- **MPV direct**, **MPV through one** and **MPV** sum all visible paths through orders zero, one and two, respectively, using the [seated cabin and illustrative materials](EARLY_WINDOWS.md). Keep occluded channels at zero for orders without a path. Both rooms use omnidirectional devices. Geometry, occlusion and reflection coefficients all differ between Box and MPV.

## Evaluate all ordered seat pairs

Take the complete 85 ms, 24 kHz measurements and 80 ms, 16 kHz early responses. Zero-pad each to 100 ms at its own rate to evaluate 500–4000 Hz in 10 Hz steps. The [shared calculation](../../scripts/_steering/weights.py) samples the spectra at 351 frequencies. It adds no information to either record.

For each target *t* and frequency *f*, normalize the modeled complex pressure vector *a* across microphones to unit Euclidean norm. Apply the conjugate weights to the measured vector *M* for each seat *s*. Assume independent sources with flat power across the selected bins. Sum powers before converting to decibels. Use the **mean microphone power** for each source as the reference.

```text
w_t(f)  = a_t(f) / ‖a_t(f)‖₂
P_ts    = Σ_f |w_t(f)ᴴ M_s(f)|²
B_s     = Σ_f ‖M_s(f)‖₂² / 14
G_ts    = 10 log₁₀(P_ts / B_s)
ΔSIR_ti = G_tt − G_ti      for i ≠ t
```

This comparison preserves relative microphone phase. A common delay, including the early response's 15 ms filter latency, cancels from the output powers. A single gain applied to an entire measured sweep cancels against its reference. Unit norm bounds the gain at 10 log₁₀(14) ≈ 11.46 dB and allows target distortion. Missing steering vectors, silent seats and exact broadband nulls stop the report.

## Results

**Target** is median *G*ₜₜ across eight seats. **ΔSIR** is the median change over all 56 ordered target and interferer pairs. **Positive** counts improvements relative to the array power reference.

| Mic 1 Z (m) | Steering | Target (dB) | ΔSIR (dB) | Positive |
| --- | --- | ---: | ---: | ---: |
| 1.27 | Nearest | +5.78 | +8.15 | 56/56 |
| 1.27 | Free | +8.26 | +7.77 | 56/56 |
| 1.27 | Box | +6.60 | +5.64 | 56/56 |
| 1.27 | MPV direct | +8.26 | +7.77 | 56/56 |
| 1.27 | MPV through one | +6.90 | +5.99 | 56/56 |
| 1.27 | MPV | +6.14 | +4.90 | 56/56 |
| 1.24 | Nearest | +5.78 | +8.15 | 56/56 |
| 1.24 | Free | +8.26 | +7.77 | 56/56 |
| 1.24 | Box | +6.30 | +5.40 | 56/56 |
| 1.24 | MPV direct | +8.33 | +7.71 | 56/56 |
| 1.24 | MPV through one | +5.99 | +5.60 | 56/56 |
| 1.24 | MPV | +5.66 | +4.75 | 56/56 |
| 1.21 | Nearest | +5.78 | +8.15 | 56/56 |
| 1.21 | Free | +8.26 | +7.77 | 56/56 |
| 1.21 | Box | +6.67 | +5.63 | 56/56 |
| 1.21 | MPV direct | +8.48 | +7.68 | 56/56 |
| 1.21 | MPV through one | +6.67 | +5.90 | 56/56 |
| 1.21 | MPV | +6.55 | +5.64 | 56/56 |

**Median** below uses paired differences in ΔSIR for the same two seats. **Better** counts improvements. For both tables, changes within 10⁻¹⁰ dB of zero count as ties to exclude numerical roundoff. The last column gives each target’s median over its seven interferers, in [seat order](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates).

| Mic 1 Z (m) | MPV minus | Median (dB) | Better | By target seat (dB) |
| --- | --- | ---: | ---: | --- |
| 1.27 | Nearest | -3.22 | 1/56 | -1.37, -1.39, -2.94, -4.90, -4.48, -4.02, -3.93, -3.45 |
| 1.27 | Free | -2.34 | 6/56 | +0.29, -0.65, -2.42, -2.07, -3.00, -3.71, -2.78, -3.23 |
| 1.27 | Box | -0.80 | 17/56 | +1.81, +0.94, -0.88, -1.25, -1.05, -1.67, -1.81, -1.09 |
| 1.24 | Nearest | -3.89 | 0/56 | -3.80, -4.17, -2.37, -3.69, -4.57, -4.16, -3.98, -2.69 |
| 1.24 | Free | -2.83 | 0/56 | -2.97, -3.43, -1.85, -2.47, -1.94, -3.60, -3.22, -2.38 |
| 1.24 | Box | -0.67 | 13/56 | -0.71, -0.80, -0.26, -0.70, -0.88, -1.07, -1.81, +0.01 |
| 1.21 | Nearest | -3.71 | 0/56 | -2.82, -2.53, -1.99, -3.70, -3.72, -4.11, -4.21, -3.75 |
| 1.21 | Free | -2.31 | 1/56 | -1.97, -2.30, -1.51, -2.20, -2.08, -3.58, -3.44, -3.02 |
| 1.21 | Box | -0.51 | 19/56 | +0.21, +0.14, +0.08, -0.71, -0.80, -0.71, -1.55, -0.86 |

At 1.21 m, comparing the two medians alone suggests a 0.01 dB advantage for MPV. Within pairs the median difference is −0.51 dB. Each target shares measurements across the seven interferers, so these are correlated comparisons.

Adding second reflections brought the [early energy ratios](EARLY_WINDOWS.md) closer to the measurements on most visible paths. Here the median ΔSIR falls at all three placements when adding the second order. The energy and spatial tests answer different questions and use different path selections. The spatial test depends on relative phase and level across every microphone. It cannot identify which reflections are inaccurate, establish causal beamformer performance, or predict speech recognition or training gains. The true registration, directivity and installed materials remain uncertain. No calibrated hybrid response enters this calculation.

## Driving noise

The ranking changes with the interfering signal. For example, at 100 km/h free-space steering improves the signal-to-noise ratio (SNR) by a median **5.99 dB** against the mean microphone power. Selecting the nearest microphone gives **5.58 dB**. The order of these two methods reverses for competition between passengers in the previous test.

Use the same environment and verified V1.0 archive. Run `python scripts/archive/compare_driving_noise.py` or pass the local ZIP as its sole argument. The [script](../../scripts/archive/compare_driving_noise.py) uses the **same six steering rules** at the nominal 1.27 m placement. All eight target seats use the same noise recording for a given speed. The filters use no measured noise statistics.

1. Read each speed separately at 24 kHz. The 0 km/h case has the combustion engine running. The authors removed strong transients and sometimes repeated shorter clips with crossfades to reach 30 seconds (Section 1.2). Treat the blocks as parts of one edited recording.
2. Divide each recording into 300 non-overlapping 100 ms blocks. Apply the same symmetric 2400-sample Hann window to all microphones. Evaluate the same 351 bins from 500 through 4000 Hz. Preserve phase, channel levels and relative block energies.
3. For each target weight vector, sum squared output magnitudes over blocks and frequencies. Divide by the mean of the 14 microphone powers summed over the same samples and convert to dB. Subtract this noise gain from the measured target gain *G*ₜₜ above to obtain ΔSNR. Any constant scaling of the entire noise file cancels. The target retains the flat source spectrum assumed above.

Entries are median ΔSNR over the eight seats in dB. **MPV − Box** uses within-seat differences. **Better** counts seats where MPV improves more than Box.

| km/h | Nearest | Free | Box | MPV direct | MPV through one | MPV | MPV − Box | Better |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | +5.94 | +5.85 | +4.41 | +5.85 | +4.06 | +3.44 | -1.48 | 2/8 |
| 30 | +5.79 | +5.43 | +3.83 | +5.47 | +4.04 | +3.34 | -1.10 | 2/8 |
| 40 | +5.82 | +5.59 | +4.03 | +5.63 | +4.33 | +3.51 | -0.83 | 2/8 |
| 50 | +5.83 | +5.77 | +4.05 | +5.77 | +4.18 | +3.58 | -0.41 | 3/8 |
| 60 | +5.90 | +5.64 | +3.91 | +5.64 | +4.36 | +3.48 | -0.43 | 2/8 |
| 70 | +5.82 | +5.73 | +4.03 | +5.73 | +4.50 | +3.60 | -0.38 | 3/8 |
| 80 | +5.63 | +5.92 | +4.23 | +5.92 | +4.39 | +3.68 | -0.16 | 3/8 |
| 90 | +5.49 | +5.88 | +4.12 | +5.88 | +4.34 | +3.58 | -0.22 | 3/8 |
| 100 | +5.58 | +5.99 | +4.26 | +5.99 | +4.31 | +3.67 | -0.32 | 2/8 |
| 110 | +5.66 | +5.72 | +4.10 | +5.72 | +4.19 | +3.61 | -0.43 | 2/8 |
| 120 | +5.72 | +6.02 | +4.13 | +6.02 | +4.37 | +3.82 | -0.15 | 3/8 |
| 130 | +5.67 | +5.98 | +4.06 | +5.98 | +4.42 | +3.62 | -0.23 | 3/8 |
| 140 | +5.66 | +6.05 | +4.05 | +6.05 | +4.44 | +3.65 | -0.31 | 3/8 |
| 150 | +5.68 | +6.04 | +4.18 | +6.04 | +4.50 | +3.78 | -0.15 | 4/8 |

The paired MPV difference stays negative at every speed. Each row describes the spatial filtering of that particular recording. The normalization removes absolute noise level, so comparing rows cannot estimate how loud the vehicle gets. These calculations neither mix speech nor model adaptation. A [separate example](../specs/noise.md#replay-a-measured-driving-condition) applies a gain and a seeded offset to an actual time-domain mix.

## How sensitive is steering to M13 polarity?

**Nearest still gives the largest median ΔSIR when M13 changes sign.** MPV gains on 42 of 56 passenger pairs, but its median remains below Box. This test uses the [M13 polarity hypothesis](IN_CAR_MCVAMPIRE.md#does-m13-have-the-same-relative-polarity) from the same vehicle. The [original results](#results) and default commands keep the released signs.

Run the comparison with the [same dependencies and verified archive](#reproduce-the-comparison).

```bash
python scripts/archive/compare_driving_noise.py --polarity
```

Keep the nominal 1.27 m placement, the four sets of model weights and all 351 bins at 500–4000 Hz fixed. Multiply WAV channel 13 by −1 in copies of the eight forward mouth spectra and every synchronized noise block. This preserves timing and mean microphone power, the reference for both ratios. Nearest uses only one channel, so even if it selects M13 the sign cancels when computing power. Reversing the same channel in both observations and weights would also leave every beam unchanged. The [offline tests](../../tests/test_driving_noise.py) check both cases.

**Released** and **M13 reversed** are medians over 56 ordered seat pairs for ΔSIR and 112 target and speed combinations for ΔSNR (eight targets at all 14 speeds). **Paired** takes the median after subtracting released from reversed on each task. **Better** counts increases above 10⁻¹⁰ dB. S3–S5 give each second-row target's median difference across seven interferers or 14 speeds.

| ΔSIR (dB) | Released | M13 reversed | Paired | Better | S3 | S4 | S5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest | +8.15 | +8.15 | +0.00 | 0/56 | +0.00 | +0.00 | +0.00 |
| Free | +7.77 | +7.91 | +0.25 | 40/56 | -0.04 | -0.25 | +0.35 |
| Box | +5.64 | +5.63 | +0.02 | 30/56 | -0.19 | -0.25 | +0.12 |
| MPV | +4.90 | +5.28 | +0.16 | 42/56 | +0.15 | +0.04 | +0.58 |

| ΔSNR (dB) | Released | M13 reversed | Paired | Better | S3 | S4 | S5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest | +5.70 | +5.70 | +0.00 | 0/112 | +0.00 | +0.00 | +0.00 |
| Free | +5.81 | +5.63 | +0.17 | 75/112 | -0.46 | -0.50 | -0.16 |
| Box | +4.14 | +3.99 | +0.04 | 64/112 | -0.17 | -0.44 | +0.20 |
| MPV | +3.55 | +3.74 | +0.19 | 95/112 | +0.00 | -0.01 | +0.42 |

For Free, the median ΔSNR falls by 0.18 dB even though the typical paired change is positive. All three second-row targets have negative paired medians. These comparisons share mouth responses and edited noise recordings. This post hoc check cannot establish the recording chain's polarity or predict speech intelligibility.

## Band-limited wave steering

Use the [pinned CPU environment](../specs/pffdtd_scene.md#run-the-cpu-reference) and the same local ZIP and CabinRIR extras as above. Set `trial` to the directory containing the separate interpreter and the PFFDTD checkout. The [comparison script](../../scripts/archive/compare_wave_steering.py) defaults to 10 points per wavelength (PPW). The following command runs both resolutions, **nine excitations each**. These CPU simulations can take tens of minutes. Put an optional ZIP path before `--ppw`.

```bash
export CABINRIR_PFFDTD_TRIAL="$trial"
python scripts/archive/compare_wave_steering.py --ppw 10 12
```

Use the [one placement that cleared both grids](VEHICLE_CHECKS.md#check-all-mouth-positions-against-the-wave-grid). Translate all points together by (0.635, −0.420, 1.210) m. Keep the seats in the MPV and leave out occupants. Set *c*₀ = 343.2 m/s to match PFFDTD at 20 °C. Recompute **every** control at this placement and sound speed. Use only 500–1800 Hz in 10 Hz steps (131 bins) and the same power normalization and tie tolerance as above. The wider results use different conditions.

For each 2 kHz Cartesian grid, excite M1 once and record the eight forward-facing mouth positions. Then excite each mouth separately and record all 14 microphone positions. Only the forward runs supply weights. The [wave adapter](../specs/pffdtd_scene.md#run-a-band-limited-impulse) checks energy balance and decay after the drive. Each pair of 16 and 48 kHz records comes from one native solve. Both output clocks and the 16 kHz early control include 15 ms latency in the 80 ms record, leaving about 65 ms after emission. Keep the entire 85 ms measured sweep.

The numerical checks use the largest final energy fraction across nine excitations. For each clock, report the maximum relative L2 difference between the M1 forward and reverse waveforms across all eight seats, using the forward waveform as the denominator. The native comparison includes the interpolation lookahead. The last column compares the same 56 ordered pairs at the two output rates.

| Cartesian PPW | Max final energy fraction | Max relative M1 L2 error (native, 16, 48 kHz) | Max absolute ΔSIR change across clocks (dB) |
| ---: | ---: | --- | ---: |
| 10 | 3.745e-04 | 3.43e-14, 3.30e-14, 3.30e-14 | 4.447e-05 |
| 12 | 3.636e-04 | 2.77e-14, 2.67e-14, 2.67e-14 | 8.383e-05 |

**Target** and **ΔSIR** are the medians over eight targets and 56 pairs respectively. All models improve separation relative to mean microphone power on every pair. The nearest microphone gives the largest median improvement.

| Steering | Target (dB) | ΔSIR (dB) | Positive |
| --- | ---: | ---: | ---: |
| Nearest | +5.27 | +8.45 | 56/56 |
| Free | +8.43 | +6.74 | 56/56 |
| Box | +7.12 | +4.96 | 56/56 |
| MPV direct | +8.58 | +7.11 | 56/56 |
| MPV through one | +5.75 | +4.47 | 56/56 |
| MPV | +6.06 | +4.79 | 56/56 |
| Wave 10 at 16 kHz | +5.85 | +4.44 | 56/56 |
| Wave 10 at 48 kHz | +5.85 | +4.44 | 56/56 |
| Wave 12 at 16 kHz | +5.91 | +4.15 | 56/56 |
| Wave 12 at 48 kHz | +5.91 | +4.15 | 56/56 |

Subtract the named control from wave ΔSIR on each pair at 16 kHz. Report the median signed difference, largest absolute difference and number of improvements. The last column gives the median difference for each target in seat order. The last row compares the two grids.

| PPW | Wave at 16 kHz minus | Median (dB) | Max absolute (dB) | Better | By target seat (dB) |
| ---: | --- | ---: | ---: | ---: | --- |
| 10 | Nearest | -3.62 | 7.06 | 0/56 | -4.41, -4.21, -2.92, -6.37, -3.55, -2.58, -3.83, -3.15 |
| 10 | Free | -2.60 | 5.30 | 2/56 | -3.06, -3.14, -1.62, -1.27, -1.77, -2.54, -3.22, -2.88 |
| 10 | Box | -1.25 | 3.31 | 5/56 | -0.43, -1.67, -1.37, -0.34, -0.63, -1.15, -1.66, -1.56 |
| 10 | MPV | -0.06 | 1.98 | 26/56 | -0.33, -0.33, -0.08, -0.02, -0.27, +0.52, -0.21, +0.35 |
| 12 | Nearest | -3.52 | 7.44 | 0/56 | -4.82, -4.29, -3.18, -5.90, -3.59, -2.46, -3.38, -2.24 |
| 12 | Free | -2.47 | 5.41 | 1/56 | -3.97, -2.88, -1.98, -1.15, -1.70, -2.55, -3.07, -2.20 |
| 12 | Box | -1.24 | 3.42 | 6/56 | -1.29, -1.25, -1.73, -0.22, -0.97, -1.03, -1.65, -1.23 |
| 12 | MPV | -0.22 | 1.89 | 25/56 | -0.87, -0.23, -0.41, +0.24, -0.48, +0.18, +0.24, +0.68 |
| 12 | Wave 10 at 16 kHz | -0.05 | 1.52 | 27/56 | -0.86, +0.05, -0.29, +0.12, -0.05, -0.11, +0.23, +0.33 |

Wave steering beats Box on only 5 of 56 pairs at 10 PPW and 6 at 12 PPW. Neither grid beats the nearest microphone on any pair. For the change from 10 to 12 PPW, the median paired difference is −0.05 dB. One pair changes by 1.52 dB. The output clock changes ΔSIR by less than 0.0001 dB on either grid. Agreement across output clocks cannot establish spatial convergence.

The early model discounts specular energy by the assumed scattering fraction at each bounce. The wave model uses the fitted passive impedance alone. Reflection order, finite windows, numerical propagation and surface treatment can all affect these comparisons. The assumed placement, omnidirectional devices and illustrative materials limit what one can infer about a real vehicle.

## Wave and early steering through the crossover

At both resolutions the combined response beat Box on **19 of 56 ordered seat pairs**. The median paired difference was **−0.40 dB**. The nearest microphone outperformed the combined response on every pair. Treat this as an experimental steering comparison. Individual channels can nearly cancel where the two solvers overlap.

Use the [same archive, isolated engine and placement](#band-limited-wave-steering). The `--hybrid` option runs nine wave excitations per grid and renders the geometric paths at both output rates. This command also accepts a local ZIP before the flags.

```bash
export CABINRIR_PFFDTD_TRIAL="$trial"
python scripts/archive/compare_wave_steering.py --ppw 10 12 --hybrid
```

1. Keep microphone 1 at 1.21 m, *c*₀ = 343.2 m/s, seats installed and occupants absent. Use the same illustrative profile and omnidirectional points throughout. Render the visible direct and first two reflection orders. For the M1 reciprocity check, exchange the geometric endpoints and compute the paths again.
2. Both branches contain 80 ms of pressure weights with 15 ms filter latency. Use the [1500 Hz crossover](../specs/crossover.md) with the known zero clock offset and no fitted levels. A [separate two-probe test](../specs/crossover.md#cross-a-direct-path-and-one-reflection) shows how an apparent lag on one path can mislead the alignment of another. Keep the complete 96 ms convolution including 23 ms of common latency.
3. Check native wave reciprocity, both output clocks and both combined M1 responses. Require the relative waveform error to stay below 0.01 for every seat. Keep forward pressure for scoring. As in the [full comparison](#evaluate-all-ordered-seat-pairs), evaluate 500–4000 Hz at 10 Hz intervals. Recompute all controls for the new placement and sound speed.

### Check the overlap before scoring

The [overlap check](../../scripts/_steering/overlap.py) uses only simulated pressure. Zero-pad to one second on each output clock. Let *u* and *v* be the wave and early spectra multiplied by their respective complex FIR responses. Verify the full output spectrum against *u* + *v* to within 10⁻¹¹ times the maximum of |*u*| + |*v*| on each channel.

Sample 1200–1800 Hz at 1 Hz intervals. The table reports the most destructive addition relative to the constructive upper bound. Use absolute values on individual channels and Euclidean norms across all 14 microphones for the array. For consecutive bins, report the largest absolute array level change and the largest angle between unit steering vectors *w*. Removing a common phase leaves the relative microphone phases intact.

```text
Cancellation (dB) = 20 log₁₀(‖u + v‖ / (‖u‖ + ‖v‖))
Array level (dB)  = 20 log₁₀ ‖u + v‖
Steering angle    = arccos |w(f)ᴴ w(f + 1 Hz)|
```

| PPW | Rate (Hz) | Hybrid M1 error | Channel min (dB) | Array min (dB) | Array step (dB) | Steering step (°) | Worst channel |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 16000 | 2.297e-14 | -35.1262 | -1.6955 | 0.1514 | 2.9159 | S4 M4 1443 Hz |
| 10 | 48000 | 2.299e-14 | -35.1469 | -1.6951 | 0.1516 | 2.9157 | S4 M4 1443 Hz |
| 12 | 16000 | 1.305e-14 | -21.5569 | -1.4973 | 0.2006 | 2.8274 | S3 M4 1442 Hz |
| 12 | 48000 | 1.306e-14 | -21.5668 | -1.4976 | 0.2004 | 2.8271 | S3 M4 1442 Hz |

Both grids show strong cancellation at microphone 4. The worst seat changes with resolution. A stable array norm can hide this effect on one channel. The minima and steps describe the sampled spectra. Finite windows, multipath, the two-reflection limit, grid errors and different scattering treatments can all affect them. The results leave the accuracy of the physical crossover open.

### Steering results

Median gains use all eight targets and all 56 ordered pairs. The largest absolute change in ΔSIR between the two output clocks is 1.017 × 10⁻⁵ dB at 10 PPW and 1.758 × 10⁻⁵ dB at 12 PPW. Each grid uses one set of native wave responses for both clocks.

| Steering | Target (dB) | ΔSIR (dB) | Positive |
| --- | ---: | ---: | ---: |
| Nearest | +5.78 | +8.15 | 56/56 |
| Free | +8.26 | +7.76 | 56/56 |
| Box | +6.67 | +5.63 | 56/56 |
| MPV direct | +8.48 | +7.67 | 56/56 |
| MPV through one | +6.67 | +5.90 | 56/56 |
| MPV | +6.55 | +5.62 | 56/56 |
| Hybrid 10 at 16 kHz | +6.52 | +5.48 | 56/56 |
| Hybrid 10 at 48 kHz | +6.52 | +5.48 | 56/56 |
| Hybrid 12 at 16 kHz | +6.52 | +5.43 | 56/56 |
| Hybrid 12 at 48 kHz | +6.52 | +5.43 | 56/56 |

For each 16 kHz hybrid, subtract the named control **within each pair** before summarizing. Only the last row changes grid resolution while keeping the steering rule fixed.

| PPW | Hybrid at 16 kHz minus | Median (dB) | Max absolute (dB) | Better | By target seat (dB) |
| ---: | --- | ---: | ---: | ---: | --- |
| 10 | Nearest | -3.53 | 7.48 | 0/56 | -2.74, -2.37, -2.05, -3.76, -3.70, -3.98, -3.98, -3.43 |
| 10 | Free | -2.27 | 5.91 | 1/56 | -1.96, -2.16, -1.71, -2.68, -2.16, -3.14, -3.16, -3.00 |
| 10 | Box | -0.40 | 2.70 | 19/56 | +0.28, +0.27, -0.09, -0.77, -1.11, -0.74, -1.23, -0.89 |
| 10 | MPV | +0.01 | 0.73 | 29/56 | -0.01, +0.15, -0.07, -0.13, -0.08, +0.32, +0.26, +0.17 |
| 12 | Nearest | -3.58 | 7.61 | 0/56 | -2.87, -2.43, -2.02, -3.79, -3.64, -4.12, -3.92, -3.26 |
| 12 | Free | -2.27 | 5.81 | 0/56 | -2.09, -2.08, -1.72, -2.62, -2.10, -3.16, -3.16, -2.88 |
| 12 | Box | -0.40 | 2.52 | 19/56 | +0.12, +0.20, +0.06, -0.77, -1.05, -0.81, -1.23, -0.75 |
| 12 | MPV | -0.03 | 0.72 | 27/56 | -0.10, +0.13, -0.04, -0.13, -0.02, +0.26, +0.25, +0.22 |
| 12 | Hybrid 10 at 16 kHz | -0.00 | 0.24 | 24/56 | -0.13, -0.03, +0.03, -0.00, +0.06, -0.06, -0.00, +0.05 |

The hybrid falls behind Box at both resolutions. Its median paired difference against geometric MPV steering changes sign between grids. Moving from 10 to 12 PPW changes one pair by 0.24 dB. The [wave-only scores](#band-limited-wave-steering) use a narrower band, so comparing their medians directly would also change the evaluation frequencies. This test uses measured transfer functions from one array. Live speech, directional devices, measured mounting and a calibrated high-frequency tail remain open.

### Compare the measured array at the crossover

At both grids **Hybrid comes closer than Box at only two seats**. The direct paths alone give a smaller loss at every seat. This comparison needs no interferer. Add `--spatial` to the same run to reuse its forward fields and obtain all eight seat values.

```bash
python scripts/archive/compare_wave_steering.py --hybrid --spatial --ppw 10 12
```

For each forward mouth, compare all 14 complex pressures with the measured vector at each of 61 frequencies from 1200 to 1800 Hz inclusive, 10 Hz apart. Use the complete Wave trace before the crossover filters and the combined Hybrid trace after convolution. For predicted vector *a* and measurement *m*, the [spatial loss](../../src/cabinrir/calibration/spatial.py) is the minimum of ‖*m* − *a x*‖² / ‖*m*‖² over one complex scalar *x* per bin. An independent complex least-squares calculation gives the same seat values to six decimals. Average equally over bins, then seats. Lower is better. Count a win for a seat if loss falls by more than 10⁻¹⁰.

| Model at 16 kHz | Mean loss | Beats MPV | Beats Box | Largest absolute seat change at 48 kHz |
| --- | ---: | ---: | ---: | ---: |
| Free | 0.552775 | 8/8 | 8/8 | — |
| Box | 0.657541 | 6/8 | 0/8 | — |
| MPV direct | 0.551522 | 8/8 | 8/8 | — |
| MPV | 0.699639 | 0/8 | 2/8 | 3.021e-09 |
| Wave 10 | 0.707612 | 4/8 | 2/8 | 6.026e-07 |
| Hybrid 10 | 0.693393 | 4/8 | 2/8 | 3.370e-07 |
| Wave 12 | 0.705957 | 3/8 | 2/8 | 1.434e-06 |
| Hybrid 12 | 0.692748 | 3/8 | 2/8 | 9.441e-07 |

Free and Box use analytic spectra. The MPV direct control uses the visible direct paths at 16 kHz. MPV includes both reflection orders. Moving from 10 to 12 PPW changes the first seat's Hybrid loss from 0.715606 to 0.750005, crossing MPV at 0.748937. This difference far exceeds the output clock effect. A common gain or delay cancels in each bin, so this score cannot verify absolute level or arrival time. Keep it separate from the paired broadband SIR results above.

## Hold the beam fixed while either passenger turns

Run the [hybrid command](#wave-and-early-steering-through-the-crossover) with a fresh CSV path. This adds no wave excitations. Keep the terminal report with the CSV for attribution, placement, frequency band and solver diagnostics.

```bash
export CABINRIR_PFFDTD_TRIAL="$trial"
python scripts/archive/compare_wave_steering.py --ppw 10 --hybrid --yaw-csv scores.csv
```

Keep all six controls and both hybrid output clocks at the same forward steering positions, microphone 1 height 1.21 m and sound speed 343.2 m/s. No beam uses a measured response to choose weights. The 14-channel measurements provide eleven signed mouth angles per seat. Zero faces forward and positive angles turn left in the authors' convention. Pair the angles independently for different seats, including when both angles are equal.

For target *t* at angle *a* and interferer *i* at angle *b*, compute `G_tt(a) − G_ti(b)` with the [same integrated powers](#evaluate-all-ordered-seat-pairs). Use the fixed beam for *t* in both terms. The [scorer](../../scripts/_steering/yaw.py) computes each beam's gain on each sweep once. Every CSV row identifies both seats (1–8), their angles in degrees and ΔSIR in dB for each method. Without `--hybrid` the same option scores only the wave comparison band of 500–1800 Hz.

The table uses 500–4000 Hz and the 16 kHz hybrid. Median gains use all rows in each group. Subtract Box within each row before taking the median difference. Count wins only for differences above 10⁻¹⁰ dB.

| Turned | Tasks | Nearest | Free | Box | MPV | Hybrid | Hybrid − Box | Beats Box | Beats Nearest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Neither | 56 | +8.15 | +7.76 | +5.63 | +5.62 | +5.48 | -0.40 | 19 | 0 |
| Target | 560 | +7.99 | +5.84 | +4.47 | +4.24 | +4.22 | -0.21 | 239 | 3 |
| Interferer | 560 | +8.56 | +7.72 | +5.74 | +5.60 | +5.68 | -0.43 | 191 | 27 |
| Both | 5600 | +8.02 | +5.92 | +4.40 | +4.25 | +4.26 | -0.16 | 2459 | 187 |

**The target turn matters more for this fixed hybrid beam.** Relative to each seat pair's own forward result, the median change is −1.29 dB when only the target turns, −0.03 dB when only the interferer turns and −1.18 dB when both turn. The 16 and 48 kHz hybrid scores differ by at most 0.000019 dB over all cases.

With both turned, Hybrid improves SIR in 5249 of 5600 cases and Nearest in 5503. The lowest Hybrid result is −2.27 dB for target seat 5 at +45° against seat 4 at −30°. The largest loss against Box is 3.11 dB at seat 8 (−60°) against seat 1 (−15°). Hybrid occasionally beats Nearest once a mouth turns, but its median paired difference against Box remains negative in every group.

The 6776 rows reuse **88 sweeps from one vehicle**. Each source was measured separately. The mouth reference point moves with yaw on a 70 mm radius. These results combine that motion with directional radiation and cabin reflections. They cannot isolate a source pattern, establish performance on simultaneous speech or predict word error rate.

## Update the target mouth position

**Knowing the position helped Free in 540 of 560 target–interferer comparisons.** Recomputing just the free-space phase gave a paired median improvement of 1.59 dB. Updating just the magnitude gave −0.01 dB. Updating the target point also helped the two-reflection MPV in 469 comparisons. Adding reflections to matched MPV direct reduced the paired median score by 2.59 dB.

Use the [same verified archive and extras](#reproduce-the-comparison). The optional mode needs no wave installation.

```bash
python scripts/archive/compare_beamforming.py --target-position
python -m pytest tests/test_steering_yaw.py
```

Use microphone 1 at 1.21 m, sound speed 343.2 m/s and the [same 500–4000 Hz scoring rule](#evaluate-all-ordered-seat-pairs) as the fixed hybrid comparison. Keep the physical array and the translation from eight mouth centers unchanged. For each seat, order the acoustic points and measured sweeps together by [signed angle](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates). Use the recorded unit vector to move each point 70 mm from its center. Compare three omnidirectional steering calculations for the **same** measured target at angle *a* and interferer at 0°.

- **Fixed** uses the target point at 0°. **Matched** uses the point at *a*. **Reversed** uses the point at −*a*, preserving the fore-aft position while reversing the lateral shift.
- The target beam acts on both measured sources. The measured waveforms never enter the steering calculation. For the two Free controls, update only the named part of each complex pressure and keep the other part at its forward value before normalization.
- Check all 56 forward cases for equality. Summarize the remaining 56 ordered pairs × 10 nonzero target angles. The first three columns give median ΔSIR. Take differences within each task before the median. Count differences within 10⁻¹⁰ dB as ties. Losses compare Matched with Fixed. The last column always uses **fixed** Nearest as the opponent.

| Steering | Fixed | Matched | Reversed | Matched − fixed | Beats fixed | Losses | Matched − reversed | Beats reversed | Beats fixed Nearest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest | +7.99 | +8.01 | +7.83 | +0.00 | 37 | 26 | +0.00 | 91 | 37 |
| Free | +5.84 | +7.37 | +5.50 | +1.51 | 540 | 20 | +1.69 | 559 | 189 |
| Box | +4.47 | +5.39 | +3.88 | +1.02 | 493 | 67 | +1.35 | 535 | 66 |
| MPV direct | +6.24 | +7.54 | +5.85 | +1.60 | 530 | 30 | +1.74 | 544 | 233 |
| MPV through one | +4.85 | +5.86 | +4.87 | +0.99 | 480 | 80 | +1.17 | 459 | 76 |
| MPV | +4.24 | +5.43 | +4.40 | +1.00 | 469 | 91 | +1.18 | 466 | 51 |
| Free phase only | +5.84 | +7.23 | +5.52 | +1.59 | 543 | 17 | +1.58 | 555 | 186 |
| Free level only | +5.84 | +5.90 | +5.67 | -0.01 | 268 | 292 | +0.05 | 326 | 35 |

The nearest microphone changed at just 9 of 80 turned target positions. Free with the matched point beat fixed Nearest on 189 tasks. The two-reflection MPV beat it on 51. Although matched MPV and Box have similar overall medians, their paired difference (MPV minus Box) has a median of −0.28 dB with 214 wins for MPV. Against matched MPV direct, adding up to two reflections gave −2.59 dB with only 3 wins.

These tasks reuse the same 88 measured sweeps. Each of the 80 turned target sweeps appears against seven different interferers. The angles are known and the imposed translation is approximate. The result tests position information with the existing illustrative reflections. It cannot estimate a mouth pattern, separate registration error from material error, or establish performance for a tracker, a hybrid solver or simultaneous speech.

## Which first reflections affect steering?

**Omitting the side and rear glass group helped in 529 of 560 comparisons.** The same omission lowered target gain on a synthetic array exactly matched to the full first-order field. This identifies a sensitive group of paths. It does not tell us to reduce glass reflectivity.

Use the [known mouth positions](#update-the-target-mouth-position) with the same optional extras and verified archive. Run from the repository root. An optional positional argument selects a local ZIP.

```bash
python scripts/archive/check_steering_surfaces.py
python -m pytest tests/test_steering_surfaces.py
```

The [surface check](../../scripts/archive/check_steering_surfaces.py) uses the seated MPV at the same 1.21 m placement. Evaluate the complex point pressures directly at the 351 scoring frequencies. Keep the direct path if visible. Add all first reflections **coherently** by surface tag. For each row remove the named pressure term from the sum, then normalize again at each frequency. The shape, occlusion, losses of all retained paths and measured waveforms stay fixed. The first row keeps only the direct field.

As a cross-check, compare the direct and full first-order arrays with the 16 kHz finite impulses used for the position test. Apply the common 15 ms synthesis delay to the point spectra first. The relative L₂ differences over all 88 positions, microphones and frequencies were 2.93 × 10⁻⁶ and 2.62 × 10⁻⁶ respectively. The largest absolute change in matched-position ΔSIR was below 0.000001 dB.

| Omitted | Exposed | Target dB | Up | Interferer dB | Down | ΔSIR dB | Better | Worse | Matched target dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All reflections | 80 | +1.563 | 80 | -0.471 | 395 | +2.091 | 557 | 3 | -2.197 |
| carpet | 11 | +0.000 | 9 | +0.000 | 43 | +0.000 | 52 | 25 | +0.000 |
| dashboard_trim | 40 | +0.000 | 20 | +0.000 | 140 | +0.000 | 155 | 125 | -0.011 |
| glass_side_rear | 80 | +0.743 | 78 | -0.200 | 363 | +0.955 | 529 | 31 | -1.028 |
| glass_windshield | 80 | +0.098 | 51 | +0.006 | 276 | +0.040 | 319 | 241 | -0.162 |
| headliner | 80 | +0.233 | 63 | +0.018 | 264 | +0.182 | 369 | 191 | -0.585 |
| seat_fabric | 80 | -0.004 | 37 | +0.012 | 230 | -0.014 | 233 | 327 | -0.012 |

- **Exposed** counts turned target positions where at least one steering entry changes. **Target** is the median change in target gain over all 80 turned positions. **Up** counts increases.
- **Interferer** gives the median change in interferer gain. **Down** counts decreases. Subtract each change from the target change in the same task before taking the median **ΔSIR** change. These columns cover 560 comparisons. All changes use the complete first-order model as the baseline. Count wins and losses beyond 10⁻¹⁰ dB and include ties in the medians.
- **Matched target** replaces measured target pressure with the full simulated field. The original unit-norm beam then maximizes target output by Cauchy–Schwarz. Removing a group can only maintain or lower target gain. This column tests the calculation on synthetic data.

The carpet affects only 11 target positions, so a zero median can hide changes. The side and rear glazing affects all 80. Its omission raises target gain on 78 and lowers interferer gain in 363 comparisons. The headliner has the next largest median ΔSIR increase. The rows cannot be added because the paths interact and the beam is normalized again after each omission.

The [side-window timing check](EARLY_WINDOWS.md#can-the-side-windows-be-identified-by-timing) finds competing two-bounce paths within 0.5 ms for 1121 of 1122 predictions across the three placements. The generic MPV has [unverified glass dimensions](VEHICLE_CHECKS.md#gm-ux-van-glass-projections) relative to the measured vehicle. The [glazing transmission studies](https://github.com/KasenDing/CabinRIR/issues/4#issuecomment-8242673659) cannot supply cabin-side phase. The shared tag combines side and rear windows. This check cannot separate those panels, vehicle registration, source radiation or material errors.

## Data credit

Kaspar Müller and Tobias Wolff (Cerence GmbH), 2024. [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed coordinates, evaluated spectra and calculated gains using simulated steering weights, first on forward sweeps and then on all measured mouth angles. We also windowed the 14 driving-noise files and compared their spatially filtered powers. See the [reuse notes](IN_CAR_MCVAMPIRE.md#attribution-and-reuse).
