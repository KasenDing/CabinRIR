# Simulated steering on measured minivan responses

Which simulated transfer functions help an overhead array isolate a passenger? In this test the **nearest microphone** gives the largest median improvement in signal-to-interference ratio (SIR) at **8.15 dB**. Free-space steering gives 7.77 dB. At the nominal placement the rectangular room gives 5.64 dB and the seated MPV through two reflections gives 4.90 dB. The MPV beats the box on 17 of 56 ordered seat pairs. These are frequency-domain calculations on measured impulse responses in one vehicle.

## Reproduce the comparison

Use the [opt-in download](IN_CAR_MCVAMPIRE.md#download-and-inspect). Then run the [offline comparison](../../scripts/compare_beamforming.py) from the repository root. An optional positional argument selects another local ZIP. The command verifies its checksum before reading any recordings.

```bash
python -m pip install -e ".[geometry,solvers-cpu,calibration]"
python scripts/compare_beamforming.py
```

## Fixed geometry and steering

Use the [three placements](EARLY_WINDOWS.md#placement-assumptions) of the same eight forward-facing mouth positions and 14 microphones. The nominal height of microphone 1 is 1.27 m. Lower the whole configuration by 30 and 60 mm as a sensitivity check. All models use the same coordinates at each height. Only the evaluation uses the measured audio. Keep all channels, including those with no modeled direct path.

- **Nearest** selects the microphone closest to the target acoustic point, using microphone order to break ties. This measures how much separation proximity alone can provide.
- **Free** uses the unobstructed outgoing pressure exp(−j2πfr/c₀)/(4πr) at each distance *r*, with *c*₀ = 343 m/s. This gives closer microphones more weight.
- **Box** uses [pyroomacoustics 0.11.1](../../scripts/_shoebox.py) to generate one direct, six first-order and 18 second-order images per source. Use the MPV length, shoulder width and height (3.32 × 1.60 × 1.42 m), centered about Y = 0. Apply the [CPU example's](../specs/cpu_ray_tracing.md#compare-two-hatchback-configurations) illustrative energy absorption 0.3 and scattering 0.2. Each reflection retains 0.7 × 0.8 = 0.56 specular energy. Supply 0.44 as the combined loss so the image pressure factor is √0.56 per bounce. Sum the complex pressures with the same propagation law as Free. Retain the original direct coordinates and the engine's single-precision image coordinates and gains for reflections. There is no random displacement, diffuse tail or air attenuation.
- **MPV direct**, **MPV through one** and **MPV** sum all visible paths through orders zero, one and two, respectively, using the [seated cabin and illustrative materials](EARLY_WINDOWS.md). Keep occluded channels at zero for orders without a path. Both rooms use omnidirectional devices. Geometry, occlusion and reflection coefficients all differ between Box and MPV.

## Evaluate all ordered seat pairs

Take the complete 85 ms, 24 kHz measurements and 80 ms, 16 kHz early responses. Zero-pad each to 100 ms at its own rate to evaluate 500–4000 Hz in 10 Hz steps. This samples the spectra at 351 frequencies. It adds no information to either record.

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

Use the same environment and verified V1.0 archive. Run `python scripts/compare_driving_noise.py` or pass the local ZIP as its sole argument. The [script](../../scripts/compare_driving_noise.py) uses the **same six steering rules** at the nominal 1.27 m placement. All eight target seats use the same noise recording for a given speed. The filters use no measured noise statistics.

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

## Data credit

Kaspar Müller and Tobias Wolff (Cerence GmbH), 2024. [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed coordinates, selected the 0° mouth sweeps, evaluated spectra and calculated aggregate gains using simulated steering weights. We also windowed the 14 driving-noise files and compared their spatially filtered powers. See the [reuse notes](IN_CAR_MCVAMPIRE.md#attribution-and-reuse).
