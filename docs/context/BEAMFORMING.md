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

**Median** below uses paired differences in ΔSIR for the same two seats. **Better** counts strictly positive differences. The last column gives each target’s median over its seven interferers, in [seat order](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates).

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

## Data credit

Kaspar Müller and Tobias Wolff (Cerence GmbH), 2024. [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed coordinates, selected the 0° mouth sweeps, evaluated spectra and calculated aggregate gains using simulated steering weights. See the [reuse notes](IN_CAR_MCVAMPIRE.md#attribution-and-reuse).
