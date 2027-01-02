# Early energy in a measured minivan and a synthetic MPV

How much energy arrives in the next few milliseconds relative to the first arrivals? The median simulated ratio falls below the measured median on a fixed set of 90 source–microphone pairs with a clear modeled line of sight at all three placements. With a 2.5 ms split and up to one reflection, the median paired difference ranges from −11.75 to −9.77 dB. Including second reflections narrows the difference to **−6.58 to −5.57 dB**. At each placement the absolute difference decreases for 82 to 88 of the 90 pairs.

## Reproduce the comparison

Follow the [download instructions](IN_CAR_MCVAMPIRE.md#download-and-inspect) to get the V1.0 archive. From the repository root run

```bash
python -m pip install -e ".[geometry,rendering,calibration]"
python scripts/archive/compare_measured_early.py
```

The [script](../../scripts/archive/compare_measured_early.py) accepts an optional local ZIP path, defaulting to `data/mcvampire/In-Car_McVAMPIRE_V1.0.zip`. It checks the archive size and checksum, reads the geometry and impulse responses in memory and prints both tables. The [shared setup](../../scripts/_arrivals/early.py) defines the placements and energy windows. The [offline tests](../../tests/test_measured_early.py) use invented positions and impulses.

## Placement assumptions

We use the eight forward-facing mouth sweeps (0°) in the measured Mercedes V-Class and all 14 overhead microphones. The [reader](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates) converts the coordinates to cabin axes relative to microphone 1. The archive gives no floor registration in the synthetic cabin. We translate all 22 points together, preserving every distance and relative microphone height.

- **X** comes from the median of eight offsets. Each offset equals the nominal seat row X minus the corresponding mouth simulator center X. Rows 1–3 in the [MPV preset](../../configs/vehicles/mpv_3row.json) are at 0.91, 1.81 and 2.66 m with 2, 3 and 3 seats. This puts microphone 1 at X = 0.635 m. For propagation the acoustic point is approximately 0.07 m ahead of each center.
- **Y** places microphone 13 on the centerline, giving microphone 1 Y = −0.420 m.
- **Z** starts microphone 1 at the preset's front overhead microphone height of 1.27 m. We repeat with all points 30 and 60 mm lower. These are assumed placements. The other microphones keep their measured offsets from microphone 1.

The synthetic cabin has seats and no occupants. We use omnidirectional points, 343 m/s, the [illustrative materials](../../configs/materials/illustrative_cabin.json) and direct, single and double specular paths from [early_impulses](../../src/cabinrir/rendering/early_band.py). The renderer checks that all points lie in air. The minimum gap is the smallest point-to-triangle distance among the 22 points. Counts sum paths of each exact order over **all 112 pairs**.

| Mic 1 Z (m) | Minimum gap (mm) | Direct | One bounce | Two bounces |
| --- | --- | --- | --- | --- |
| 1.27 | 5.61 | 110 | 496 | 851 |
| 1.24 | 29.25 | 104 | 505 | 895 |
| 1.21 | 52.89 | 90 | 493 | 927 |

## Timing and energy

1. For each measured channel find the first sample reaching 10% of peak absolute amplitude (−20 dB) at the native 24 kHz. For each sweep take the median of onset time minus geometric flight time across all 14 microphones. Add this single offset to each channel's flight time to predict the measured arrival. The model uses flight time alone. This retains interchannel timing and allows a different common delay for each sweep.
2. Resample the measurements to 16 kHz with SciPy `resample_poly` and [scale the impulse weights](ECHO_REPLAY.md#verify-digital-transfer-gain) by 24,000 / 16,000. Apply the [renderer’s FIR](../../src/cabinrir/rendering/_early_signal.py) by full linear convolution. Both signals now use the 400–6000 Hz passband and 15 ms filter latency. Add this latency to each predicted arrival. Sum modeled pressure over the direct path and all included orders before squaring.
3. Relative to the resulting arrival, sum squared samples in each half-open interval. For split time *s* in milliseconds, report **10 log₁₀(E[s, 10) / E[−0.5, s))** in dB. A higher value means more energy in the second window relative to the first.
4. Keep the same 90 pairs with modeled direct visibility at every height for all window statistics. The table gives median ratios in dB. Δ1 and Δ2 are medians of **within-pair** model minus measurement differences for each maximum reflection order. **Closer** counts pairs where adding the second order strictly reduces the absolute difference in dB. We vary the split by ±0.5 ms to check sensitivity.

| Split (ms) | Mic 1 Z (m) | Measured | Up to one | Δ1 | Up to two | Δ2 | Closer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2.5 | 1.27 | -0.81 | -11.75 | -10.00 | -8.66 | -6.58 | 82 |
| 2.5 | 1.24 | -0.81 | -10.68 | -9.77 | -7.39 | -5.57 | 87 |
| 2.5 | 1.21 | -0.81 | -14.31 | -11.75 | -7.48 | -5.90 | 88 |
| 2.0 | 1.27 | -0.41 | -11.03 | -9.69 | -6.82 | -6.34 | 84 |
| 2.0 | 1.24 | -0.41 | -9.66 | -9.65 | -5.87 | -5.68 | 88 |
| 2.0 | 1.21 | -0.41 | -12.47 | -10.51 | -6.13 | -5.46 | 87 |
| 3.0 | 1.27 | -1.41 | -13.00 | -10.88 | -9.69 | -6.91 | 83 |
| 3.0 | 1.24 | -1.41 | -13.00 | -10.54 | -8.49 | -6.30 | 83 |
| 3.0 | 1.21 | -1.41 | -16.85 | -12.37 | -8.70 | -6.42 | 88 |

## Does a third reflection help?

**The later window gains energy, but the relative microphone responses move farther from the measurements.** Keep the same archive and three assumed placements. Run `python scripts/archive/compare_measured_early.py --third-order` with the [early array setup](../../README.md#simulate-the-configured-array). The command repeats the order-one and order-two comparison above, then [adds the third-order paths](../specs/early_reflections.md#include-third-order-reflections) before computing the window energies. It changes no material, source gain or arrival time.

For each of the 90 common pairs, subtract the absolute error through order three from the absolute error through order two. Positive values indicate improvement. Report the **median of those paired changes** alongside the two signed median errors. For a control, subtract the third-order pressure instead of adding it. This sign flip preserves the third order's energy in isolation and changes its interference with the earlier paths.

| M1 height (m) | Triple paths across all 112 pairs | Δ2 (dB) | Δ3 (dB) | Improvement (dB) | Closer / 90 | Sign flip improvement (dB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.27 | 1450 | −6.584 | −5.729 | +0.528 | 66 | +1.244 |
| 1.24 | 1549 | −5.567 | −4.234 | +0.770 | 72 | +1.730 |
| 1.21 | 1436 | −5.899 | −4.469 | +1.400 | 80 | +1.635 |

These rows use the 2.5 ms split. At 1.27 m the front two seats improve by 5.013 and 4.428 dB at the median, but seat 4 worsens by 0.029 dB. The 2.0 and 3.0 ms splits favor the third order on 57–81 pairs. **The flipped control improves the median more at all nine settings.** This window statistic alone cannot validate the phase or identify a missing path. Keep the physical sign.

### Relative microphone response

Compare the [spatial loss](../specs/material_impedance_spec.md#5-in-situ-calibration) for complete filtered records. Zero-pad to 200 ms at 16 kHz to include the resampled measurement and FIR tail. Use 500 through 4000 Hz every 10 Hz. At each frequency normalize the measured and modeled complex microphone vectors separately. Subtract the squared magnitude of their inner product from one, then average over frequency and equally across the eight seats. This cancels a common gain and delay. Lower is better.

| M1 height (m) | Common, ≤2 | Common, ≤3 | Seats improved | All, ≤2 | All, ≤3 | Seats improved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.27 | 0.659448 | 0.678334 | 2 | 0.696893 | 0.720262 | 2 |
| 1.24 | 0.690941 | 0.704481 | 1 | 0.726671 | 0.738793 | 1 |
| 1.21 | 0.673771 | 0.684400 | 1 | 0.713626 | 0.722559 | 1 |

The common sets contain 9, 9, 10, 14, 10, 12, 14 and 12 microphones in seat order. The second comparison keeps all 14 at every seat. Both show higher average loss at every height. Keep the lower-order baselines when testing steering. The missing diffuse field, uncertain mounting, omnidirectional transducers and later measured arrivals all limit what this one vehicle can establish.

## Do the three trim changes improve the microphone response?

**Only two of twelve comparisons favor the [combined trim](../specs/material_impedance_spec.md#run-the-trim-comparison) on average. Visible direct sound alone has lower spatial loss than either reflected model at every seat in all twelve.** Keep the direct control when testing relative microphone responses. This result concerns the direction of the complex microphone vector. It says little about how much reflected energy reaches the array.

With the [same archive and installation](#reproduce-the-comparison), run

```bash
python scripts/archive/compare_measured_early.py --compare-trim
```

The [comparison](../../scripts/_arrivals/trim.py) keeps the fabric MPV, three placements, eight forward mouths, scattering and [released channel polarities](IN_CAR_MCVAMPIRE.md#does-m13-have-the-same-relative-polarity). Change the fabric seat, headliner and carpet together without fitting. Both renders use a 1500–4000 Hz design interval. Sum pressure through the indicated order before scoring. Direct uses only the visible paths of order zero, with zeros at blocked microphones.

Use the [spatial loss above](#relative-microphone-response) on the 211 passband frequencies from 1700 to 3800 Hz in 10 Hz steps. Zero-pad the full 85 ms measurement at 24 kHz and each 80 ms prediction at 16 kHz to 100 ms on their own clocks. A common gain or delay at each frequency cancels, including the renderer's filter latency. Average equally across seats. **Common** keeps the same 90 visible pairs at every placement. **All** keeps all 112 pairs, including the measured signal on blocked paths.

| M1 height (m) | Mics | Direct | Illustrative ≤2 | Trim ≤2 | Illustrative ≤3 | Trim ≤3 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1.27 | Common | 0.503590 | 0.662188 | 0.658628 | 0.672739 | 0.672845 |
| 1.27 | All | 0.548077 | 0.695217 | 0.697495 | 0.710156 | 0.715810 |
| 1.24 | Common | 0.503590 | 0.704909 | 0.709147 | 0.716027 | 0.716705 |
| 1.24 | All | 0.545774 | 0.736523 | 0.740869 | 0.745541 | 0.746397 |
| 1.21 | Common | 0.503590 | 0.669237 | 0.676164 | 0.681981 | 0.685181 |
| 1.21 | All | 0.531785 | 0.707734 | 0.709020 | 0.717350 | 0.716545 |

How much depends on one site? Remove each of the six microphone pairs (M1–2 through M11–12) and two singletons (M13, M14) in turn from both predictions and the measurement. Normalize again on the remaining channels. The range of mean loss differences (trim minus illustrative) spans both signs in **seven of twelve** comparisons. At 1.27 m through order two it stays negative for Common (−0.006281 to −0.001775) and positive for All (+0.000315 to +0.004312). The script counts seat wins only for differences above 10⁻¹⁰.

These comparisons reuse the same recording set. A small change in the average cannot identify the installed materials. The three specimens come from different studies. Check the mounting and microphone registration independently before tuning reflections.

### Can fixed microphone polarities explain the gap?

**No fixed sign choice closes the gap to Direct in this comparison.** Run `python scripts/archive/compare_measured_early.py --compare-trim --polarity` or add `--polarity` to the saved-profile command below. The extra table compares **Released**, reversing [M13](IN_CAR_MCVAMPIRE.md#does-m13-have-the-same-relative-polarity) alone and a **Frozen** choice on seats 2, 4, 6 and 8.

Choose signs once using only Direct at 1.27 m on Common for [seats 1, 3, 5 and 7](HEADLINER_FIT.md#fixed-experiment). A global reversal cancels in the [loss](../specs/material_impedance_spec.md#5-in-situ-calibration). Fix M1 positive and enumerate 8,192 assignments, with reversal bits from M2 (lowest) to M14 (highest). Keep the smallest index within 10⁻¹² of the best mean. The released signs win uniquely at 0.535321. At 1.27 m on Common, Direct scores 0.471859 on the four evaluation seats. Reversing M13 raises it to 0.481485.

**Minimum** searches again for each row using all four evaluation seats together, with one sign per microphone across frequencies. This gives an in-sample lower bound. Even that bound exceeds Direct with released signs by at least 0.164879 across the 24 reflected cases above (two profiles, two orders, three heights and two masks). The same car and recordings recur throughout. This test cannot establish wiring polarity or exclude relative channel delays.

### Compare two saved material profiles

Pass a reference and a candidate in that order. For example, keep the [C4 carpet](../specs/material_impedance_spec.md#separate-the-backing-from-the-carpet) and its exposed surface fixed and add 30 mm of air behind it.

```bash
out=$(mktemp -d)
python scripts/check_material_evidence.py --export-carpets "$out/carpets"
python scripts/archive/compare_measured_early.py --compare-profiles \
    "$out/carpets/flush/C4.json" "$out/carpets/gap-30mm/C4.json"
```

Both profiles use the same placements, direct control and site omissions. The report hashes each profile including sources (SHA-256 of compact sorted-key JSON). For each surface whose model or scattering changes, it counts each pair once through the indicated order. A hit alone says nothing about reflected level. Leather and occupant changes reach no paths in this empty fabric MPV.

Carpet reflections reach 72–78 pairs through order two and 101–104 through order three. The gap lowers mean spatial loss in **10 of 12** comparisons. At 1.27 m with all microphones through order three, loss falls from 0.715889 to 0.712963. It rises slightly for Common through order two at 1.24 and 1.21 m. Both increases fall among the five comparisons where omitting one site can reverse the result. Direct sound alone still wins at every seat. These recordings cannot establish the carpet mounting.

### Compare the seven-zone example with the measured array

Reuse `$out` from [assembling seven zones](../specs/material_impedance_spec.md#combine-several-contributions). The roof and doors stop at 2000 Hz. Set one [design interval](../specs/early_reflections.md#choose-a-smaller-design-interval) for both profiles. Every reflected surface must cover it.

```bash
python scripts/archive/compare_measured_early.py --compare-profiles \
    configs/materials/illustrative_cabin.json "$out/assembled.json" --design-band 500 2000
```

Both `--compare-profiles` and `--compare-trim` default to 1500–4000 Hz. The example scores 111 frequencies from 700 to 1800 Hz, keeping only 10 Hz bins inside the passband. Compare losses within the same band.

**With the released signs, the seven-zone profile lowers mean spatial loss in 8 of 12 cases.** At 1.21 m it improves all four, even after omitting any one microphone site. For All through order two, loss falls from 0.707666 to 0.689833. At 1.27 m the same comparison goes from 0.669203 to 0.672544. Omitting one site can reverse the ranking in seven cases. Direct still beats both profiles at every seat.

Add `--polarity` to repeat the [sign check](#can-fixed-microphone-polarities-explain-the-gap) on this band. Training now selects a reversal of M13 alone. For Direct at 1.27 m on Common, this lowers evaluation loss from 0.476435 to 0.381216. The reversal hurt at 1700–3800 Hz. Keep the [released signs](IN_CAR_MCVAMPIRE.md#does-m13-have-the-same-relative-polarity) pending an independent reference. These early reflections cannot establish installed trim or validate the [hybrid array](../specs/crossover.md#use-a-limited-material-band).

#### Which reflections change the loss?

Append `--omit-surface glass_side_rear --omit-surface headliner` to the command above to test the two groups separately. Repeat the flag once per tag of interest. Each row removes the [signed pressure](../specs/early_reflections.md#which-paths-use-a-material) of every path touching that material before scoring with released signs. A negative Δ means lower loss than the full prediction for that profile.

Of the nine tags, **omitting side and rear glass paths lowered mean loss most in all 12 cases for both profiles**. The drop ranged from 0.031601 to 0.100718 for the illustrative profile and 0.035784 to 0.127760 for the seven-zone example. Direct still had lower mean loss in every case, though it beat both reduced models at only four of eight seats on Common at 1.27 m. This test cannot distinguish window placement errors from material errors or isolate reflections in the recordings.

## Can changing scattering close the energy gap?

**Through two reflections, the answer is no for the median paired difference.** Through three reflections the median test is inconclusive. Some individual channels still fall short at every placement and split. Use the same local archive and environment as [above](#reproduce-the-comparison).

```bash
python scripts/archive/compare_measured_early.py --scattering-limit
```

This [check](../../scripts/_arrivals/scattering.py) holds geometry, impedance, the direct path and the measurement clock fixed. It asks how much later energy can reach the microphone **relative to initial energy**. Setting all scattering fractions to their minimum need not maximize the ratio. A stronger reflection can cancel another path or add energy before the split.

Start each path at the profile minimum scattering of 0.1. Each hit at scattering *s* then multiplies its pressure by √((1−s)/0.9). Multiply once per hit, even on the same material. To include every possible set of allowed scalar fractions, let each reflected path have its own gain between zero and one. This also admits combinations that no single profile could realize.

- **Initial energy.** Project all paths in the first window onto the direct waveform of unit norm. Keep the direct contribution and all negative projections. If that sum is positive, its square is a lower bound on energy. If the sum can vanish within rounding error, keep the pair and report no finite limit.
- **Later energy.** Sum the nonnegative entries of the matrix of pairwise inner products in the second window. Include the direct tail and both copies of every positive cross term. This bounds the energy from above because each product of path gains is between zero and one.

Divide the later upper bound by the initial lower bound and convert to dB. The table gives the median of the 90 within-pair differences from the measurement at the 2.5 ms split. **Below** counts pairs whose upper limit is more than 10⁻⁹ dB below the recording. This margin handles numerical ties only. Measurement uncertainty is unknown.

| Mic 1 Z (m) | Order ≤2 baseline | Upper limit | Below | Order ≤3 baseline | Upper limit | Below |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.27 | −6.584 | −1.057 | 52 | −5.729 | +1.269 | 35 |
| 1.24 | −5.567 | −0.490 | 48 | −4.234 | +1.280 | 33 |
| 1.21 | −5.899 | −1.180 | 57 | −4.469 | +1.535 | 38 |

Across the nine combinations of height and split, **43 of 90 pairs** fall short every time through order two. Through order three **19 pairs** still fall short every time. The command lists these pairs using one-based seat and microphone numbers. Here S3 means the mouth simulator at seat 3. It is independent of the preset's speaker numbering. Use these lists to investigate the discrepancy. These channels have already been used to evaluate the model.

All limits are finite here. An upper limit above a measurement does not establish that any scattering fraction can reproduce it. The result applies only to these specular paths. Scattered energy returning to the array, higher orders, diffraction, source directivity and changes in impedance or placement lie outside this test.

## Do CPU rays close the energy gap?

```bash
python -m pip install -e ".[geometry,rendering,calibration,solvers-cpu]"
python scripts/archive/compare_measured_early.py --cpu-rays 19 20 21 22
```

Put an optional ZIP path before `--cpu-rays`. For a shorter run, give one seed. Each seed traces 8192 rays per mouth at each of the three placements. The 5 mm receiver radius fits the 5.61 mm minimum gap.

Keep the [same 90 pairs, clock and 400–6000 Hz filter](#timing-and-energy). Recompute the direct and first two specular orders with the [synthetic JCA profile](../specs/cpu_ray_tracing.md#trace-the-configured-array) so both models use the same material inputs. The illustrative seat and headliner models above cannot cover the 125 Hz ray band. The [ray adapter](../specs/cpu_ray_tracing.md#timing-and-reproducibility) removes its own latency before the analysis filter runs.

At the 2.5 ms split, the measured median ratio is −0.81 dB. Errors below are medians across pairs in dB. Δ uses model minus measurement. Absolute errors use the magnitude of each difference before taking the median. Ranges span the four seeds. The last two columns count pairs with strictly smaller or larger absolute ray errors in **every** seed.

| Mic 1 Z (m) | Specular Δ | Specular absolute | Ray Δ | Ray absolute | Always closer | Always farther |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.27 | −6.83 | 6.83 | −4.47 to −3.55 | 4.67 to 5.39 | 32 | 17 |
| 1.24 | −5.64 | 5.64 | −5.01 to −3.76 | 5.07 to 5.72 | 28 | 22 |
| 1.21 | −5.53 | 5.53 | −4.80 to −3.66 | 4.61 to 5.31 | 33 | 18 |

Across three heights, three splits (2.0, 2.5 and 3.0 ms) and four seeds, the median signed ray error stays negative. The median absolute error decreases in **35 of 36 comparisons**. Only **12 of 90 pairs** improve in all 36. Two pairs get worse every time.

Two [sampling checks](https://github.com/KasenDing/CabinRIR/issues/446) at the 2.5 ms split show why individual channels need care.

- Increase the radius to 14 mm only at the two lower placements. The closest microphones are 30 mm apart. The median absolute ray error falls to 3.56–4.03 dB at 1.24 m and 3.39–4.25 dB at 1.21 m.
- At 1.27 m, keep 5 mm and seed 19. Increasing the ray count to 32768 lowers the median absolute error from 4.67 to 4.09 dB. The median absolute change in each pair's predicted ratio is 3.83 dB. This single rerun cannot establish convergence.

The ray model changes several things at once. It collects higher orders and scattered returns, uses normal-incidence octave energies and synthesizes pressure from 2 ms bins. The comparison cannot isolate scattering, verify reflection phase or identify installed materials.

### Should we split a fixed ray count across seeds?

Use the [same archive and dependencies](#do-cpu-rays-close-the-energy-gap). The optional ZIP path comes before the flag.

```bash
python scripts/archive/compare_measured_early.py --pool-rays 19 20 21 22
```

For each of the same 90 pairs, filter each run separately. Divide the sum of the later energies by the sum of the initial energies, then take 10 log₁₀ of the ratio. This weights each linear ratio by its initial energy. Averaging dB values loses that weighting. Adding pressures introduces cross terms.

The command compares one pool of four 8192-ray runs to **each** of four 32,768-ray runs, one per seed. Including the controls costs 163,840 rays per mouth per placement. For a shorter check supply two distinct seeds. Each side then uses 16,384 rays per mouth.

The four short runs reuse one set of 8192 [launch directions](../specs/cpu_ray_tracing.md#timing-and-reproducibility). Each longer run uses 32,768 directions. All comparisons share the recordings and, for a given placement and split, the same pool.

**At all nine combinations of height and split, changing the single-run seed can reverse the ranking.** At 2.5 ms the median absolute errors across pairs are shown below. Ranges span the four single runs. The last two columns count pairs for which one method was strictly closer to the recording in all four comparisons.

| Mic 1 Z (m) | Pool (dB) | Single (dB) | Single always closer | Pool always closer |
| ---: | ---: | ---: | ---: | ---: |
| 1.27 | 5.00 | 4.09 to 5.07 | 14 | 16 |
| 1.24 | 5.25 | 3.99 to 5.36 | 23 | 15 |
| 1.21 | 4.53 | 4.14 to 4.95 | 23 | 21 |

Single runs have lower median absolute error in 20 of 36 comparisons. Only one pair out of 90 consistently favors a single run and none consistently favors the pool. Report the range across seeds when comparing models. This test establishes neither convergence nor a preferred allocation for other vehicles. Pooling window energies cannot recover pressure phase.

## Does turning a cardioid predict the measured level change?

With the [CPU ray setup](#do-cpu-rays-close-the-energy-gap), run

```bash
python scripts/archive/compare_measured_early.py --ray-turns 19 20 21 22
```

Compare the two extreme mouth sweeps in each seat. The +90° sweep points left (−Y, cabin yaw −90°) and the −90° sweep points right. Each acoustic point lies about 70 mm from the simulator center. Keep the **80 of 112 pairs** with modeled direct sound at both points and all three placements. In seat order this leaves 6, 6, 10, 14, 10, 12, 10 and 12 microphones.

Use the [same clock and filter](#timing-and-energy), estimating each measured sweep's offset from all 14 microphones. At each point sum the energy from −0.5 to 2.5 ms relative to its own arrival. Compute **10 log₁₀(E₊ / E₋)** per microphone, then subtract the mean in dB over that seat's retained microphones. This removes fixed microphone gains and any gain common to a sweep. The median absolute error for predicting zero change is **3.68 dB**.

Each seed and placement uses six forward traces with eight sources each. Two move an omnidirectional source. Four cross both points with both [cardioid axes](../specs/cpu_ray_tracing.md#rotate-a-ray-source) at α = 0.5. **Motion** averages the two fixed-axis moves. **Rotation** averages the two fixed-point turns. The two effects add to the **combined** change between the matching point and axis at each endpoint, before taking absolute errors.

The combined change beats moving omni in **6 of 12** height and seed combinations and zero change in **1 of 12**. Ranges span the four seeds. Errors are medians of absolute differences across the 80 pairs in dB. Closer counts pairs where the combined change has smaller absolute error than moving omni.

| Mic 1 Z (m) | Moving omni | Motion | Rotation | Combined | Closer |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.27 | 4.64 to 6.07 | 4.50 to 6.11 | 3.26 to 3.79 | 3.24 to 5.12 | 45 to 51 |
| 1.24 | 3.41 to 4.48 | 3.47 to 4.15 | 2.92 to 3.40 | 4.24 to 5.41 | 32 to 40 |
| 1.21 | 4.11 to 4.79 | 4.10 to 4.36 | 3.29 to 4.03 | 4.32 to 5.67 | 28 to 41 |

Rotation alone beats zero change in 9 of 12 comparisons, but it omits the measured point motion. All runs reuse the same recordings. Keep both baselines and the point offsets when testing a measured source pattern on other angles. These results leave the source pattern, cabin registration and material losses unresolved.

## Compare the wave and geometric predictions on a shared band

At a 2.5 ms split the wave response brings **55 of 90 paths at 10 PPW** and **53 at 12 PPW** closer to the measured energy ratio than the two-reflection MPV at the same height. Changing the assumed height by 60 mm brings 54 paths closer without changing solver. Threshold crossings in the filtered responses move considerably when the threshold changes.

With the [isolated CPU trial and archive](BEAMFORMING.md#band-limited-wave-steering), run

```bash
export CABINRIR_PFFDTD_TRIAL="$trial"
python scripts/archive/compare_wave_arrivals.py --ppw 10 12
```

The [comparison](../../scripts/archive/compare_wave_arrivals.py) runs nine excitations per grid. Keep the same eight forward mouths and 14 microphones. Use 343.2 m/s for flight times and both solvers. Only microphone 1 at 1.21 m gives the required wave clearance. Check M1 reciprocity at the native wave clock and at 16 kHz (largest relative error 3.43 × 10⁻¹⁴). Keep the intersection of directly visible channels at all three heights, giving 9, 9, 10, 14, 10, 12, 14 and 12 per seat. **Direct** keeps only the direct path. **MPV** sums pressure through order two.

- Leave measurements at 24 kHz. Convert simulated 16 kHz impulse weights with `resample_poly` (up 3, down 2) and multiply by 2/3 to preserve digital gain.
- Convolve every trace with the same 721-tap linear-phase FIR at 24 kHz, Kaiser β = 8.6, half-amplitude cutoffs 600 and 1600 Hz. This leaves transition margins inside the wave band. Keep the 15 ms analysis delay in addition to the 15 ms model latency.

### Intermicrophone timing

Find the first sample reaching 10% or 20% of each filtered trace's absolute peak. For each mouth, subtract these sample indices between every unordered pair of visible microphones. Compare model and measured differences in the same order. This cancels a common emission delay. Pool all 476 absolute errors. Seats with more visible channels contribute more pairs. One sample spans about 41.7 µs.

| Model | Median at 10% | 90th percentile | Median at 20% | 90th percentile |
| --- | ---: | ---: | ---: | ---: |
| Direct | 15 | 34 | 2 | 20 |
| MPV 1.27 m | 24 | 56 | 15 | 33 |
| MPV 1.24 m | 27 | 64.5 | 11.5 | 31 |
| MPV 1.21 m | 26.5 | 61.5 | 11 | 33 |
| Wave 10 | 27 | 59 | 11.5 | 42.5 |
| Wave 12 | 28 | 61 | 12 | 41.5 |

As a separate geometry check, the 10% crossings on the released responses without additional filtering against exact flight differences give a median error of 1.2 samples and a 90th percentile of 3.7. Filtering spreads a short pulse across many samples. Both pre-ringing and later peak energy can move the first crossing. The filtered errors describe waveform differences and cannot justify shifting individual microphones.

### Energy near the direct arrival

Reuse the [two windows](#timing-and-energy) at 24 kHz. Estimate one offset per sweep from all 14 released channels before analysis filtering and selecting the visible paths. Keep fractional arrivals and account for both FIR delays where applicable. Δ is model minus measured for each path. **Closer** counts strictly smaller absolute errors than MPV at 1.21 m.

| Split (ms) | Model | Measured | Predicted | Median Δ | Median absolute Δ | Closer |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2.5 | Direct | -2.87 | -20.61 | -17.79 | 17.79 | 0 |
| 2.5 | MPV 1.27 m | -2.87 | -6.91 | -5.70 | 6.30 | 54 |
| 2.5 | MPV 1.24 m | -2.87 | -7.82 | -6.10 | 7.21 | 50 |
| 2.5 | MPV 1.21 m | -2.87 | -8.28 | -6.41 | 7.00 | — |
| 2.5 | Wave 10 | -2.87 | -6.76 | -3.86 | 6.33 | 55 |
| 2.5 | Wave 12 | -2.87 | -7.37 | -4.79 | 6.22 | 53 |

At a 2 ms split Wave 10 improves 50 paths but increases the median absolute error from 6.42 to 6.52 dB. Wave 12 improves 50 paths and reduces it to 6.13 dB. At 3 ms the median absolute errors are 6.89, 6.56 and 6.62 dB for MPV at 1.21 m, Wave 10 and Wave 12. The sign of a small aggregate change depends on the window. These results leave the placement, transducer response and modal spacing unresolved.

## When the model blocks direct sound

At the lowest placement, 22 paths lost direct visibility in the seat-only MPV. Does the extra distance of the earliest specular route predict the first measured energy on those channels? Keep the [same positions](#placement-assumptions) and set the sound speed to 343.2 m/s for both checks below.

### Onset versus path length without additional filtering

Run the geometry check without the wave solver after [preparing the archive](#reproduce-the-comparison).

```bash
python scripts/archive/compare_measured_early.py --blocked-arrivals
```

1. Use the eight 0° sweeps as released at 24 kHz without additional filtering. The [dataset authors](IN_CAR_MCVAMPIRE.md) already limited the bandwidth and resampled from 48 kHz. In each channel find the first absolute sample reaching a fixed fraction of its own absolute peak. Subtract straight flight in fractional samples.
2. Estimate one offset per seat and threshold from the median residual of microphones visible at **every** height. In seat order these counts are 9, 9, 10, 14, 10, 12, 14 and 12. Subtract this offset from every residual in the sweep. The 22 held-out paths never enter the clock estimate.
3. For each blocked pair compare two predicted excess times, zero for straight flight and the extra travel time of the shortest valid one- or two-bounce path. Exclude and count missing routes. Every blocked pair here had a route. At 1.21 m also search third-order paths. None advanced the earliest prediction.

At 10% of peak, the table gives medians in samples. Compute absolute timing errors per pair **before** taking the median. A win requires strictly smaller error than straight flight.

| M1 Z (m) | Blocked | Measured excess | Specular excess | Straight error | Specular error | Specular wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.27 | 2 | −1.268 | 4.255 | 1.268 | 5.523 | 0 |
| 1.24 | 8 | −0.355 | 5.337 | 1.052 | 5.657 | 0 |
| 1.21 | 22 | −1.211 | 9.131 | 1.277 | 9.966 | 0 |

At 1.21 m the specular route improved none of the 22 paths at 5%, 10% or 20%. At 1.24 m the specular route won on two of eight paths at 5%. A negative measured excess means the threshold crossed earlier than the reference microphones predict. The sweep offset includes device response and threshold bias.

### Does turning the source delay a blocked arrival?

**At 10% of peak, a specular detour improves none of the onset changes.** This comparison uses the same microphone and seat at two neighboring mouth angles. A fixed additive delay on that channel cancels. Run the [archive comparison](#reproduce-the-comparison) with

```bash
python scripts/archive/compare_measured_early.py --yaw-occlusion
```

1. Keep all 88 native 24 kHz mouth sweeps and all 14 microphones. Use the [same three translations](#placement-assumptions) at 343.2 m/s. Check adjacent signed angles within each seat. The two outer steps span 30° and the other eight span 15°. Keep a pair only if the MPV predicts a clear direct path at one angle and a blocked path at the other.
2. Subtract straight flight from each onset using the acoustic point at that angle. For each sweep subtract the median residual on microphones clear at **every angle and height** for that seat. The counts in seat order are 6, 6, 10, 14, 10, 12, 10 and 12. Every scored channel stays out of its own clock estimate.
3. Subtract the clear residual from the blocked one, regardless of angle order. Straight flight predicts zero change. The specular prediction adds the shortest one- or two-bounce detour on the blocked side. Count missing routes separately and exclude them from both errors. Report medians in samples, taking absolute errors before the median. A win requires a strictly smaller absolute error.

| M1 Z (m) | Changes | Measured | Predicted | Straight error | Specular error | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.27 | 11 | −0.269 | 4.503 | 0.409 | 4.963 | 0 |
| 1.24 | 23 | +0.515 | 3.000 | 0.863 | 3.950 | 0 |
| 1.21 | 17 | +0.177 | 7.378 | 0.862 | 7.436 | 0 |

Every change has a route. The 51 comparisons reuse 36 distinct seat, microphone and angle pairs on 20 seat–microphone combinations. At 5% of peak the specular prediction wins on 3 of 23 changes at 1.24 m only. At 20% it wins on none.

**Placement check.** Restrict to 15° steps where [both visibility states persist](VEHICLE_CHECKS.md#which-direct-paths-need-another-position-check) under independent 0.5 mm endpoint displacements in the fixed mesh. This leaves 4, 15 and 16 changes respectively. At 1.21 m the 10% median measured change is +0.218 samples against +7.283 predicted. None of those 16 improve at any threshold. The displacement is a sensitivity assumption. The timing predictions use nominal positions.

For a survey, check **S1 to M11 and M12 at +30° and +45°**. Both change from clear to blocked at all three heights and pass the displacement check. At 1.21 m the model predicts +12.983 and +12.832 samples. The measured changes are −0.392 and −0.382. Check the seat edge and mouth position before fitting delays. The comparison leaves the real sight lines, source directivity, diffraction and threshold bias unresolved.

### Filtered onsets on the same 22 paths

The [wave comparison](#compare-the-wave-and-geometric-predictions-on-a-shared-band) also prints a table for 1.21 m. Apply the same 600–1600 Hz analysis filter to the measured, two-reflection and wave signals. Recompute the visible-only clock **separately** for each model, sweep and threshold. This removes a common delay, including model latency. Compare predicted and measured excess times on the 22 blocked paths. Straight flight again predicts zero excess.

| Threshold | Straight | Two reflections | Wave 10 PPW | Wave 12 PPW |
| ---: | ---: | ---: | ---: | ---: |
| 5% | 1.73 | 11.92 (6) | 31.45 (5) | 29.72 (3) |
| 10% | 15.89 | 19.41 (4) | 25.86 (5) | 28.15 (4) |
| 20% | 2.18 | 12.01 (3) | 13.01 (2) | 11.93 (3) |

Entries are median absolute errors in samples with wins over straight flight in parentheses. Filtering makes this timing proxy highly threshold dependent. Neither solver improves the median here. These paths challenge the assumed placement and obstruction model. A threshold crossing cannot establish a real line of sight, isolate diffraction or locate a specific reflector. Record the actual seat, headrest and microphone positions before fitting losses to these arrivals.

## Can the side windows be identified by timing?

**No side-window group stays half a millisecond away from all modeled two-bounce arrivals.** This limits what a peak can tell us about the [steering changes when glazing is omitted](BEAMFORMING.md#which-first-reflections-affect-steering).

Use the archive and installation [above](#reproduce-the-comparison). Run the [timing check](../../scripts/_arrivals/side.py) separately.

```sh
python scripts/archive/compare_measured_early.py --side-arrivals
python -m pytest tests/test_side_arrivals.py
```

Use all 88 mouth sweeps, 14 microphones and the three translations. Keep the recordings at 24 kHz and use the steering comparison's 343.2 m/s. The acoustic point moves with the mouth angle. First check whether its motion matters for **direct timing**. For each sweep subtract the geometric flight times from the −20 dB onsets, then remove the median residual across the 14 microphones. Across 1232 channels the median absolute residual is 0.894 samples. Cyclically shifting predicted flight times by one through ten positions in the [archive angle order](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates) within each seat and recomputing the common offset gives 1.094–2.727 samples. This tests relative timing inside the array. Translating the whole array and sources leaves it unchanged.

### Check competing paths

Classify hits on `glass_side_rear` using the MPV's sloped panels. Negative Y is left. Keep rear hits as competitors. For each side, compute the extra travel time over the direct path between the same two points. Select groups by geometry alone.

1. Require a visible direct path at every angle and height. This leaves 80 of 112 seat–microphone pairs.
2. Require a visible reflection from the same side at all 33 settings. There are 78 left and 78 right groups.
3. Require more than 12 samples (0.5 ms) of separation from the direct arrival and **every other first reflection** at all settings. This leaves 17 left and 17 right groups, or 374 predicted arrivals at each height.
4. Count how many of those 374 have a two-bounce path within each stated distance in samples. Keep all 374 for the peak comparison.

| Mic 1 Z (m) | Within 12 | Within 2 | Min lag (ms) | Max lag (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1.21 | 374 | 143 | 1.532 | 6.718 |
| 1.24 | 374 | 210 | 1.507 | 6.689 |
| 1.27 | 373 | 251 | 1.481 | 6.659 |

Only eight groups clear the tighter ±2 sample window throughout. Neither spacing rule establishes acoustic resolution. The paths have no amplitude or phase weights in this check.

### Compare peaks with mismatched yaw

Divide each absolute response by its own maximum. Use SciPy `find_peaks` with minimum prominence 0.05, minimum spacing two samples and the minimum **Height** below. Count a match when a peak lies within ±2 samples of the fractional predicted time. **Onset** anchors the excess delay to that channel's −20 dB onset. **Shared** uses geometric flight plus the sweep's common offset. **Changed** counts individual match decisions that differ between these two clocks at the recorded angle.

For each clock, hold the waveform and direct anchor fixed. Rotate **only the excess delays** within each group, using the same angle shift for all groups. Each **Shifted** column gives the minimum and maximum counts over the ten nonzero shifts.

| Height | Z (m) | Onset | Shifted | Shared | Shifted | Changed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 1.21 | 157 | 149–195 | 159 | 155–191 | 36 |
| 0.10 | 1.24 | 163 | 148–197 | 154 | 152–196 | 37 |
| 0.10 | 1.27 | 155 | 160–193 | 151 | 150–201 | 36 |
| 0.15 | 1.21 | 96 | 89–113 | 95 | 91–113 | 17 |
| 0.15 | 1.24 | 100 | 86–119 | 90 | 88–120 | 14 |
| 0.15 | 1.27 | 92 | 91–115 | 91 | 87–117 | 17 |

No recorded-angle count exceeds every mismatched count. Changing the timing reference changes up to 37 decisions even when the totals look close. The heights reuse the same recordings and the yaws share the same installation. These are descriptive comparisons. The matched peaks cannot establish side-window delay or reflectivity in the measured vehicle.

## Limits

The windows cannot isolate individual reflections. The first includes nearby reflections and filter ringing. The second can contain residual direct energy, later reflections, scattering and noise. The ratio cancels overall gain but retains effects of directivity and spectral response. It cannot establish DRR, absolute sound pressure, modal spacing or a calibrated material loss.

In the forward-facing energy check, the visibility rule excludes 22 pairs based on the synthetic geometry. It makes no claim about measured obstructions. The smallest clearance is only 5.61 mm, so even small changes in mounting or trim geometry could affect the result. The true microphone locations relative to synthetic surfaces remain unknown. Differences in cabin shape, the measured mouth simulator and its stand, materials, diffraction and omitted higher orders could all contribute. These comparisons alone cannot assign a cause.

## Data credit

Kaspar Müller and Tobias Wolff (Cerence GmbH), 2024. [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed coordinates, resampled and filtered the 0° and ±90° recordings for the energy comparisons and computed onset and peak statistics on all 88 native-rate mouth sweeps. The trim comparison uses spectra of the eight unresampled 0° sweeps. See the [dataset notes and reuse terms](IN_CAR_MCVAMPIRE.md#attribution-and-reuse).
