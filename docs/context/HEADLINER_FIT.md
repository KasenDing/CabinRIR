# Can one roof parameter explain the measured array?

A thicker effective layer reduces the average error on the four held-out seats at all three assumed heights. All three fits reach the 25 mm search limit. [Omitting the simulated paths that hit the roof](#does-adding-roof-paths-improve-the-array-prediction) reduces the mean error further. **Visible direct sound alone gives the smallest error on every held-out seat.** Keep the [illustrative profile](../../configs/materials/illustrative_cabin.json) unchanged. The data do not establish an installed thickness.

This fit uses the released microphone signs. Check [M13 relative polarity](IN_CAR_MCVAMPIRE.md#does-m13-have-the-same-relative-polarity) before attributing spatial errors to the roof.

## Reproduce the fit

Follow the [opt-in download](IN_CAR_MCVAMPIRE.md#download-and-inspect), then run these commands from the repository root. An optional positional argument selects another local ZIP. The [script](../../scripts/archive/fit_headliner.py) verifies the archive before reading it. No fitted profile is written.

```bash
python -m pip install -e ".[geometry,rendering,calibration]"
python scripts/archive/fit_headliner.py
```

## Fixed experiment

- Use the [three assumed placements](EARLY_WINDOWS.md#placement-assumptions) of the eight 0° mouth sweeps and all 14 microphones. Both source and receiver coordinates move together. The translation uses the known layout of all points. Only the four odd-numbered seats contribute audio to parameter selection. Repeat the full fit at each height and report all three.
- Take the entire 85 ms measured record on its 24 kHz clock. Zero-pad to 100 ms and use 321 frequencies from 800 to 4000 Hz in 10 Hz steps. Keep blocked channels. A zero vector across all microphones stops the comparison.
- Calculate forward, omnidirectional [early pressures](../specs/early_reflections.md) in the seated MPV without occupants at 343 m/s. Sum the direct path and up to two specular reflections analytically at each frequency. Reuse paths across trials. Recompute every roof reflection from the new impedance at its own angle, retaining the other reflection on a mixed path. Also score the visible direct component alone.
- Vary just the rigid-backed Miki thickness in the [exploratory design interval](../specs/material_impedance_spec.md#2-seven-zone-reference-material-table) from 13 to 25 mm in 1 mm steps. Include the original 14.27 mm first to break exact ties. Hold flow resistivity at 14,989 Pa·s/m². The mesh, scattering and other materials stay fixed. The trial changes the boundary impedance without moving the roof.
- Compare the complex pressure vectors with [spatial loss](../specs/material_impedance_spec.md#5-in-situ-calibration). Lower is better. Average equally over frequencies and then over training seats 1, 3, 5 and 7. Score the selected thickness, original profile and direct control on seats 2, 4, 6 and 8. The split and grid are recorded in [#105](https://github.com/KasenDing/CabinRIR/issues/105).

## Training sensitivity

The training loss decreases strictly with thickness on the sampled grid. The range is the maximum minus the minimum mean training loss. Leaving out each training seat in turn also selects 25 mm in all twelve checks.

| Mic 1 Z (m) | Original | Selected | Range | Selected thickness (mm) |
| ---: | ---: | ---: | ---: | ---: |
| 1.27 | 0.718008 | 0.707936 | 0.010607 | 25 |
| 1.24 | 0.746061 | 0.738374 | 0.009059 | 25 |
| 1.21 | 0.733420 | 0.728931 | 0.004608 | 25 |

## Held-out seats

Changes are selected minus original, calculated before rounding. The only increase is at seat 2 with microphone 1 at 1.24 m. The same measured seats occur at each height.

| Mic 1 Z (m) | Original | Selected | Direct only | Mean change | Changes at seats 2, 4, 6, 8 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1.27 | 0.662334 | 0.648164 | 0.504966 | −0.014171 | −0.000865, −0.015263, −0.012926, −0.027629 |
| 1.24 | 0.698162 | 0.688467 | 0.502528 | −0.009695 | +0.000936, −0.018782, −0.018675, −0.002259 |
| 1.21 | 0.683278 | 0.668319 | 0.492330 | −0.014959 | −0.006390, −0.019596, −0.014182, −0.019668 |

The simulated reflections depend on uncertain surface locations, boundary properties and directivity. The measured records include later arrivals that the model omits. The fit can compensate for these errors. A boundary minimum cannot identify a physical thickness, and a single array in one vehicle cannot establish transfer to other cabins. Before increasing the number of fitted parameters, check the placement and individual reflected arrivals against an independently surveyed cabin. Retain the direct control.

## Does adding roof paths improve the array prediction?

Split each simulated field into visible direct sound (D), paths that hit the headliner (H) and all other reflections (O). A path that hits both the headliner and a window counts once in H, in either order, with both reflection gains. Sum complex pressures before computing loss. Select thickness only on the complete field D + O + H using the training seats. Reuse that choice in every [control](https://github.com/KasenDing/CabinRIR/issues/414).

The command above also reports these held-out mean losses. Compare them with the direct and complete fields in the [preceding table](#held-out-seats).

| Mic 1 Z (m) | D + O | D + H (14.27 mm) | D + H (25 mm) |
| ---: | ---: | ---: | ---: |
| 1.27 | 0.636708 | 0.646285 | 0.607938 |
| 1.24 | 0.677879 | 0.615443 | 0.585253 |
| 1.21 | 0.646727 | 0.609077 | 0.572137 |

The change below is the loss **after adding H at 25 mm minus the loss before adding it**, calculated before rounding. Positive values mean a worse prediction.

| Mic 1 Z (m) | Starting field | Mean change | Seat 2 | Seat 4 | Seat 6 | Seat 8 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1.27 | D | +0.102972 | +0.057388 | +0.044248 | +0.155547 | +0.154705 |
| 1.24 | D | +0.082725 | +0.058773 | +0.024006 | +0.144885 | +0.103236 |
| 1.21 | D | +0.079808 | +0.069594 | +0.014019 | +0.112712 | +0.122907 |
| 1.27 | D + O | +0.011456 | +0.011748 | +0.016198 | +0.011993 | +0.005884 |
| 1.24 | D + O | +0.010588 | +0.012496 | +0.015467 | +0.020444 | **−0.006056** |
| 1.21 | D + O | +0.021592 | +0.024627 | **−0.003648** | +0.031366 | +0.034024 |

Adding H to D increases loss in all 12 comparisons at either thickness. With O present, adding H at 25 mm helps only seat 8 at 1.24 m and seat 4 at 1.21 m. At 14.27 mm only the seat 8 improvement remains. The three placements reuse the same four recordings.

Individual signs are sensitive to M13. Repeat the [polarity check](https://github.com/KasenDing/CabinRIR/issues/4#issuecomment-8248329420) with this script to reverse M13 in copies of the measurements. At seat 4 and 1.21 m, adding H at 25 mm to D then changes loss by −0.002520 instead of +0.014019. The training choices and the signs of all six mean changes above hold. This check cannot establish the hardware polarity.

Even without H, the other reflections raise mean loss by 0.13 to 0.18 relative to direct sound. Interference and the normalization in spatial loss make the change depend on the starting field. These comparisons isolate simulated paths. They cannot separate the real roof signal in the recordings or justify a perfectly absorbing roof.

## Check roof arrivals before fitting

Can an early peak in the measured response establish which of the three placements to use? In this test, **matching the correct mouth angle never gives more hits than the best mismatched angle shift**. Keep all three placements as sensitivity cases. The data do not identify the installed roof clearance.

With the same local ZIP, run `python scripts/archive/fit_headliner.py --arrivals`. The [timing check](../../scripts/_arrivals/roof.py) uses all eight seats, including the four held out of the thickness fit. It does not select a placement, change the fit or use a material model.

### Geometry

1. At each seat choose the closest microphone to the **0° acoustic point**, breaking ties by channel order. Keep that microphone for all 11 angles. Use the [measured direction and 70 mm offset](IN_CAR_MCVAMPIRE.md#channel-order-and-coordinates) at each angle.
2. Translate the whole array and all 88 sources together at each placement. Trace unobstructed direct and first-order paths in the seated MPV without occupants. Use the shortest visible headliner path if several roof facets contribute. Divide the difference between its length and the direct distance by 343 m/s.
3. Include a seat in the peak check only if direct and roof paths exist at all angles and placements. This keeps the same recordings in every comparison. Seats 1 and 2 have no first-order roof path to their selected microphones. All 88 direct paths are visible.

The table gives simulated travel times for the forward-facing mouths. Each roof delay is **relative to direct sound** in milliseconds.

| Seat | Mic | Direct (ms) | Roof delay at 1.27 / 1.24 / 1.21 m | Eligible |
| ---: | ---: | ---: | --- | --- |
| 1 | 1 | 1.086 | — / — / — | no |
| 2 | 4 | 1.052 | — / — / — | no |
| 3 | 6 | 1.094 | 0.749 / 0.913 / 1.079 | yes |
| 4 | 13 | 0.948 | 0.801 / 0.973 / 1.145 | yes |
| 5 | 8 | 1.093 | 0.749 / 0.914 / 1.080 | yes |
| 6 | 10 | 0.921 | 0.747 / 0.919 / 1.091 | yes |
| 7 | 14 | 1.227 | 0.684 / 0.841 / 1.000 | yes |
| 8 | 12 | 0.897 | 0.760 / 0.933 / 1.107 | yes |

At the three heights respectively, 2, 7 and 3 sweeps have multiple first-order roof paths. Another surface produces a first-order arrival within two samples of the earliest roof path in 20, 4 and 2 sweeps. These counts describe predicted delays. They give no information on relative audibility.

### Measured peaks and controls

Use the original 24 kHz recordings. Start a 50-sample window at the first absolute maximum on the selected channel. That maximum occurs 0–3 samples after the first −20 dB crossing across all 88 sweeps. Its timing is a proxy for direct arrival. A nearby reflection or device response can shift it.

Normalize absolute amplitude by the channel peak. Use SciPy `find_peaks` on the window with minimum prominence 0.05, minimum spacing two samples and the two minimum heights below. The endpoints cannot be peaks. Count a recording once if any peak falls within the stated tolerance of the fractional predicted lag. One sample is about 41.7 µs.

Keep the measured peaks fixed. Order predictions by yaw (+90°, +60°, +45°, +30°, +15°, 0°, −15°, −30°, −45°, −60°, −90°). Shift these labels cyclically within each seat by the same number of positions. **Matches** uses the correct labels. **Shifted** gives the range across all ten nonzero shifts. **Invariant** counts recordings whose hit or miss is unchanged under every shift. All counts use the same 66 recordings. These shifts are correlated controls.

| Mic 1 Z (m) | Minimum height | Tolerance (samples) | Matches | Shifted | Invariant |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.27 | 0.10 | 1 | 19 | 16–22 | 43 |
| 1.24 | 0.10 | 1 | 16 | 12–17 | 46 |
| 1.21 | 0.10 | 1 | 19 | 16–19 | 41 |
| 1.27 | 0.10 | 2 | 31 | 32–34 | 54 |
| 1.24 | 0.10 | 2 | 24 | 24–27 | 52 |
| 1.21 | 0.10 | 2 | 31 | 30–33 | 51 |
| 1.27 | 0.15 | 1 | 7 | 4–9 | 56 |
| 1.24 | 0.15 | 1 | 9 | 7–10 | 55 |
| 1.21 | 0.15 | 1 | 5 | 3–9 | 55 |
| 1.27 | 0.15 | 2 | 13 | 12–14 | 60 |
| 1.24 | 0.15 | 2 | 13 | 11–16 | 56 |
| 1.21 | 0.15 | 2 | 8 | 8–12 | 53 |

At 1.27 m with a 0.10 minimum height and two-sample tolerance, 31 recordings match the geometric prediction. All shifted assignments give at least 32 matches. The outcome is unchanged for 54 of 66 recordings when the angle labels move. The [synthetic test](../../tests/test_roof_arrivals.py) separates the true delays from every shift when the predicted peaks are distinct. Real peaks alone cannot distinguish the roof from nearby surfaces, device ringing or later paths here. Survey the microphone-to-roof distances and obtain a direct reference for the source and microphone before fitting placement and impedance together.

## Sources

- Kaspar Müller and Tobias Wolff (Cerence GmbH), [*In-Car McVAMPIRE V1.0*](https://doi.org/10.5281/zenodo.12806684), Zenodo (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We translated the published coordinates and compared measured spectra with simulated transfer vectors. We also compared local peak times with predicted path delays across mouth angles.
- Tao Yang, Ferina Saati, Jean-Philippe Groby, Xiaoman Xiong, Michal Petrů, Rajesh Mishra, Jiří Militký and Steffen Marburg (2020), [*Characterization on Polyester Fibrous Panels and Their Homogeneity Assessment*](https://doi.org/10.3390/polym12092098), Table 1, sample 12. The panel supplies the original thickness and resistivity only. Its use on a rigid-backed cabin roof is illustrative.
