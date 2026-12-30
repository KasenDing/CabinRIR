# Can one roof parameter explain the measured array?

A thicker effective layer reduces the average error on the four held-out seats at all three assumed heights. **Visible direct sound alone gives a smaller error on every held-out seat.** All three fits reach the 25 mm search limit. Keep the [illustrative profile](../../configs/materials/illustrative_cabin.json) unchanged. The data do not establish an installed thickness.

## Reproduce the fit

Follow the [opt-in download](IN_CAR_MCVAMPIRE.md#download-and-inspect), then run these commands from the repository root. An optional positional argument selects another local ZIP. The [script](../../scripts/fit_headliner.py) verifies the archive before reading it. No fitted profile is written.

```bash
python -m pip install -e ".[geometry,rendering,calibration]"
python scripts/fit_headliner.py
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

## Sources

- Kaspar Müller and Tobias Wolff (Cerence GmbH), [*In-Car McVAMPIRE V1.0*](https://doi.org/10.5281/zenodo.12806684), Zenodo (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We translated the published coordinates and compared measured spectra with simulated transfer vectors.
- Tao Yang, Ferina Saati, Jean-Philippe Groby, Xiaoman Xiong, Michal Petrů, Rajesh Mishra, Jiří Militký and Steffen Marburg (2020), [*Characterization on Polyester Fibrous Panels and Their Homogeneity Assessment*](https://doi.org/10.3390/polym12092098), Table 1, sample 12. The panel supplies the original thickness and resistivity only. Its use on a rigid-backed cabin roof is illustrative.
