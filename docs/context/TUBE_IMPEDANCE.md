# Complex impedance in a tube

The first experiment varies backing and layer order. For multiple acquisitions on one mounting, see the [repeat check](#can-one-acquisition-predict-two-repeats). For separate measurements of a sheet and its backing, see the [screen comparison](#can-a-bare-backing-predict-a-covered-surface).

The six published sweeps allow a [passive surface fit](../specs/material_impedance_spec.md#fit-a-complex-impedance-sweep) and a check of how a change in backing affects reflection. **Count stack 14 as a consistency check only.** Its impedance is algebraically linked to three other columns to numerical precision. Reversing the stack exposes larger discrepancies and a passivity problem.

## Reproduce locally

Andrés Prieto, Jesús Carbajo, Jaime Ramis and Laura del Río (2019), [*Surface impedance of porous multilayers*, Figshare v2](https://doi.org/10.6084/m9.figshare.7898003.v2). The [versioned DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.7898003.v2) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The calculations below transform the authors' complex impedances to reflection coefficients and report aggregate errors. CabinRIR distributes no measurements or fitted coefficients.

Run the [synthetic tests](../../tests/test_tube_impedance.py) offline. To reproduce the tables, optionally download the four original CSVs to a fresh directory outside the repository. The [checker](../../scripts/archive/check_tube_impedance.py) verifies each file's SHA-256 and the common frequency grid before fitting. It makes no network requests.

```sh
python -m pip install -e ".[dev,calibration]"
python -m pytest tests/test_tube_impedance.py

data=$(mktemp -d)
fetch_tube_csv() {
    curl -fL "https://ndownloader.figshare.com/files/$1" -o "$data/surface_impedance_$2.csv"
}
fetch_tube_csv 14706971 sample_1
fetch_tube_csv 14706962 sample_4
fetch_tube_csv 14706965 samples_14
fetch_tube_csv 14706968 samples_41
OPENBLAS_NUM_THREADS=1 python scripts/archive/check_tube_impedance.py "$data"
```

### Specimens and conventions

- The deposit describes recycled foam **1** (32 mm) and fibrous material **4** (45 mm). Each has a rigid termination and a second sweep with 20 mm of air behind the layer. The two stacks have rigid backs. Assume the first digit faces the tube and test the reversed interpretation below.
- Use the 305 reported rows from 312.231 to 1948.755 Hz. Read N·s/m³ as Pa·s/m, pressure divided by velocity into the sample. All resistances are positive. Assume exp(+jωt) and the sample face as the reference plane. Use default air at 343 m/s and 412.972 Pa·s/m. Actual air conditions and the instrument convention are unconfirmed.
- J. Carbajo, A. Prieto, J. Ramis and L. Río-Martín (2019), [*A non-parametric fluid-equivalent approach for the acoustic characterization of rigid porous materials*](https://doi.org/10.1016/j.apm.2019.05.046), [preprint](https://iris.unitn.it/bitstream/11572/374028/3/preprint_acoustic_characterization_rigid_porous_materials_2019.pdf), Remark 1.1 and §6.2, gives the time convention and discusses a 45 mm and 32 mm pair in both orders. Section 6.1 describes a 30 mm single layer with a **25 mm** gap. Keep the deposit's dimensions and use 25 mm only as a sensitivity test. The files do not establish that these experiments are identical.

## Fit each complete surface

For each curve use eight passive branches. Fit 153 even-indexed rows starting at zero, including both endpoints. Reserve the other 152 rows. Report the largest absolute complex difference in pressure reflection, `R(Z) = (Z − Z₀)/(Z + Z₀)`. The example budget of 0.15 was chosen after inspection. This checks interpolation within a sweep. A new specimen would be a stronger test.

| Curve | Fit | Withheld |
| --- | ---: | ---: |
| 1 | 0.074140 | 0.066260 |
| 1 with gap | 0.056499 | 0.061707 |
| 4 | 0.076667 | 0.058174 |
| 4 with gap | 0.032108 | 0.039018 |
| 14 | 0.109057 | 0.102508 |
| 41 | 0.061406 | 0.053509 |

## Check the backing with the same fitted model

Keep the rigid-backed model for specimen 4 fixed and compare both backing conditions on the same 152 odd-indexed frequencies. Use the four verified CSVs in the fresh `$data` directory [above](#reproduce-locally). Run from the repository root. The temporary profile uses the `headliner` slot to exercise the [single-surface comparison](../specs/material_impedance_spec.md#compare-a-profile-with-a-local-sweep). This choice makes no claim about an installed headliner.

```sh
python - "$data" <<'PY'
import sys
from pathlib import Path

import numpy as np

from scripts.archive.check_tube_impedance import read_sweeps

data = Path(sys.argv[1])
f, z = read_sweeps(data)
with (data / "full.csv").open("x", encoding="utf-8") as out:
    np.savetxt(out, np.column_stack((f, z["4"].real, z["4"].imag)), delimiter=",")
for key, name in [("4", "rigid"), ("4 gap", "gap")]:
    rows = np.column_stack((f, z[key].real, z[key].imag))[1:-1:2]
    with (data / f"{name}.csv").open("x", encoding="utf-8") as out:
        np.savetxt(out, rows, delimiter=",")
PY
python -m cabinrir fit-impedance configs/materials/illustrative_cabin.json headliner \
    "$data/full.csv" --source-id tube --kind measurement --air 1.204 343 \
    --reference "Prieto et al. (2019), doi:10.6084/m9.figshare.7898003.v2, sample 4" \
    --conditions "45 mm fibrous layer in a tube, rigid termination, assumed default air" \
    --max-reflection-error 0.15 --output "$data/tube.json"
for name in rigid gap; do
    python -m cabinrir check-materials "$data/tube.json" --response headliner \
        --compare-impedance "$data/$name.csv"
done
```

| Target | RMS impedance difference (Pa·s/m) | RMS complex reflection difference | Peak reflection difference | Peak (Hz) | RMS unreflected fraction difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rigid | 17.963 | 0.016891 | 0.058174 | 371.448 | 0.016474 |
| 20 mm air gap | 265.702 | 0.592175 | 0.762426 | 1921.838 | 0.096906 |

The fitted profile covers 312.231–1948.755 Hz. Its digest identifies the converted three-column `full.csv`. The [checker](../../scripts/archive/check_tube_impedance.py) verifies the four original files separately. In a synthetic array check the default 200–7000 Hz interval was rejected. Using `--design-band 313 1948` gave a usable 513–1748 Hz passband.

The rigid result reproduces the withheld maximum above. Using the same model with the gap sweep raises RMS reflection error by a factor of about 35. This is a deliberate mounting mismatch. The fitted impedance represents the full rigid-backed assembly. Its coefficients alone cannot predict the effect of changing the gap.

### Reject a changed mounting before export

Use the same verified files and `$data` as [above](#reproduce-locally). Keep **all 305 frequencies** for this check. Treat the 20 mm gap sweep as a second run deliberately made under different conditions. Both fit commands below should report an error and leave no output profile. The [repeat option](../specs/material_impedance_spec.md#check-a-second-measurement-before-export) cannot identify the cause of disagreement.

```sh
python - "$data" <<'PY'
import sys
from pathlib import Path
import numpy as np
from scripts.archive.check_tube_impedance import read_sweeps

data = Path(sys.argv[1])
f, z = read_sweeps(data)
for key in ("1", "4"):
    for suffix in ("", " gap"):
        a = z[key + suffix]
        with (data / f"{key}{suffix.strip()}.csv").open("x", encoding="utf-8") as out:
            np.savetxt(out, np.column_stack((f, a.real, a.imag)), delimiter=",")
PY
for key in 1 4; do
    python -m cabinrir fit-impedance configs/materials/illustrative_cabin.json headliner \
        "$data/$key.csv" --repeat "$data/${key}gap.csv" --source-id tube \
        --kind measurement --air 1.204 343 --max-reflection-error 0.15 \
        --reference "Prieto et al. (2019), doi:10.6084/m9.figshare.7898003.v2, sample $key" \
        --conditions "Rigid versus 20 mm backing cavity, assumed default air. Deliberate mismatch." \
        --output "$data/rejected-$key.json"
done
```

| Specimen | Peak model to gap | Hz | Peak rigid to gap | Hz |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.360603 | 1948.755 | 0.372474 | 877.478 |
| 4 | 0.762687 | 1948.755 | 0.766226 | 1921.838 |

The largest errors against the frozen models occur at the upper endpoint. The earlier odd-row comparison omits that frequency. Both rigid-backed fits pass their own interpolation checks. A repeat on an unchanged installation is still needed to assess reproducibility.

## Predict a second mounting with the same layer

**Changing only the gap improves the prediction for both specimens, in both directions.** A fitted flow resistivity can still depend on the mounting and the frequency band.

Run the same [checker](#reproduce-locally) with the four verified files. Fit a homogeneous [Miki layer](../specs/material_impedance_spec.md#33-equivalent-fluids) to one mounting at a time. Keep the reported thickness, air and rigid termination fixed. Search positive multiples of 50 Pa·s/m² that satisfy *f*max < *σ* < 100 *f*min on the entire grid. Select the lowest mean squared complex reflection error on even indices starting at zero, breaking ties toward lower resistivity. The search step controls numerical resolution. It represents no measurement precision.

Use only odd indices for the three RMS errors below. **Same** tests the fitting mount. **Changed** and **Fixed** both target the other measurement of that specimen. Changed uses the target gap with the selected layer. Fixed keeps the fitting gap as a control. The second sweep never enters selection.

| Last Hz | Held out | Specimen | Fit gap (mm) | σ (Pa·s/m²) | Grid | Same | Changed | Fixed |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1948.755 | 152 | 1 | 0 | 23750 | interior | 0.098244 | 0.112159 | 0.347330 |
| 1948.755 | 152 | 1 | 20 | 21250 | interior | 0.105186 | 0.103171 | 0.232614 |
| 1948.755 | 152 | 4 | 0 | 1950 | lower | 0.047737 | 0.087912 | 0.572889 |
| 1948.755 | 152 | 4 | 20 | 1950 | lower | 0.087912 | 0.047737 | 0.603711 |
| 1496.558 | 110 | 1 | 0 | 21650 | interior | 0.064049 | 0.091895 | 0.353661 |
| 1496.558 | 110 | 1 | 20 | 19250 | interior | 0.082410 | 0.069579 | 0.251574 |
| 1496.558 | 110 | 4 | 0 | 1750 | interior | 0.050537 | 0.071804 | 0.515709 |
| 1496.558 | 110 | 4 | 20 | 1500 | lower | 0.054515 | 0.053500 | 0.539394 |

For specimen 1, fitting the rigid mounting selects 23,750 Pa·s/m² over the full band. Fitting the 20 mm cavity selects 21,250 Pa·s/m² for the same foam. For specimen 4, both fits select the **lowest admissible grid point**. Limiting both sweeps to 1500 Hz (last row at 1496.558 Hz) lowers that edge to 1500 Pa·s/m² and the selections diverge. Do not apply either reduced-band selection to the original band. The fitted values describe these trials only. Keep independent flow measurements and installation details with a candidate before using it to set [sampling bounds](../specs/material_impedance_spec.md#4-sampling-material-profiles).

### Does one cavity explain the measured complex reflection?

**For specimen 4, a different air gap at each frequency leaves a peak error floor of 0.091. One depth across the band raises that floor to 0.123.** An illustrative 0.10 limit would miss this incompatibility with the per-frequency check alone.

Freeze the full-band layers selected on the rigid mount above. Use the 152 odd rows of the measured 20 mm cavity sweeps and the [same air and phase convention](#specimens-and-conventions). Each entry below is a peak absolute complex pressure reflection error. For the last column allow 0–60 mm behind the same layer and minimize the peak over one shared depth.

| Specimen | Any depth per frequency | Reported 20 mm | Best shared depth (mm) | Shared peak |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.13938 | 0.14865 | 22.529 | 0.13938 |
| 4 | 0.09097 | 0.13682 | 19.453 | 0.12326 |

Use the four [verified CSVs](#reproduce-locally) in `$data` from the repository root.

```sh
python - "$data" <<'PY'
import sys
from pathlib import Path

from scripts.archive.check_tube_impedance import AIR, fit_layer, read_sweeps, reflection
from cabinrir.materials._backing import backing_errors, shared_gap_bounds

f, z = read_sweeps(Path(sys.argv[1]))
for key, thickness in (("1", 0.032), ("4", 0.045)):
    layer, _ = fit_layer(f, z[key], thickness, 0.0)
    test = f[1::2]
    target = reflection(z[key + " gap"][1::2])
    print(key, max(backing_errors((layer,), test, target, air=AIR)[2]))
    for limits in ((0.020, 0.020), (0.0, 0.060)):
        print(shared_gap_bounds((layer,), test, limits, air=AIR, reflection=target))
PY
```

Each tuple gives the [lower bound, achieved peak and tested depth in metres](../specs/material_impedance_spec.md#can-one-rear-gap-explain-the-whole-sweep). The search uses the target sweep to choose depth. Only the reported 20 mm column tests a mounting fixed before seeing that sweep. A cavity alone cannot bring either frozen layer within 0.10 in this range. This comparison leaves the cause of the residual open.

## Can the fitted layers predict a stack?

Freeze the two [single-layer selections](#predict-a-second-mounting-with-the-same-layer) for each band and training mount. Stack specimen 4 in front of 1 with perfect contact and a rigid termination. Remove the training cavity even if both single-layer fits used it. Keep the same air, thicknesses and frequency limits. Neither stacked sweep contributes to these selections.

Run the [tube checker](#reproduce-locally) to reproduce the table. Compare three predictions against the **same odd rows of 41**. Use the [production layer model](../specs/material_impedance_spec.md#ordered-porous-layers-and-rear-air-gap) in order 41, reverse the layers as a control, then approximate the original order with [passive discrete branches](../specs/pffdtd_boundary.md#fit-and-acceptance). The [dependence check](#check-whether-the-targets-are-independent) below disqualifies the published 14 column as a second independent target. Failing that identity for 41 leaves its acquisition history unresolved.

Use the Cartesian 8 PPW time step 0.999 / (√3 × 2000 × 8) s and up to eight branches. Fit the predicted impedance over each listed band starting at 312.231 Hz. Keep the tube comparison's assumed air at 343 m/s. Only the clock is borrowed from the cabin experiment. This checks the local boundary transfer without running a propagation solver.

| Last Hz | Held out | Fit gap (mm) | 41 | Reversed | Discrete | Discrete vs 41 model | Fit peak |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1948.755 | 152 | 0 | 0.067791 | 0.441194 | 0.067797 | 0.000632 | 0.002216 |
| 1948.755 | 152 | 20 | 0.067044 | 0.413933 | 0.066981 | 0.000530 | 0.002213 |
| 1496.558 | 110 | 0 | 0.049030 | 0.447129 | 0.049066 | 0.000395 | 0.001849 |
| 1496.558 | 110 | 20 | 0.053429 | 0.408813 | 0.053472 | 0.000504 | 0.002345 |

The first four error columns report RMS complex reflection differences on held-out rows. **Discrete vs 41 model** isolates the extra error from representing the ordered layers with discrete branches. **Fit peak** is the maximum sampled difference between those two predictions on the fitter's refined frequency grid, with a budget of 0.02.

Reversing the layers raises RMS error in all four cases. The discrete approximation contributes less than 0.00064 RMS, much smaller than the 0.049–0.068 disagreement between the layer model and the published target. These four rows reuse the same two specimens. A good numerical approximation cannot establish the mounting, independent repeatability or a range for vehicle materials. The [double-thickness automotive trim](MATERIAL_CHECKS.md#two-commercial-automotive-trims) gives a separate example where reusing fitted parameters even predicts the wrong sign for the absorption change.

## Can a passive backing rescue the reversed order?

**With specimen 1 in front, no passive backing exactly matches the complex target at any of the held-out frequencies.** With 4 in front, all the points are individually compatible. These results assume the [same air, sign and face plane](#specimens-and-conventions) as the stack check.

Run the [tube checker](#reproduce-locally) and find the table headed “Odd rows of 41”. Keep each [single-layer fit](#predict-a-second-mounting-with-the-same-layer) fixed. Replace everything behind that layer with an arbitrary passive load. The gap column describes the fitting mount. The target remains the odd rows of 41 even when the model order changes. The [pressure reflection bounds](../specs/material_impedance_spec.md#can-changing-the-backing-explain-the-sweep) use a separate load at each frequency.

| Last Hz | Fit gap (mm) | Front | Magnitude outside | Complex outside | RMS floor | Peak floor | Peak Hz |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1948.755 | 0 | 4 | 0/152 | 0/152 | 0.000000 | 0.000000 | — |
| 1948.755 | 0 | 1 | 69/152 | 152/152 | 0.339891 | 0.489872 | 823.645 |
| 1948.755 | 20 | 4 | 0/152 | 0/152 | 0.000000 | 0.000000 | — |
| 1948.755 | 20 | 1 | 53/152 | 152/152 | 0.308184 | 0.450578 | 823.645 |
| 1496.558 | 0 | 4 | 0/110 | 0/110 | 0.000000 | 0.000000 | — |
| 1496.558 | 0 | 1 | 21/110 | 110/110 | 0.366556 | 0.457194 | 823.645 |
| 1496.558 | 20 | 4 | 0/110 | 0/110 | 0.000000 | 0.000000 | — |
| 1496.558 | 20 | 1 | 14/110 | 110/110 | 0.328722 | 0.415371 | 823.645 |

The two count columns show how many rows fall outside the allowed range when comparing magnitude alone or complex reflection. The remaining columns report the minimum possible RMS and peak complex errors and the first peak frequency. For the 20 mm fit through 1496.558 Hz, magnitude alone leaves 96 of 110 points compatible with specimen 1 in front. Retaining phase rules out all 110 under these assumptions.

The fitted fronts, bands and measurements overlap across rows. These counts describe model compatibility at the reported values. They cannot resolve measurement uncertainty, identify the actual mounting or verify a single backing across the band.

## Where does the rear load start?

For stack 41, keep the 45 mm front layer fitted to rigid-backed specimen 4. It reaches the lower grid limit above. Replace the rear Miki layer with a [passive termination](../specs/material_impedance_spec.md#specify-the-load-behind-a-lining) fitted to specimen 1. The two single-specimen fits use even rows. Compare against the same 152 odd rows of 41 without tuning on the stack.

```sh
OPENBLAS_NUM_THREADS=1 python - "$data" <<'PY'
import sys
from pathlib import Path

import numpy as np
from scripts.archive.check_tube_impedance import AIR, fit_layer, read_sweeps, reflection

from cabinrir.calibration.impedance import fit_impedance
from cabinrir.materials import PorousStack

f, z = read_sweeps(Path(sys.argv[1]))
test = f[1::2]
target = reflection(z["41"][1::2])
front, edge = fit_layer(f, z["4"], 0.045, 0.0)
print(front, edge)
for name in ("1", "1 gap"):
    fit = fit_impedance(f, z[name], air=AIR, max_branches=8, max_reflection_error=0.15)
    for gap in (0.0, 0.020):
        stack = PorousStack((front,), air_gap=gap, termination=fit.model)
        error = abs(reflection(stack.surface_impedance(test, air=AIR)) - target)
        print(name, gap, np.sqrt(np.mean(error**2)), error.max(), test[error.argmax()])
PY
```

| Specimen 1 mounting in the fit | Air between 4 and the load | RMS error in R | Peak error | Peak Hz |
| --- | ---: | ---: | ---: | ---: |
| Rigid | 0 mm | 0.04465 | 0.06995 | 1082.043 |
| Rigid | 20 mm | 0.21606 | 0.28833 | 791.345 |
| 20 mm rear gap | 0 mm | 0.23889 | 0.30180 | 888.245 |
| 20 mm rear gap | 20 mm | 0.30427 | 0.44615 | 619.080 |

Only the first row represents the intended mounting. A gap **between** specimens gives a different prediction from the same depth **behind** specimen 1. The last control includes both spaces. Record which air space the fitted load already contains before adding another. The result tests this tube assembly with the assumed air and layer order. It cannot establish an installed roof gap.

## Predict both layer orders

Assume a linear, symmetric reciprocal front layer with pressure reflection *r* and transmission *t*, referenced to the same air on both sides. Write *A* and *B* for its rigid and gap-backed reflections, *g* for the air gap's round trip, and *b* for the rigid-backed rear layer's reflection. Compute at each frequency separately.

```text
g = exp(−4πj f d / c)
r = (B − g A) / (1 − g + g (B − A))
t² = (A − r) (1 − r)
Rstack = r + t² b / (1 − r b)
σmax = max(|r + t|, |r − t|)
```

The transmission sign cancels. A passive scattering matrix requires σmax ≤ 1. Predict from the three single-layer columns only, either raw or fitted. Score against the raw stack CSV on all 305 rows. Each error is the root mean square or maximum of the absolute complex reflection difference. The swapped controls change only the target.

| Inputs | Gap (mm) | Order | Target | RMS | Peak | Peak (Hz) | Max σ |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Raw | 20 | 14 | 14 | 0.002496 | 0.004139 | 452.197 | 0.969457 |
| Raw | 20 | 41 | 41 | 0.044471 | 0.179875 | 457.581 | 1.333542 |
| Raw | 20 | 14 | 41 | 0.401786 | 0.469123 | 936.694 | 0.969457 |
| Raw | 20 | 41 | 14 | 0.431465 | 0.502853 | 942.078 | 1.333542 |
| Raw | 25 | 14 | 14 | 0.078097 | 0.115679 | 522.180 | 0.965404 |
| Raw | 25 | 41 | 41 | 0.137152 | 0.209244 | 1948.755 | 1.168651 |
| Fit | 20 | 14 | 14 | 0.020485 | 0.117544 | 430.664 | 0.989939 |
| Fit | 20 | 41 | 41 | 0.039435 | 0.163071 | 457.581 | 0.966881 |

The reported gap and assumed order give lower RMS errors than either control. With material 4 in front, the 20 mm inversion gives σmax = 1.333542 at 366.064 Hz and 1.139207 at 371.448 Hz. Both rows also fail at 25 mm. Keep those rows in the comparison. A passive surface fit for each mounting cannot guarantee passivity of the inferred two-port. Smoothing removes these observed violations but does not prove causality or passivity between samples.

## Check whether the targets are independent

Use a second calculation in SI impedance. Let *u* and *v* denote the front layer on rigid and gap backings, *w* the rear layer on a rigid backing and *L* the air gap's input impedance. Symmetry gives the following relation for stack impedance *x*.

```text
x = u + (v − u) (L + u) / (w + u)
L = (x − u) (w + u) / (v − u) − u
ρ = j L tan(2π f d / c) / c
```

Substitute each stack target into the last two equations with *d* = 0.020 m and *c* = 343 m/s. Compare the implied complex density across frequencies with its real mean. A maximum relative deviation below 10⁻¹² flags a numerical identity.

- **14** gives 1.213 kg/m³ with maximum deviation below 4 × 10⁻¹⁵ kg/m³. This inferred constant explains the near match. The main table retains default air. The identity cannot tell us which columns were derived or how.
- **41** gives a mean of 1.236290 kg/m³ and maximum deviation 0.4074 kg/m³. The same identity fails, leaving the discrepancy and its cause open.

These results support a test of the fitting code and mounting assumptions. They supply no installed cabin boundary, scattering fraction or between-vehicle variation.

## Can one acquisition predict two repeats?

**Withholding frequencies alone missed three failures.** For 21 assemblies the r1 fit passed on both the training and withheld frequencies. At the same error limit, all 21 passed on r2 but only 18 passed on r3. Including every acquisition in the [repeat check](../specs/material_impedance_spec.md#check-a-second-measurement-before-export) changes the export decision even with the mounting fixed.

### Reproduce the repeat check

Bifa Chen and Haoyu Ren (2026), [*Normal-incidence acoustic data for perforated plates with stepwise apertures backed by TPMS cores*, Zenodo v2.0](https://doi.org/10.5281/zenodo.23494742), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [checker](../../scripts/archive/check_tube_repeats.py) verifies the archive digest, reads the individual spectra locally and computes the exclusions, fits and peak differences below. No external code runs. The [offline tests](../../tests/test_tube_repeats.py) use synthetic signals.

```sh
python -m pip install -e ".[dev,calibration]"
python -m pytest tests/test_tube_repeats.py
data=$(mktemp -d)
archive="$data/TPMS_PPSA_dataset_v2.0.zip"
curl -fL https://zenodo.org/api/records/23494742/files/TPMS_PPSA_dataset_v2.0.zip/content -o "$archive"
OPENBLAS_NUM_THREADS=1 python scripts/archive/check_tube_repeats.py "$archive"
```

- Use the 100 mm B&K 4206 tube, front face, exp(+*jωt*) and recommended 340–1600 Hz range (README §§3, 5). The software defaults in `acquisition_settings.csv` give 1.202 kg/m³ and 343.24 m/s, hence 412.57448 Pa·s/m (listed as 412.6). Actual air conditions were unmeasured.
- Keep all eight face sheets with Primitive, Gyroid or Diamond cores. Omit the empty-cavity series because of the authors' resonance-order warnings. Each configuration has three acquisitions **without remounting**. Use the release labels r1–r3 as identifiers, without assuming time order.
- Check each complex pressure ratio against its normalized impedance to 10⁻¹². These columns are algebraically related. Screen individual spectra before averaging. Of 72 acquisitions, seven have a point with |*R*| ≥ 1 in band. Exclude the entire affected triplet in each case (A5-P, A5-G and A5-D). The specimen flags name A5-D but do not flag A5-P or A5-G. No clipping or frequency removal inside the band.
- Reuse the [eight-branch limit and 0.15 example budget](#fit-each-complete-surface). Train on 316 even indices of r1 and check 315 withheld odd indices. Freeze the model and check all 631 frequencies in each repeat. Each entry below is the peak absolute complex pressure reflection difference. The table shows one passing example and all failures.

| Assembly | r1 training | r1 withheld | r2 | r3 | r3 peak Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1-G | 0.046061 | 0.044096 | 0.042195 | 0.041816 | 592 |
| A1-D | 0.063211 | 0.062690 | 0.133534 | 0.156845 | 696 |
| A8-G | 0.055107 | 0.057834 | 0.059690 | 0.274929 | 832 |
| A8-D | 0.049505 | 0.052309 | 0.146393 | 0.222672 | 886 |

### Check the export decision

After verifying the archive above, extract only frequency and the two signed pressure components. Use the [headliner zone](../../configs/examples/layered_headliner.json) as a placeholder. The fit replaces its stack and retains its assumed scattering. Keep this tube control outside vehicle simulations.

```sh
sample=A1-G
for run in 1 2 3; do
    unzip -p "$archive" "data/replicates/${sample}_r$run.csv" |
        awk -F, 'NR > 1 && $1 >= 340 {print $1 "," $3 "," $4}' > "$data/$sample-r$run.csv"
done
python -m cabinrir fit-impedance configs/examples/layered_headliner.json headliner \
    "$data/$sample-r1.csv" --reflection --air 1.202 343.24 \
    --repeat "$data/$sample-r2.csv" --repeat "$data/$sample-r3.csv" \
    --source-id tube --kind measurement --max-branches 8 --max-reflection-error 0.15 \
    --reference "Chen and Ren v2, doi:10.5281/zenodo.23494742, $sample r1, r2, r3" \
    --conditions "B&K 4206, front face, fixed mounting, software-default air. Tube test only." \
    --output "$data/$sample.json"
```

A1-G writes just the headliner zone. [Replay the fit](../specs/material_impedance_spec.md#replay-a-fitted-profile) by changing only `--output` to `--verify`. Then omit both `--repeat` options during replay. The coefficients still match, but verification fails at `sources.tube` because the repeat checks are missing. This distinction holds for all 18 assemblies that passed with both repeats.

Repeat the original export with `sample=A8-G`. The command rejects r3 at 832 Hz and writes nothing. The r1 and r3 reflections differ by up to 0.254431 at 824 Hz. Swapping the two repeat arguments preserves the export decision but changes the recorded order.

For a failure followed by a pass, use `sample=A6-D` with `--max-reflection-error 0.10` in the same block. The frozen fit misses r2 (0.100450 at 878 Hz) and passes r3 (0.056050 at 904 Hz). Both results appear on standard error. The failed repeat still blocks export.

### Can another core pass as a repeat?

**Yes.** Fit A1-G r1 as above and substitute A1-P r2 and r3. The face sheet is A1 in both cases, but the Gyroid core has changed to Primitive. Both peak errors (0.073262 and 0.077270 at 476 Hz) pass the example limit of 0.15. The pressure data alone would allow export.

To catch this substitution, prepare the three A1-G CSVs in the [export example](#check-the-export-decision). Record the intended group before selecting files for comparison. The fixture labels below refer to this tube test only.

```sh
{
    echo 'run,specimen,mounting,site,setup,sha256'
    for run in 1 2 3; do
        digest=$(sha256sum "$data/A1-G-r$run.csv" | cut -d' ' -f1)
        echo "r$run,A1-G,fixed,front,BK4206,$digest"
    done
} > "$data/runs.csv"
python -m cabinrir compare-sweeps "$data/A1-G-r1.csv" "$data/A1-G-r2.csv" "$data/A1-G-r3.csv" \
    --acquisition-log "$data/runs.csv" --reflection --air 1.202 343.24
```

Add the same [log option](../specs/material_impedance_spec.md#match-sweeps-to-acquisition-records) to the fit with a new output name. Replacing a file with a different core or omitting a repeat now blocks export. With matching logs the decisions for all 21 assemblies stay the same ([#448](https://github.com/KasenDing/CabinRIR/issues/448)).

### Can any response meet the limit?

Use the three CSVs from [the export example](#check-the-export-decision). Set `sample=A1-G` for the first comparison. This [comparison of all runs](../specs/material_impedance_spec.md#compare-sweeps-before-fitting) requires no profile.

```sh
python -m cabinrir compare-sweeps "$data/$sample-r1.csv" "$data/$sample-r2.csv" \
    "$data/$sample-r3.csv" --reflection --air 1.202 343.24
```

Halve each reported peak difference to get the lower bound for that pair. At normal incidence A1-G gives 0.012171 (r1/r2), 0.018425 (r1/r3) and 0.020447 (r2/r3). Adding `--max-reflection-error 0.020` rules out a common response **only because of the last pair**, at 604 Hz. Comparing each run with r1 alone would miss this conflict.

**A6-G needs all three runs.** Repeat the extraction with `sample=A6-G` and add `--max-reflection-error 0.0587` to the command. The largest half-distance is 0.058589 at 596 Hz. The smallest disk covering all three normal reflections there has radius 0.058744. The command names the three runs and exits with status 2. This limit was chosen after inspection to separate the decisions.

Across the [21 eligible assemblies](#reproduce-the-repeat-check) the normal-incidence disk radius exceeds the largest normal half-distance at 2,750 of 13,251 specimen-frequency combinations. Only A6-G changes the normal peak over the full band. Run again with `--all-angles` to include [joint oblique predictions](../specs/material_impedance_spec.md#why-three-runs-can-disagree-at-an-oblique-angle) assuming local reaction.

**At 1518 Hz all three A1-G runs matter.** Select just the 1518 Hz row from each A1-G CSV and use `--all-angles --max-reflection-error 0.10`. Each pair is compatible with the limit. Together the runs require at least 0.101721 at cos θ ≈ 0.025490. On the full grid the A1-G bound rises from 0.131907 to 0.133301 at 1482 Hz, cos θ ≈ 0.020057. These near-grazing values are predictions from normal measurements.

Compared with checking all pairs over angle and triples only at normal incidence, the joint angular check raises the bound by more than 16 float64 epsilons at 2,744 specimen-frequency combinations. Only A1-G changes its full-band peak. The counts of excluded assemblies at both original limits stay the same.

| Limit | Normal incidence | All angles under local reaction |
| ---: | ---: | ---: |
| 0.10 | 2 (A8-G, A8-D) | 6 (A1-G, A1-D, A6-D, A7-G, A8-G, A8-D) |
| 0.15 | 0 | 3 (A7-G, A8-G, A8-D) |

The three normal-incidence failures at 0.15 with the frozen r1 fits remain unexplained by this bound alone. In contrast, for A8-G at 0.10 the r1/r3 difference at 824 Hz forces at least 0.127215 error in one of the two runs. Changing the optimizer or increasing the branch count cannot overcome this discrepancy. Check the measurements and setup before changing the model.

### Does moving the plane change the repeat check?

**The normal-incidence bound stays the same. The oblique prediction can change.** For the [three measurements per assembly](#can-any-response-meet-the-limit), removing the same lossless air path from each sweep rotates all normal reflection coefficients at a frequency by the same angle. Their smallest enclosing disk keeps its radius. Converting those rotated values to an impedance and assuming local reaction at the new plane changes the angular response.

Use the [original CSV extraction](#check-the-export-decision) with `sample=A7-G`. Compare two separate runs, first at the reported face and then assuming 5 mm of extra air. The second distance is a sensitivity test. It has no support as a correction to this dataset.

```sh
for distance in 0 0.005; do
    python -m cabinrir compare-sweeps "$data/$sample-r1.csv" "$data/$sample-r2.csv" \
        "$data/$sample-r3.csv" --reflection --air 1.202 343.24 --all-angles \
        --front-air-m "$distance"
done
```

| Assembly | Normal bound at either plane | All angles at face | All angles after 5 mm |
| --- | ---: | ---: | ---: |
| A7-G | 0.043194 | 0.160695 | 0.100023 |
| A8-D | 0.107026 | 0.157860 | 0.146033 |
| A8-G | 0.127215 | 0.152491 | 0.168530 |

Across the 21 eligible assemblies, the first two rows would stop ruling out a common response at 0.15. A8-G would still exceed the limit. The peaks use the assumed local response, with no oblique measurement. Check the physical reference plane before interpreting the result.

**If the plane changes between runs**, use the [relative shift check](../specs/material_impedance_spec.md#could-the-probe-have-moved-between-runs) on the same extracted CSVs with `sample=A8-D`, then `sample=A8-G`. Both commands exit with status 2 at the reported planes.

```sh
python -m cabinrir compare-sweeps "$data/$sample-r1.csv" "$data/$sample-r3.csv" \
    --reflection --air 1.202 343.24 --relative-plane-m 0.001 --max-reflection-error 0.10
```

For A8-D, shifting r3 by +1 mm lowers the maximum half-distance from 0.107026 to 0.099809. For A8-G it falls from 0.127215 to 0.122534, still above 0.10 for every allowed shift. Across the 63 pairs on [21 fixed mountings](#reproduce-the-repeat-check), three exceed 0.10 at the reported planes. Only A8-D r1/r3 crosses below it. The ±1 mm range tests sensitivity. These data establish no probe motion or vehicle tolerance.

### How sensitive is the decision?

For each limit, refit each acquisition in turn and require both other acquisitions to pass. Counts are out of 21 assemblies. The final column requires success for every choice of primary run.

| Peak limit | r1 primary | r2 primary | r3 primary | All three choices |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 15 | 16 | 14 | 13 |
| 0.15 | 18 | 20 | 18 | 18 |
| 0.20 | 19 | 20 | 19 | 19 |

Choose the limit and primary run before inspecting the repeats. These values test the procedure under one fixture and drive setting. They do not measure variation after remounting, identify a cause for the discrepancies or establish a tolerance for installed cabin trim.

### Does the normal fit hold at other angles?

**At a peak limit of 0.15, 18 of 21 assemblies passed all three sweeps at normal incidence. Only one of those fits stayed within the limit at every angle under local reaction.** The tube supplied normal-incidence measurements only. The following comparison tests sensitivity to fitting error when using that impedance in a local plane-wave model.

Reuse the [same archive, exclusions and frequency grid](#reproduce-the-repeat-check). Keep r1 as the primary run. From the repository root, run

```sh
OPENBLAS_NUM_THREADS=1 python scripts/archive/check_tube_repeats.py "$archive" --all-angles
```

The first two columns freeze each original normal fit. At each frequency compare its reflection with that predicted from each measured impedance under the same [local reaction assumption](../specs/material_impedance_spec.md#check-a-fit-at-oblique-incidence). For angles from normal to 60°, constrain the maximizing cosine to [0.5, 1]. For all angles use 0 < *u* ≤ 1. Each column reports the largest absolute complex difference over all three sweeps.

The last three columns use the optional angular fit with the same branch limit and budget. Only r1 training rows can change the fit. Eight assemblies passed both r1 subsets. Four of those passed both repeats as well, A2-P, A2-G, A2-D and A4-P.

| Assembly | Frozen through 60° | Frozen all angles | Checked r1 | Checked r2 | Checked r3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A2-P | 0.080570 | 0.133047 | 0.126509 | 0.125393 | 0.133047 |
| A2-G | 0.088010 | 0.193165 | 0.108011 | 0.113387 | 0.110881 |
| A4-D | 0.131996 | 0.187507 | 0.139022 | 0.134027 | 0.157786 |
| A6-D | 0.161602 | 0.269181 | 0.146059 | 0.254442 | 0.150985 |

- **Angle matters even below grazing.** Sixteen original fits passed through 60°. A6-D passed at normal incidence but missed at 60° on r2 at 878 Hz. A2-P passed the wider check unchanged.
- **Training and repeats answer different questions.** On A2-G the angular retry brought all three peaks below 0.15. On A4-D the frozen result after the retry missed r3 at 580 Hz. To reproduce both decisions, repeat the [CSV export](#check-the-export-decision) with `--all-angles` and a fresh output path for each assembly.

This test supplies no measured oblique response or vehicle installation data. A [discrete wave check](../specs/pffdtd_boundary.md#check-oblique-incidence) compares a different pair of responses, the fitted continuous model and its discrete approximation.

### Check a saved profile on a repeat

Run the [export example](#check-the-export-decision) with `sample=A2-G` and the normal fit. Keep that JSON file. To [check the same coefficients](../specs/material_impedance_spec.md#check-a-saved-model-against-a-reflection-limit) against r2, only the `materials` extra is needed.

```sh
python -m cabinrir check-materials "$data/$sample.json" --response headliner \
    --compare-impedance "$data/$sample-r2.csv" --reflection --air 1.202 343.24 \
    --max-reflection-error 0.15
```

The normal peak is 0.059300 at 612 Hz. Append `--all-angles` to the same command. It exits with status 2 and reports 0.193165 at 1592 Hz, $\cos\theta \approx 0.088932$ (84.90° from the normal). Sampling every 15° from normal through 75° would give only 0.131015. These angles are predictions under local reaction.

The 0.113387 value for r2 in the [table above](#does-the-normal-fit-hold-at-other-angles) comes from running `fit-impedance --all-angles`. That command can change the model using r1. Use `check-materials` to evaluate the profile already used for a simulation.

#### Check both repeats in one command

Prepare `sample=A6-D` with the [export example](#check-the-export-decision). Fit r1 at 0.15 and omit both `--repeat` options. Keep the coefficients fixed and check the two other acquisitions at 0.10.

```sh
python -m cabinrir check-materials "$data/$sample.json" --response headliner \
    --compare-impedance "$data/$sample-r2.csv" --compare-impedance "$data/$sample-r3.csv" \
    --reflection --air 1.202 343.24 --max-reflection-error 0.10
```

Read both results on standard error. The peak for r2 is 0.100450 at 878 Hz, just over the limit. For r3 it is 0.056050 at 904 Hz. Reversing the two files reverses the reports and still gives exit status 2.

Across the [21 eligible assemblies](#reproduce-the-repeat-check), 18 pass r2, 16 pass r3 and **15 pass both**. Both file orders give the same 15 as checking each file separately. [Multiple comparisons](../specs/material_impedance_spec.md#check-several-files-against-one-profile) keep the original profile and never refit r1.

**Can a wrong file still pass at 0.10?** For A1-G, keep r2 and r3 from the [original log](#can-another-core-pass-as-a-repeat). Use the A1-G profile from the [export example](#check-the-export-decision) or fit r1 alone. The command checks each file against its recorded digest before scoring it.

```sh
awk -F, 'NR == 1 || $1 == "r2" || $1 == "r3"' "$data/runs.csv" > "$data/repeats.csv"
python -m cabinrir check-materials "$data/A1-G.json" --response headliner \
    --compare-impedance "$data/A1-G-r2.csv" --compare-impedance "$data/A1-G-r3.csv" \
    --acquisition-log "$data/repeats.csv" --reflection --air 1.202 343.24 --max-reflection-error 0.10
```

Replace just the r2 path with the [corresponding A1-P file](#check-the-export-decision). Its peak error of 0.073262 meets the limit. The log rejects the substitution and the report still gives the A1-G r3 result.

For each of the 21 r1 fits, swap either r2 or r3 for the same run number from either other core with the same face design. **4 of 84** substituted pairs pass numerically, all between A1-G and A1-P. In 56 cases a previously passing pair now fails. The original logs catch all 84 swaps and leave all 21 correct pair decisions unchanged. The same four swaps escape the [absorption interval check](#which-repeat-conflict-needs-phase) at 0.10. Use separate logs for the interval files.

### Which repeat conflict needs phase?

**At a limit of 0.10 the absorption intervals alone rule out A8-G. The complex readings also rule out A8-D.** This comparison uses all three measurements together before fitting. Use the [original archive and exclusions](#reproduce-the-repeat-check) with the same 631 frequencies per run. The released absorption column is rounded. Allow ±0.000005, clipped to [0, 1]. The fractions 1 − |*R*|² computed from the same 39,753 complex readings all lie within these intervals.

```sh
sample=A8-D
for run in 1 2 3; do
    unzip -p "$archive" "data/replicates/${sample}_r$run.csv" |
        awk -F, 'BEGIN {print "Hz,alpha_min,alpha_max"}
            NR > 1 && $1 >= 340 {
                lo = $2 - 0.000005
                hi = $2 + 0.000005
                printf "%d,%.7f,%.7f\n", $1, (lo < 0 ? 0 : lo), (hi > 1 ? 1 : hi)
            }' > "$data/$sample-a$run.csv"
done
python -m cabinrir compare-sweeps "$data/$sample-a1.csv" "$data/$sample-a2.csv" \
    "$data/$sample-a3.csv" --absorption --max-reflection-error 0.10
```

Compare the [common error bounds](../specs/material_impedance_spec.md#compare-absorption-intervals-before-fitting) with the [complex comparison](#can-any-response-meet-the-limit) at normal incidence. To separate rounding from phase loss, also take half the range of the three original magnitudes at each frequency and keep the maximum.

| Assembly | Published absorption intervals | Original magnitudes | Complex reflections |
| --- | ---: | ---: | ---: |
| A8-D | 0.079803 | 0.079806 | 0.107026 |
| A8-G | 0.109748 | 0.109758 | 0.127215 |

For A8-D the r1/r3 interval gap peaks at 920 Hz. Restoring the unrounded magnitudes still misses the conflict. The other 19 assemblies remain possible at 0.10 in all three checks. At 0.15 none of these bounds excludes any assembly. A particular fit can still fail.

### What can absorption alone rule out?

**For A1-D r3 the absorption intervals leave a limit of 0.15 possible. The complex sweep rejects the saved model at the same frequency.** Keep the [21 eligible specimens](#reproduce-the-repeat-check) from Chen and Ren v2. Fit only r1 with the [export example](#check-the-export-decision) at 0.15, omitting both `--repeat` arguments. Test each of the 42 repeats separately. For A1-D set `sample=A1-D` before fitting, then run

```sh
unzip -p "$archive" "data/replicates/${sample}_r3.csv" |
    awk -F, 'BEGIN {print "Hz,alpha_min,alpha_max"}
        NR > 1 && $1 >= 340 {printf "%d,%.7f,%.7f\n", $1, $2-0.000005, $2+0.000005}' \
    > "$data/intervals.csv"
python -m cabinrir check-materials "$data/$sample.json" --response headliner \
    --air 1.202 343.24 --compare-absorption "$data/intervals.csv" --max-reflection-error 0.15
python -m cabinrir check-materials "$data/$sample.json" --response headliner \
    --air 1.202 343.24 --compare-impedance "$data/$sample-r3.csv" --reflection --max-reflection-error 0.15
```

Use the released α column. Allow ±0.000005 for rounding, limiting each interval to [0, 1]. All 26,502 unreflected fractions computed from the released complex ratios fall inside their respective intervals. These are two representations of the same acquisition. This checks the effect of withholding phase and allowing for rounding.

| Repeat over the limit with phase | [Lower bound from α](../specs/material_impedance_spec.md#check-normal-absorption-intervals) | Hz | Peak complex error | Hz |
| --- | ---: | ---: | ---: | ---: |
| A1-D r3 | 0.149251 | 696 | 0.156845 | 696 |
| A8-G r3 | 0.233899 | 816 | 0.274929 | 832 |
| A8-D r3 | 0.174667 | 904 | 0.222672 | 886 |

The other 39 repeats stayed within the complex limit. Retain the full sweep even when the bound is small. The peak can move when phase is available.

### Can reference-plane error change the decision?

**A7-G passes r3 at a limit of 0.10 at the reported face. It cannot guarantee that limit across ±1 mm.** Use the [export example](#check-the-export-decision) with `sample=A7-G` and its original 0.15 fit budget. Keep the saved model fixed. The stricter 0.10 limit below tests the repeat. Both limits and the [residual plane tolerance](../specs/material_impedance_spec.md#how-much-does-the-reference-plane-matter) are illustrative.

```sh
python -m cabinrir check-materials "$data/A7-G.json" --response headliner \
    --compare-impedance "$data/A7-G-r3.csv" --reflection --air 1.202 343.24 \
    --plane-tolerance-m 0.001 --max-reflection-error 0.10
```

The command exits with status 2. The nominal peak is 0.060883 at 1436 Hz. One shift near +0.117 mm gives 0.058311, but the worst peak reaches 0.101347 at 1466 Hz. Halve the tolerance and the worst peak drops to 0.078483 at 1466 Hz. Absorption stays unchanged.

**Check before export.** Repeat the [fit command](#check-the-export-decision) for A7-G with both repeats, a fresh output path and `--max-reflection-error 0.10 --plane-tolerance-m 0.001`. The primary and r2 peaks over ±1 mm are 0.077699 and 0.093522. The r3 peak above blocks export. At `--plane-tolerance-m 0.0005` all three pass. The [fit check](../specs/material_impedance_spec.md#check-a-second-measurement-before-export) keeps the nominal branches fixed while varying the plane.

**Why use one shift for all frequencies?** Fit A8-G on r1 alone and check r2 at ±1 mm with a test limit of 0.05. Allowing each frequency its own shift gives a peak of 0.048708. The allowed intervals at 832 and 880 Hz are disjoint, roughly [+0.654, +1] and [−1, −0.361] mm. The best shared peak is about 0.058435. [Reproduce the interval check](https://github.com/KasenDing/CabinRIR/issues/442).

To check all [21 eligible assemblies](#reproduce-the-repeat-check), export each fit using **r1 only** at 0.15. Omit both `--repeat` arguments so all 21 profiles are available for evaluation. Run the command above on r2 and r3 separately, varying the sample, tolerance and check limit. Count an assembly only when both repeats meet the limit over all 631 frequencies.

| Assumed residual shift | Repeats within 0.10 | Both within 0.10 | Repeats within 0.15 | Both within 0.15 |
| --- | ---: | ---: | ---: | ---: |
| 0 mm | 34/42 | 15/21 | 39/42 | 18/21 |
| ±0.5 mm | 32/42 | 13/21 | 38/42 | 18/21 |
| ±1 mm | 30/42 | 12/21 | 38/42 | 18/21 |

At 0.10 the additional failures at ±0.5 mm are A3-G and A4-D on r3. At ±1 mm A7-G also fails r3, and A6-G fails r2 as well as r3. At 0.15 A8-D loses r2 but already fails r3. Refitting r1 at each budget with both repeats and the same plane check gives the same counts as the **Both** columns. All 21 primary runs pass at both limits and all three tolerances. These are sensitivity checks on fixed tube mountings. They cannot establish actual plane errors or a tolerance for installed trim.

## Can a bare backing predict a covered surface?

The stationary sheet gave a smaller complex reflection error than the moving sheet for every woven cut on both supports. For the nonwoven fabric, even a small change in the assumed reference plane could change the choice. Measure the completed assembly before selecting a sheet model for an installation.

### Reproduce the screen comparison

M. Gaborit, L. Jaouen, O. Dazel and P. Göransson (2019), [*Statistical characterisation and responses of acoustics screens and two-layers systems*](https://doi.org/10.5281/zenodo.3358921), [Zenodo version 1.0](https://doi.org/10.5281/zenodo.3967083), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [checker](../../scripts/archive/check_screen_backings.py) verifies the SHA-256 of the local archive, reads the original measurements and computes the comparisons below. The [offline tests](../../tests/test_screen_backings.py) use synthetic data.

```bash
python -m pip install -e ".[dev,calibration,yaml]"
python -m pytest tests/test_screen_backings.py
data=$(mktemp -d)
curl -fL https://zenodo.org/api/records/3967083/files/dataset.zip/content -o "$data/dataset.zip"
OPENBLAS_NUM_THREADS=1 python scripts/archive/check_screen_backings.py "$data/dataset.zip"
```

### What stays out of the fit?

Reserve all 80 covered sweeps from the 44.44 mm three-microphone tube. The same 20 cuts of each fabric (IDs 1–20) appear on both melamine foam and glass wool. Use two independent inputs for each prediction.

- **Sheet.** The authors characterized each cut separately over a rigidly terminated 200 mm air cavity without the grid. Interpret `rho_1` as bulk density and `sigma` as flow resistivity. Multiply each by that cut's thickness in metres to get surface mass (kg/m²) and specific resistance (Pa·s/m). Keep this pair together.
- **Backing.** Fit the [uncovered load](../specs/material_impedance_spec.md#use-a-fitted-bare-backing) for each of three melamine and two wool specimens, with and without the grid. The covered runs keep one backing in place without specifying its specimen ID. Report all candidate loads. The plastic grid sits upstream of the clamped sheet. Including its effect in the terminal load is a sensitivity check, since this changes the order of the elements. Omit the two grid-only records, which exceed unit reflection magnitude in the band.

Use 951 bins from 200 Hz (generator low cutoff) to 4000 Hz at 4 Hz spacing. This analysis window excludes the upper end of the recorded 4–4520 Hz grid. Read complex pressure reflection `R` from each `.rok` file. Require `|R| < 1` and agreement with `(z−1)/(z+1)` from its normalized impedance `z` to within 1e−12. Assume the exposed face and `exp(+jωt)`. The archive leaves both conventions implicit. All ten uncovered reactances are negative from 200 to 300 Hz, consistent with that sign for a compliant backing.

Convert the `.irk` temperature from °C to kelvin and use the recorded pressure in Pa. Estimate dry air for each run with `ρ = P/(287.05 T)` and `c = √(1.4 × 287.05 T)`. Ignore humidity. Backing measurements with and without the grid also differ in temperature, pressure and humidity, so the experiment cannot isolate the grid's effect.

Convert each bare sweep to `Z = ρc (1+R)/(1−R)` in Pa·s/m. Allow up to eight passive branches and a peak reflection error of 0.15. The printed Fit and Held columns show peak errors on 476 fit bins and 475 interleaved validation bins. The largest held error was 0.04050.

### What predicts the covered response?

Keep the fitted backing impedance fixed in SI units. Compare it alone, in series with the stationary resistance, and in series with the parallel combination of moving mass and resistance. Convert all three to reflection in the covered run's air. Each score is the root mean square of the complex reflection difference, weighting all 20 cuts and all frequencies equally. Ranges span the candidate loads for each family. The final column counts cuts on which the fixed sheet has a lower RMS error than the moving sheet at the nominal plane.

| Fabric | Backing | Loads | Bare | Fixed | Moving | Fixed wins out of 20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Woven | Melamine | 6 | 0.89635–0.91357 | 0.03915–0.03995 | 0.15390–0.16014 | 20 |
| Woven | Glass wool | 4 | 0.38377–0.40419 | 0.02786–0.02913 | 0.09131–0.09718 | 20 |
| Nonwoven | Melamine | 6 | 0.47381–0.49434 | 0.06873–0.08323 | 0.06556–0.07141 | 0–6 |
| Nonwoven | Glass wool | 4 | 0.14082–0.16661 | 0.02406–0.03218 | 0.02660–0.02775 | 1–20 |

**Does the cut matter?** The two Other columns pool squared errors over all 19 nonzero cyclic shifts of the sheet inputs. This assigns each cut every other measured pair of its fabric once. For both models the matching pair lowered pooled RMS in all 20 fabric and load comparisons. For example, on `melamine1` the woven fixed error fell from 0.05111 to 0.03982. These comparisons reuse the same observations and do not isolate the effects of mass and resistance.

**Which backing is closest?** Subtracting each sheet thickness from the recorded assembly thickness gives about 24.0 mm for melamine and 49.8 mm for glass wool. The closest wool records are specimen 2 (49.83 mm without the grid, 49.80 mm with it). The moving model gave lower pooled error for nonwoven fabric on both. Specimen 1 (49.00 mm) gave the opposite result.

**Does the plane matter?** Multiply only the measured covered reflection by `exp(−4πj f D/c)` for D of 0, −0.5 and +0.5 mm. On the thinner `glasswool1_grid` the fixed model won for 20, 1 and 20 nonwoven cuts respectively. The woven result held at all three offsets on every load. These offsets test sensitivity without selecting or applying a correction. The 40 laboratory cuts cannot establish automotive sampling bounds or reproduce changes in compression, support and sheet motion after installation.

### Which microphone is closest to the sample?

**Check the order and distances before fitting.** For the [Gaborit et al. archive](#reproduce-the-screen-comparison) above, treating `l` as the near distance gives much closer agreement with the published complex reflection than using it as the far distance. This checks two quantities exported from the same recordings. It cannot independently validate an installed boundary.

The three-microphone instrument reports a complex `H` in columns 7–8 of each `.rok` file. The archive does not explicitly assign the channels in this ratio. Test the hypothesis that these are the two upstream pressures in far/near order. Take the reciprocal for [CabinRIR's near/far convention](../specs/material_impedance_spec.md#read-a-two-microphone-tube-transfer). Using the column directly gives the wrong sign of active power in this band.

Use the same ten uncovered and 80 covered records with each run's dry-air estimate. In the `.irk` files `s` is 0.030 m and `l` is 0.08888 m. Restrict the earlier window to 600–4000 Hz so the 30 mm spacing stays inside the reader's band. Compare against the released complex *R* in columns 3–4. Weight all 90 × 851 observations equally.

| Near microphone distance | RMS of ΔR | Peak \|ΔR\| |
| --- | ---: | ---: |
| *l* = 88.88 mm | 0.008784 | 0.020671 |
| *l* − *s* = 58.88 mm | 0.980162 | 1.590942 |
| 0 mm, no correction | 0.892543 | 1.659383 |

Moving the reference plane in lossless air changes only the phase of the reflection. An absorption comparison would miss this difference. The residual at 88.88 mm may include effects outside the lossless model. Verify the channel mapping, calibration and actual reference plane with the instrument before interpreting that residual.

<details>
<summary>Repeat the comparison with the same local ZIP and environment</summary>

Run from the repository root with `data` set as in the [download instructions](#reproduce-the-screen-comparison). This example exercises the CSV reader directly. It uses temporary files and leaves the archive unchanged.

```bash
python - "$data/dataset.zip" <<'PY'
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
from scripts.archive.check_screen_backings import F, check_digest, read_sweep
from cabinrir.materials._report import SweepReference

path = Path(sys.argv[1])
check_digest(path)
errors = []
with ZipFile(path) as archive, TemporaryDirectory() as folder:
    csv = Path(folder) / "transfer.csv"
    for name in sorted(archive.namelist()):
        if not name.endswith(".rok") or not ("/backings/" in name or "_on_" in name):
            continue
        stem = name.removeprefix("dataset/measurements/").removesuffix(".rok")
        air, r = read_sweep(archive, stem)
        metadata = archive.read(name[:-4] + ".irk").decode("utf-8-sig").splitlines()
        d, s = map(float, metadata[4:6])
        assert (d, s) == (0.08888, 0.03)
        with archive.open(name) as raw:
            f, a, b = np.loadtxt(raw, skiprows=1, usecols=(0, 6, 7), unpack=True)
        keep = (f >= 600) & (f <= 4000)
        assert np.all(b[keep] > 0)  # Reversing the ratio changes this sign.
        h = 1 / (a[keep] + 1j * b[keep])
        np.savetxt(csv, np.column_stack((f[keep], h.real, h.imag)), delimiter=",")
        row = []
        for near in (d, d - s, 0.0):
            plane = SweepReference(air, "tube-transfer", front_air_m=near, tube_spacing_m=s)
            grid, z, _ = plane.read(csv)
            np.testing.assert_array_equal(grid, F[F >= 600])
            row.append(abs((z - air.z0) / (z + air.z0) - r[F >= 600]))
        errors.append(row)
errors = np.stack(errors)
assert errors.shape == (90, 3, 851)
print("RMS", np.sqrt(np.mean(errors**2, axis=(0, 2))).round(6))
print("Peak", errors.max(axis=(0, 2)).round(6))
PY
```

</details>

### Does changing the drive count as a repeat?

**All 90 copies must be rejected.** Apply the same nonzero complex gain to both channels of each [Gaborit et al. transfer](#which-microphone-is-closest-to-the-sample). The ratio is unchanged in exact arithmetic. In float64 the small division errors can grow when converting the transfer to face impedance. On Linux with NumPy 2.5.5, checking only face impedance accepted 43 copies on fd8a3f9. The exact count can depend on rounding.

To repeat the check, insert this block inside the loop above, after `errors.append(row)`. Keep the original file and write each control to a second path.

```python
        from cabinrir.materials._report import sweep_report

        probe = SweepReference(air, "tube-transfer", front_air_m=d, tube_spacing_m=s)
        other = Path(folder) / "copy.csv"
        gain = 5 + 3j
        copy = gain / (gain * (a[keep] + 1j * b[keep]))
        for changed in (False, True):
            if changed:
                copy[400] *= 1 + 1e-9
            np.savetxt(other, np.column_stack((f[keep], copy.real, copy.imag)), delimiter=",")
            try:
                sweep_report([csv, other], probe, None, all_angles=False)
            except ValueError as exc:
                assert not changed and "identical impedance" in str(exc)
            else:
                assert changed
```

The [repeat check](../specs/material_impedance_spec.md#check-a-second-measurement-before-export) rejected every copy and scored every control with one altered bin. Both sets reuse the original recordings. Only a separate acquisition at the same mounting can provide repeat evidence.
