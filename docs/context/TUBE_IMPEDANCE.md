# Complex impedance of porous layers in a tube

The six published sweeps allow a [passive surface fit](../specs/material_impedance_spec.md#fit-a-complex-impedance-sweep) and a check of how a change in backing affects reflection. **Count stack 14 as a consistency check only.** Its impedance is algebraically linked to three other columns to numerical precision. Reversing the stack exposes larger discrepancies and a passivity problem.

## Reproduce locally

Andrés Prieto, Jesús Carbajo, Jaime Ramis and Laura del Río (2019), [*Surface impedance of porous multilayers*, Figshare v2](https://doi.org/10.6084/m9.figshare.7898003.v2). The [versioned DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.7898003.v2) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The calculations below transform the authors' complex impedances to reflection coefficients and report aggregate errors. CabinRIR distributes no measurements or fitted coefficients.

Run the [synthetic tests](../../tests/test_tube_impedance.py) offline. To reproduce the tables, optionally download the four original CSVs to a fresh directory outside the repository. The [checker](../../scripts/check_tube_impedance.py) verifies each file's SHA-256 and the common frequency grid before fitting. It makes no network requests.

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
OPENBLAS_NUM_THREADS=1 python scripts/check_tube_impedance.py "$data"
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

from scripts.check_tube_impedance import read_sweeps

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

The fitted profile covers 312.231–1948.755 Hz. Its digest identifies the converted three-column `full.csv`. The [checker](../../scripts/check_tube_impedance.py) verifies the four original files separately. In a synthetic array check the default 200–7000 Hz interval was rejected. Using `--design-band 313 1948` gave a usable 513–1748 Hz passband.

The rigid result reproduces the withheld maximum above. Using the same model with the gap sweep raises RMS reflection error by a factor of about 35. This is a deliberate mounting mismatch. The fitted impedance represents the full rigid-backed assembly. Its coefficients alone cannot predict the effect of changing the gap.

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
