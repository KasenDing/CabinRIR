# Passive boundaries for PFFDTD

[`fit_boundary`](../../src/cabinrir/solvers/pffdtd_boundary.py) fits one [physical model](material_impedance_spec.md#3-causal-impedance-requirement) at a specified time step. Supply the air, frequency interval in Hz and acceptable absolute error in complex pressure reflection. The default check uses normal incidence. The error includes phase. Scalar absorption cannot supply that phase.

A [fitted impedance sweep](material_impedance_spec.md#fit-a-complex-impedance-sweep) uses continuous SI coefficients. Pass its model to `fit_boundary` to obtain normalized, time-step-specific rows. Check the combined error against the original samples as well as the discrete fit error.

For a [textile over a rigid air gap](material_impedance_spec.md#textile-over-a-rigid-air-gap), the fit requires finite impedance and nonzero admittance throughout the closed interval. It rejects any half-wave pole, including one between grid points or at an endpoint. A pole-free interval still needs to pass the reflection error check.

## Check a material

From the repository root, install `python -m pip install -e ".[dev,calibration,rir]"`. The [offline tests](../../tests/test_pffdtd_boundary.py) solve the discrete velocity and displacement equations independently, compare against resistive, porous and impervious boundaries and check passivity beyond the fitted interval. The [woven facing tests](../../tests/test_permeable_facing.py) also check the fit with a permeable sheet. Run `python -m pytest tests/test_pffdtd_boundary.py tests/test_permeable_facing.py`.

The example uses the [CPU reference](pffdtd_scene.md#run-the-cpu-reference) at 2 kHz and 8 points per wavelength. For each grid, compare with the fabric seat model on another 12,003 frequencies and write a new file. Choose fresh paths for a repeat run.

```python
from pathlib import Path

import numpy as np

from cabinrir.materials import Air, load_material_profile
from cabinrir.solvers.pffdtd_boundary import fit_boundary

air = Air(c0=343.2)
profile = load_material_profile("configs/materials/illustrative_cabin.json")
model = profile.surfaces["seat_fabric"].model
f = np.geomspace(200, 2000, 12003)
z = model.surface_impedance(f, air=air)
target = (z - air.z0) / (z + air.z0)
out = Path("outputs")
out.mkdir(exist_ok=True)
for label, courant in [("cart", 0.999 / np.sqrt(3)), ("fcc", 0.999)]:
    fit = fit_boundary(
        model,
        air=air,
        time_step_s=courant / (2000 * 8),
        frequency_range_hz=(200, 2000),
        max_reflection_error=0.02,
    )
    error = np.max(np.abs(fit.reflection(f) - target))
    assert error <= fit.max_reflection_error
    print(label, fit.max_error, error)
    fit.save(out / f"seat-{label}.h5")
```

In a local binary64 run the maximum error on the extra grid was about 0.00665 for Cartesian and 0.00640 for FCC. The 0.02 tolerance is an example choice. Different numerical libraries can produce different coefficients. Keep the original profile for mounting conditions and provenance. In particular, this illustrative Miki layer requires 160 < *f* < 16,000 Hz. The fit gives no evidence at 125 Hz or about the accuracy of an installed seat.

## Check the upstream reader

Use the separate Python 3.10 environment and pinned MIT checkout in [the CPU setup](pffdtd_scene.md#run-the-cpu-reference) through the dependency installation step. Keep `$trial` set in that shell. No cabin geometry or voxelization is required here.

```bash
PYTHONPATH="$trial/pffdtd/python" "$trial/env/bin/python" -B - <<'PY'
import h5py
import numpy as np
from fdtd.sim_consts import SimConsts
from materials.adm_funcs import compute_Rf_from_DEF, read_mat_DEF

for label in ("cart", "fcc"):
    sim = SimConsts(Tc=20, rh=50, fmax=2000, PPW=8, fcc=label == "fcc")
    path = f"outputs/seat-{label}.h5"
    with h5py.File(path) as file:
        np.testing.assert_allclose(file.attrs["time_step_s"], sim.Ts, rtol=1e-12, atol=0)
    rows = read_mat_DEF(path)
    f = np.geomspace(200, 2000, 12003)
    s = 2j * np.tan(np.pi * f * sim.Ts) / sim.Ts
    reflection = compute_Rf_from_DEF(s, *rows.T)[0]
    assert np.max(np.abs(reflection)) <= 1 + 1e-12
    print(label, rows.shape, reflection[0], reflection[-1])
PY
```

Each HDF5 file contains a binary64 `DEF` matrix with one row per branch. Attributes record `model_json`, `air_json`, `time_step_s`, `frequency_range_hz`, `max_reflection_error` and the sampled `max_error`. A material file with `all_angles=True` records that attribute. An absent attribute means normal incidence, including in earlier files. [SimMats](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/fdtd/sim_mats.py) packages only the coefficients. Verify air and time step before packaging. Refit when either changes.

## Fit and acceptance

For time dependence exp(+*jωt*), the target is (*Z*ₙ − ρ₀*c*₀) / (*Z*ₙ + ρ₀*c*₀). The [upstream boundary update](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/fdtd/sim_fdtd.py#L816-L838) uses a trapezoidal discretization. Evaluate the [parallel branches](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/materials/adm_funcs.py#L219-L224) at the warped frequency for the actual time step Δ*t*.

```text
s = (2j / Δt) tan(π f Δt)
Y = Σ 1 / (D s + E + F / s)
R = (1 − Y) / (1 + Y)
```

- Each branch has nonnegative mass coefficient *D* (s), positive normalized resistance *E* and nonnegative stiffness coefficient *F* (s⁻¹). Each has nonnegative real admittance, so |*R*| ≤ 1. A constant resistor uses one exact row (0, resistance / (ρ₀*c*₀), 0).
- For a [mass-law panel](material_impedance_spec.md#mass-law-panel) or [thin plate](material_impedance_spec.md#thin-plate), first test the local branch (*m′* / (ρ₀*c*₀), 1, 0). If time discretization exceeds the budget, run the usual fit. Even `all_angles=True` checks the local projection. Plate bending and the angle-dependent exterior wave are available only for early reflections and diffuse area estimates.
- For layers, select damped resonances by nonnegative least squares on 121 logarithmically spaced frequencies. Refine the positive parameters against real and imaginary reflection together with at most 120 least-squares function evaluations. The default limit is eight branches, with a [stock maximum of twelve](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/c_cuda/fdtd_data.h#L33). Individual coefficients need not be unique.
- Both endpoints must be positive, inside the material model's valid range and strictly below Nyquist. Check the maximum absolute difference between complex reflections at 1,921 logarithmically spaced frequencies including both endpoints. Add each in-band DEF resonance at arctan(Δ*t* √(*F*/*D*) / 2) / (π Δ*t*). For a [passive impedance target](material_impedance_spec.md#fit-a-complex-impedance-sweep), including a [fit behind a facing](material_impedance_spec.md#use-a-fitted-bare-backing) or [at the back of a stack](material_impedance_spec.md#specify-the-load-behind-a-lining), also check each in-band branch with positive mass *M* and stiffness *K* at its physical resonance √(*K*/*M*) / (2π). Only the DEF frequencies depend on the solver clock.
- Subdivide the neighborhood of each sampled error peak into 64 intervals and refine the band edges too. An over-budget result raises `ValueError` before export. This sampled check can miss narrow features between points. Inspect additional frequencies for the intended application.

### Check a double panel

For a [double panel](material_impedance_spec.md#double-panel) the air gap can produce a peak narrower than a single interval on the verification grid. At normal incidence each sheet reflects with phase $a_i = \arctan[Z_0/(\pi f m_i)]$. For gap depth $d$, the round-trip phase lag $4\pi f d/c_0 - a_1 - a_2$ increases with frequency. Find each multiple of $2\pi$ in the band. Add those frequencies to the training samples and candidate centers before mapping to the solver clock. The fit rejects bands with more than 120 crossings to bound the candidate matrix.

Check the physical crossings again for every coefficient set. Matching the center can hide a width error. For a narrow peak, estimate its half width in Hz by dividing $1 - \cos(a_1)\cos(a_2)$ by the phase slope in rad/Hz. Sample both sides at ¼, 1 and 4 times this width inside the band before refining the error peaks. The [offline tests](../../tests/test_pffdtd_boundary.py) include a 5200.106 Hz crossing where the fitted center error is below 0.001 but the error nearby exceeds 0.32.

To try the [door comparison](../context/MATERIAL_CHECKS.md#how-does-door-trim-spacing-affect-transmission), run the [material example](#check-a-material) with `from cabinrir.materials import DoublePanel`, `model = DoublePanel(2.835, 5.523, 0.0135)` and fresh output paths. The first crossing is near 376 Hz. At 8 points per wavelength the normal errors were 0.01712 on Cartesian and 0.01709 on FCC. Both passed 0.02 and failed 0.01. With `all_angles=True` both failed 0.02. These checks use the local load. They do not validate the installed door or the angle-dependent transmission model.

### When the search misses a resonance

For a complete `PassiveImpedance`, a failed search can still leave a usable model. After the requested searches exceed the budget, `fit_boundary` tries the physical branches directly if they fit the branch limit. It adjusts mass and stiffness to preserve the center and reactance slope of each in-band resonance on the wave clock. See [ADR-0020](../adr/0020-passive-resonance-mapping.md). The same error check applies to the entire surface. A passing search keeps its original coefficients. A fitted backing alone cannot replace a facing or stack.

Try the covered specimen `woven_on_glasswool/12` from [Gaborit et al. (2019), CC BY 4.0](../context/TUBE_IMPEDANCE.md#reproduce-the-screen-comparison). Follow the linked setup for `$data/dataset.zip`. Here we fit the complete assembly using its own tube sweep. This exercise checks conversion to wave coefficients. The separate [screen prediction](../context/TUBE_IMPEDANCE.md#what-stays-out-of-the-fit) withholds the covered sweeps.

```bash
OPENBLAS_NUM_THREADS=1 python - "$data/dataset.zip" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.archive.check_screen_backings import F, check_digest, read_sweep
from cabinrir.calibration.impedance import fit_impedance
from cabinrir.materials import Air
from cabinrir.solvers.pffdtd_boundary import fit_boundary

archive = Path(sys.argv[1])
check_digest(archive)
with ZipFile(archive) as z:
    tube, r = read_sweep(z, "woven_on_glasswool/12")
z_meas = tube.z0 * (1 + r) / (1 - r)
target = fit_impedance(F, z_meas, air=tube, max_reflection_error=0.15, all_angles=True)
print(target.fit_error, target.validation_error)

air = Air(c0=343.2)
f = F[F <= 2000]
for grid, courant in [("Cartesian", 0.999 / np.sqrt(3)), ("FCC", 0.999)]:
    for ppw in (8, 10, 12):
        for angular in (False, True):
            fit = fit_boundary(
                target.model, air=air, time_step_s=courant / (2000 * ppw),
                frequency_range_hz=(200, 2000), max_reflection_error=0.02, all_angles=angular,
            )
            # Recover SI impedance on the wave clock, then use the original tube air.
            rw = fit.reflection(f)
            zw = air.z0 * (1 + rw) / (1 - rw)
            error = abs((zw - tube.z0) / (zw + tube.z0) - r[: len(f)])
            print(grid, ppw, angular, fit.max_error, error[::2].max(), error[1::2].max())
PY
```

In a binary64 run the continuous model had eight branches. Its peak errors over angle on 200–4000 Hz were 0.08465 for training and 0.06115 for withheld frequencies. On the shorter wave interval, compare each discrete fit with that model in solver air. The two columns use separate calls and may return different coefficients.

| Grid | PPW | Normal | All angles |
| --- | ---: | ---: | ---: |
| Cartesian | 8 | 0.002270 | 0.001941 |
| Cartesian | 10 | 0.001455 | 0.000366 |
| Cartesian | 12 | 0.001011 | 0.003492 |
| FCC | 8 | 0.006750 | 0.008500 |
| FCC | 10 | 0.004343 | 0.009676 |
| FCC | 12 | 0.003023 | 0.006788 |

All six normal fits and the last two angular fits needed the direct conversion. At 10 PPW Cartesian the normal search alone gave 0.03595. Against the original **normal** reflection in the tube air, the converted result gave 0.02598 on 226 training frequencies and 0.01961 on 225 withheld frequencies from 200 to 2000 Hz. Those differences include the continuous fit error. The 0.02 limit controls only the wave approximation. The angular comparison assumes local reaction and the tube specimen supplies no vehicle installation data.

## Check oblique incidence

For a plane wave arriving at angle θ from the normal, pass `incidence_cosine=np.cos(θ)` to `fit.reflection(f, ...)` with θ in radians and 0 < cos(θ) ≤ 1. The local model has normalized admittance *Y* = ρ₀*c*₀ / *Z*ₙ and reflection (cos(θ) − *Y*) / (cos(θ) + *Y*). On any fit, `error, cosine = fit.angular_error(f)` gives the worst absolute complex reflection error and a maximizing cosine at **each** requested frequency.

Use `all_angles=True` in `fit_boundary`, `fit_profile` or the [CPU point adapter](pffdtd_scene.md#run-omnidirectional-point-batches) to apply that check during acceptance. The default `max_error` covers normal incidence. With the option enabled it covers all positive incidence cosines at the sampled frequencies. A passing baseline keeps its coefficients. Otherwise the fitter retries the optimization once before considering [direct conversion](#when-the-search-misses-a-resonance). See [ADR-0014](../adr/0014-oblique-boundary-error.md) for the peak search and retry objective. This check still samples frequency. It excludes spatial grid error, scattering and angle-dependent propagation inside the material.

Run this offline with the same dependencies as above. Check all nine illustrative surfaces on six clocks, including the unselected seat trim. Use a separate 0.1 Hz grid to inspect the results.

```python
import numpy as np
from cabinrir.materials import Air, load_material_profile
from cabinrir.solvers.pffdtd_boundary import fit_profile

profile = load_material_profile("configs/materials/illustrative_cabin.json")
f = np.linspace(200, 2000, 18001)
for grid, courant in [("Cartesian", 0.999 / np.sqrt(3)), ("FCC", 0.999)]:
    for ppw in (8, 10, 12):
        settings = dict(
            air=Air(c0=343.2),
            time_step_s=courant / (2000 * ppw),
            frequency_range_hz=(200, 2000),
            max_reflection_error=0.02,
        )
        base = fit_profile(profile, profile.surfaces, **settings)
        checked = fit_profile(profile, profile.surfaces, all_angles=True, **settings)
        for tag, fit in base.items():
            after = checked[tag]
            error, u = fit.angular_error(f)
            worst = error.argmax()
            peak = after.angular_error(f)[0].max()
            assert peak <= 0.02
            if fit.coefficients != after.coefficients:
                print("Changed", grid, ppw, tag)
            if tag == "seat_leather":
                z = fit.model.surface_impedance(f, air=fit.air) / fit.air.z0
                normal = np.abs(after.reflection(f) - (z - 1) / (z + 1)).max()
                print(
                    grid,
                    ppw,
                    fit.max_error,
                    error[worst],
                    peak,
                    normal,
                    np.degrees(np.arccos(u[worst])),
                    f[worst],
                )
```

In a binary64 run only two of 54 fits changed. Both used the illustrative leather seat. Its baseline angular maxima were at 2000 Hz and about 87.5°. Even inside the 400–1800 Hz drive passband, the 8 PPW FCC fit gave |Δ*R*| = 0.02309 at 1800 Hz and 85°. The retry reduced that value to 0.00856 at the cost of a higher normal-incidence error.

| Grid | PPW | Original normal | Original worst angle | Checked worst angle | Checked normal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | 0.001198 | 0.013112 | 0.013112 | 0.001198 |
| Cartesian | 10 | 0.000922 | 0.009864 | 0.009864 | 0.000922 |
| Cartesian | 12 | 0.000786 | 0.008292 | 0.008292 | 0.000786 |
| FCC | 8 | 0.003203 | 0.035514 | 0.016674 | 0.009968 |
| FCC | 10 | 0.002066 | 0.022754 | 0.011214 | 0.006929 |
| FCC | 12 | 0.001499 | 0.016451 | 0.016451 | 0.001499 |

## Exposed surfaces

Use `fit_profile(profile, tags, ...)` with the same settings as `fit_boundary`. Pass the face tags of a verified cabin or the keys of its exported `mats_hash`. Repeated names are fitted once. The result maps each exposed tag to a `BoundaryFit` in the [alphabetical order used by RoomGeo](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/common/room_geo.py#L76-L88). Tags with identical models remain separate. The fit interval must lie within any [declared model and backing bands](material_impedance_spec.md#declared-source-frequencies). Each fit uses the surface impedance alone. The profile's scattering fractions belong to geometric acoustics.

The entire request fails if any exposed model cannot cover the interval or meet the error budget. The error names the affected surfaces. Unused trim choices do not constrain the fit. For example, the illustrative carpet and occupant layers can be evaluated at 125 Hz. Adding a fabric seat or headliner excludes that frequency. Run the [profile tests](../../tests/test_pffdtd_profile.py) offline or [exercise the fitted walls in PFFDTD](pffdtd_scene.md#run-with-a-fitted-profile).

## Recover the actual fits from a hybrid response

Different passive approximations can satisfy the same error budget. `simulate_wave_band` returns the fits supplied to the worker in `WaveBandResponse.boundary_fits`, keyed by exposed surface tag. The hybrid renderer saves their normalized coefficients in the [RIR metadata](rir_tensor.md#experimental-hybrid-responses) so the results remain traceable after the worker's temporary files disappear.

Use the [hatchback hybrid example](crossover.md#run-from-the-command-line) and the matching material profile. The check below needs the `rendering` extra only. It evaluates the saved branches on the native wave clock without running PFFDTD or fitting a new model.

```python
import numpy as np

from cabinrir.materials import Air, load_material_profile
from cabinrir.solvers.pffdtd_boundary import BoundaryFit
from cabinrir.solvers.rir_tensor import load_hdf5

meta = load_hdf5("hybrid.h5").metadata
profile = load_material_profile("configs/materials/illustrative_cabin.json")
assert profile.to_dict() == meta["material_spec"]
wave = meta["wave"]
for tag, record in sorted(wave["boundary_fits"].items()):
    fit = BoundaryFit(
        model=profile.surfaces[tag].model,
        air=Air(**meta["air"]),
        time_step_s=wave["native_time_step_s"],
        frequency_range_hz=tuple(wave["design_band_hz"]),
        coefficients=tuple(map(tuple, record["coefficients"])),
        max_reflection_error=record["max_reflection_error"],
        all_angles=record.get("all_angles", False),
    )
    np.testing.assert_allclose(fit.max_error, record["max_error"], atol=1e-12, rtol=0)
    print(tag, len(fit.coefficients), fit.max_error, fit.reflection([1000])[0])
```

At 10 PPW the occupied hatchback with fabric seats had eight entries and 36 branches in a local CPU run. The largest sampled reflection error was 0.006718 on `seat_fabric` at normal incidence and 0.006837 with [`--all-angles`](crossover.md#check-wave-boundaries-at-oblique-incidence). Both passed the 0.02 budget. The profile still includes `seat_leather`, which has no exposed faces in this build. Older files without the coefficient record cannot establish which approximation a worker used.

Wider frequency coverage, GPU precision and cabin response validation remain open in [#12](https://github.com/KasenDing/CabinRIR/issues/12).
