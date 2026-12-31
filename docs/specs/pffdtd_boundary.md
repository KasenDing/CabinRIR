# Passive boundaries for PFFDTD

[`fit_boundary`](../../src/cabinrir/solvers/pffdtd_boundary.py) fits one [physical model](material_impedance_spec.md#3-causal-impedance-requirement) at a specified time step. Supply the air, frequency interval in Hz and acceptable absolute error in complex pressure reflection. The default check uses normal incidence. The error includes phase. Scalar absorption cannot supply that phase.

A [fitted impedance sweep](material_impedance_spec.md#fit-a-complex-impedance-sweep) uses continuous SI coefficients. Pass its model to `fit_boundary` to obtain normalized, time-step-specific rows. Check the combined error against the original samples as well as the discrete fit error.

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
- For layers, select damped resonances by nonnegative least squares on 121 logarithmically spaced frequencies. Refine the positive parameters against real and imaginary reflection together with at most 120 least-squares function evaluations. The default limit is eight branches, with a [stock maximum of twelve](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/c_cuda/fdtd_data.h#L33). Individual coefficients need not be unique.
- Both endpoints must be positive, inside the material model's valid range and strictly below Nyquist. Check the maximum absolute difference between complex reflections at 1,921 logarithmically spaced frequencies including both endpoints. Add each in-band DEF resonance at arctan(Δ*t* √(*F*/*D*) / 2) / (π Δ*t*). For a [passive impedance target](material_impedance_spec.md#fit-a-complex-impedance-sweep), including a [fit behind a facing](material_impedance_spec.md#use-a-fitted-bare-backing) or [at the back of a stack](material_impedance_spec.md#specify-the-load-behind-a-lining), also check each in-band branch with positive mass *M* and stiffness *K* at its physical resonance √(*K*/*M*) / (2π). Only the DEF frequencies depend on the solver clock.
- Subdivide the neighborhood of each sampled error peak into 64 intervals and refine the band edges too. An over-budget result raises `ValueError` before export. This sampled check can miss narrow features between points. Inspect additional frequencies for the intended application.

## Check oblique incidence

For a plane wave arriving at angle θ from the normal, pass `incidence_cosine=np.cos(θ)` to `fit.reflection(f, ...)` with θ in radians and 0 < cos(θ) ≤ 1. The local model has normalized admittance *Y* = ρ₀*c*₀ / *Z*ₙ and reflection (cos(θ) − *Y*) / (cos(θ) + *Y*). On any fit, `error, cosine = fit.angular_error(f)` gives the worst absolute complex reflection error and a maximizing cosine at **each** requested frequency.

Use `all_angles=True` in `fit_boundary`, `fit_profile` or the [CPU point adapter](pffdtd_scene.md#run-omnidirectional-point-batches) to apply that check during acceptance. The default `max_error` covers normal incidence. With the option enabled it covers all positive incidence cosines at the sampled frequencies. A passing baseline keeps its coefficients. Otherwise the fitter retries once and checks the result independently. See [ADR-0014](../adr/0014-oblique-boundary-error.md) for the peak search and retry objective. This check still samples frequency. It excludes spatial grid error, scattering and angle-dependent propagation inside the material.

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
    )
    np.testing.assert_allclose(fit.max_error, record["max_error"], atol=1e-12, rtol=0)
    print(tag, len(fit.coefficients), fit.max_error, fit.reflection([1000])[0])
```

At 10 PPW the occupied hatchback with fabric seats had eight entries and 36 branches in a local CPU run. The largest sampled reflection error was 0.006718 on `seat_fabric`, within the 0.02 budget. The profile still includes `seat_leather`, which has no exposed faces in this build. Older files without the coefficient record cannot establish which approximation a worker used.

Wider frequency coverage, GPU precision and cabin response validation remain open in [#12](https://github.com/KasenDing/CabinRIR/issues/12).
