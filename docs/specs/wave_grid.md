# Wave-grid dispersion and point interpolation

The [three-monitor comparison](early_reflections.md#compare-three-monitors-with-both-wave-grids) mixes several effects. Before comparing reflections, check how the grid propagates a plane wave in air and how a point source or microphone couples to that wave. No cabin surfaces enter the following calculation.

## Run the analytical check

Use `python -m pip install -e ".[dev,calibration]"` from the repository root. The [diagnostic](../../scripts/check_wave_grid.py) itself needs only NumPy and CabinRIR. The default shows the 1800 Hz edge of the overlap. Use `--all-bins` for 1200 through 1800 Hz at 12.5 Hz spacing, matching the [80 ms wave response](pffdtd_scene.md#run-a-band-limited-impulse).

```bash
python scripts/check_wave_grid.py
python scripts/check_wave_grid.py --all-bins
python -m pytest tests/test_wave_grid.py
```

The two grids use the [CPU experiment's clock](pffdtd_scene.md#what-the-experiment-checks) and 8, 10 or 12 points per wavelength (PPW) at 2000 Hz. The three directions follow (1, 0, 0), (1, 1, 0) and (1, 1, 1) in cabin axes. Here are the 8 PPW results at 1800 Hz, with spatial pressure gains in dB.

| Grid | PPW | Direction | Hz | Excess (rad/m) | Node (dB) | Mid (dB) | S (dB) | R (dB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | axis | 1800 | 0.484407 | 0.000 | -0.571 | -0.357 | -0.421 |
| Cartesian | 8 | face | 1800 | 0.117879 | 0.000 | -0.552 | -0.439 | -0.411 |
| Cartesian | 8 | body | 1800 | 0.000465 | 0.000 | -0.546 | -0.465 | -0.454 |
| FCC | 8 | axis | 1800 | 0.001444 | 0.000 | -2.379 | -1.367 | -1.652 |
| FCC | 8 | face | 1800 | 0.177682 | 0.000 | -2.292 | -1.792 | -1.660 |
| FCC | 8 | body | 1800 | 0.247174 | 0.000 | -2.268 | -1.914 | -1.864 |

**Excess** is the numerical wavenumber magnitude minus 2π*f* / *c*₀, in rad/m. Positive values give more phase lag per meter along the propagation direction. **Node** and **Mid** use the lower corner and center of an interpolation cube. **S** and **R** use fractional positions (0.2, 0.4, 0.6) and (0.75, 0.25, 0.5) respectively, relative to the lower corner. Each gain describes one endpoint. These synthetic offsets are fixed fractions of a cell. A device fixed in meters can move between fractional positions when the grid changes.

The FCC grid has less axial dispersion in this example, while the Cartesian grid has less along the body diagonal. At a midpoint the FCC endpoint loses about 2.38 dB along X. The grid with less phase error can still have more interpolation loss.

## Interior plane waves

Write the pressure as exp(jωt − j **k**·**x**), with ω = 2π*f*. Let **q** = *h* **k**, where *h* is the grid spacing, λ = *c*₀ Δ*t* / *h* and *c*₀ = 343.2 m/s. Substitute the plane wave into the second-order time update. For the six Cartesian neighbors or the twelve face-centered cubic (FCC) neighbors with weight 1/4, the resulting dispersion relation is

```text
λ² D(q) = 4 sin²(π f Δt)
D_cart  = 4 Σᵢ sin²(qᵢ / 2)
D_fcc   = 3 − Σᵢ<ⱼ cos(qᵢ) cos(qⱼ)
```

The selected directions have one, two or three equal nonzero components. Solve on the first propagating branch. For example, a face diagonal gives *D*<sub>fcc</sub> = 4 − (1 + cos *q*ₓ)². The [tests](../../tests/test_wave_grid.py) independently sum the shifted plane waves at every neighbor at all 49 frequencies.

## Point coupling

The pinned [point interpolator](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/fdtd/sim_comms.py#L175-L236) uses eight corners with cube edge Δ = *h* on Cartesian and Δ = 2*h* on FCC. A source offset *a* in [0, 1] along one axis projects onto that plane wave with the following gain relative to the exact point, after removing the source cell scaling.

```text
G = (1 − a) exp(−j a kᵢ Δ) + a exp(j (1 − a) kᵢ Δ)
|G|² = 1 − 4 a (1 − a) sin²(kᵢ Δ / 2)
```

Multiply the three axis factors for a source. Use the complex conjugate at a receiver for the same propagation direction. Reversing the path exchanges endpoints and negates **k**, preserving the product. None of these gains includes spherical spreading, boundary reflections or a microphone calibration. Do not use them as a channel equalizer.

## Check rigid cavity modes

A common error in the wall position can shift every resonance while preserving reciprocity. The [cavity check](../../scripts/archive/check_room_modes.py) measures the frequencies of three axial and three tangential modes in a rectangular box. Set up the [pinned CPU environment](pffdtd_scene.md#run-the-cpu-reference) and run from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_room_modes.py
```

Use lengths *L* = (2.145, 1.4586, 1.1154) m and *c*₀ = 343.2 m/s. For 8 and 16 PPW at **500 Hz**, the respective cell counts *N* are (25, 17, 13) and (50, 34, 26). Place all six faces halfway between Cartesian nodes. Require exactly the directed links crossing those faces to be blocked, including both directions. On FCC, half-cell reflection changes lattice parity and removing diagonal neighbors changes tangential coupling. The [rigid floor analysis](#two-discrete-references) explains why this Cartesian reference would not transfer directly.

1. Measure fractional coordinates (0.213, 0.253, 0.277) and (0.691, 0.717, 0.722) from the lower corner in units of *L*. Drive the first point with two opposite impulses one tick apart to avoid a ramp in the spatial mean. Record 30 ms, then swap the two omnidirectional points.
2. Before each update, project the interior pressure onto the unit-normalized product of cos(π *m*ᵢ (*j*ᵢ + ½) / *N*ᵢ) along each axis, starting at cell *j*ᵢ = 0. For each mode *m*, fit `a[n−1] + a[n+1] = b a[n]` by least squares from *n* = 2 through the penultimate sample. Infer *f* = acos(*b*/2) / (2π Δ*t*) without specifying a target frequency.
3. Compare with the discrete value `asin(λ ‖sin(π m / (2N))‖₂) / (π Δt)` and the continuum value *c*₀ ‖*m* / *L*‖₂ / 2. The [offline tests](../../tests/test_room_modes.py) independently apply the six-neighbor operator with mirrored end cells.

| Mode | Continuum (Hz) | Measured at 8 PPW (Hz) | Measured at 16 PPW (Hz) |
| --- | ---: | ---: | ---: |
| 100 | 80.000000 | 79.964859 | 79.991217 |
| 010 | 117.647059 | 117.535248 | 117.619124 |
| 001 | 153.846154 | 153.595968 | 153.783676 |
| 110 | 142.270273 | 142.200637 | 142.252881 |
| 101 | 173.403111 | 173.224701 | 173.358567 |
| 011 | 193.673616 | 193.522613 | 193.635939 |

Both directions agree at the precision shown. Every mode moves toward the continuum, with the worst relative error falling from 0.162621% to 0.040611%. The largest discrepancy from the discrete solution was 1.66 × 10⁻¹¹ Hz (limit 10⁻⁸ Hz). The relative recurrence residual and energy drift after the drive stayed below 2.2 × 10⁻¹⁴ (limit 10⁻¹⁰). Rigid walls dissipated no energy. The worst relative microphone error on reversal was −279.61 dB (limit −40 dB). These checks use the simulated full field. The [vehicle check](../context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) shows how a short microphone record can yield recurrent spectral peaks even with a single echo. It cannot identify adjacent modes on its own.

### Predict the microphone waveform

The same command checks every recorded sample against the [complete discrete solution](../../scripts/_box_response.py). A gain error or a one-sample shift in both directions could preserve both reciprocity and the modal frequencies.

For each mode, interpolate the unit-normalized cosine product at the source and microphone separately using the surrounding grid nodes. Call the two projections *S* and *R*. With angular frequency θ = 2π *f* Δ*t* from the discrete spectrum above, sum

```text
(λ² / h) S R cos((n − ½) θ) / cos(θ / 2)
```

over all modes for *n* ≥ 1. The source adds λ² / *h* times its interpolation weights on the first update and subtracts the same amount on the second. The formula is the difference of the two impulse solutions. The spatially uniform mode contributes a step, including at the first nonzero tick. Sample zero precedes the first update. Compare the entire record without shifting or fitting its gain. The relative ℓ₂ error in each direction must stay below 10⁻¹⁰.

| PPW | Worst trace error | Modes at or below 500 Hz / total | 15 ms error | 30 ms error |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2.88 × 10⁻¹⁴ | 77 / 5,525 | 0.02736 | 0.16918 |
| 16 | 5.73 × 10⁻¹⁴ | 73 / 44,200 | 0.36310 | 0.20365 |

The last two columns compare the truncated and complete **predictions**. Transform samples with 0 ≤ *t* < window length directly at 40, 50, …, 400 Hz. Divide the ℓ₂ norm of the complex difference by that of the complete spectrum. The bipolar drive is broadband. Short rectangular windows mix higher modes into the observed band, and increasing the duration changes the interference in either direction. These errors depend on the points, cutoff and window. The full-trace agreement checks the discrete update and clock. It leaves vehicle damping and absolute transducer response open.

## Check the rigid MPV spectrum

The [MPV experiment](../../scripts/archive/check_cabin_modes.py) asks how close adjacent modes can be on a generated cabin mesh. Compare the [eight-seat preset](../../configs/vehicles/mpv_3row.json) with its five configured occupants absent and present. Treat **every surface as rigid**, including the seats, occupants and glass. This isolates the shape of the air region. It provides no damping or microphone levels.

From the repository root, create the scenes in the [geometry environment](pffdtd_scene.md#write-a-scene). Run the second command in the [pinned CPU environment](pffdtd_scene.md#run-the-cpu-reference) using its `trial` path.

```sh
python scripts/archive/check_cabin_modes.py --export "$trial/mpv-scenes"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_cabin_modes.py "$trial/mpv-scenes"
```

The export creates a new folder with three scenes. The default comparison uses `seats.json` and `occupied.json`. The [seat removal check](#does-installing-seats-lower-the-longitudinal-frequencies) also uses `fixed_trim.json`. Use seed 19 and *c*₀ = 343.2 m/s. The spectrum depends only on the voxel links and clock. The [coupling check](#do-the-two-close-modes-keep-their-shapes) uses the exported point pair. The default calculation stops before time stepping. Use [the drive check](#drive-the-rigid-mpv) for a time-domain comparison.

1. Check the inward triangles and construct Cartesian grids at 12, 16 and 20 points per wavelength (PPW) at 500 Hz. The spacings are 57.20, 42.90 and 34.32 mm. Use the same 3.5-cell exterior padding at each resolution. Verify that each blocked link has a blocked reverse.
2. Build the undirected graph of open links without wrapping across rows. Require exactly two connected components. The exterior must contain every outermost grid node. Restrict the calculation to the enclosed component. Compare the number of enclosed nodes times *h*³ with the mesh volume.
3. Form the unscaled positive graph Laplacian *L* on the interior. Each row counts open neighbors on the diagonal and subtracts each neighbor once. A missing link contributes zero normal flux. Use a symmetric sparse solve initialized with seed 19. Require one constant mode within 10⁻¹⁰ of zero and ‖*L v* − μ*v*‖₂ below 10⁻⁸ for every unit eigenvector *v*.
4. For the first twelve nonconstant modes, the Cartesian update gives 4 sin²(π *f* Δ*t*) = λ² μ, where λ = *c*₀ Δ*t* / *h* = 0.999 / √3. Use the lower frequency branch. The [offline tests](../../tests/test_cabin_modes.py) compare against independent cosine products and a discrete rectangular spectrum. They also open a leak, split the interior and damage individual links.

The script prints the full sorted lists. The smallest gap in each run falls between entries seven and eight, counting from the first nonconstant mode.

| State | PPW | Air cells | Mesh (m³) | Grid (m³) | Modes 7 and 8 (Hz) | Min gap (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seats | 12 | 29,138 | 5.40410 | 5.45315 | 152.99, 154.16 | 1.169 |
| Occupied | 12 | 27,982 | 5.19361 | 5.23681 | 151.05, 151.97 | 0.917 |
| Seats | 16 | 68,143 | 5.40410 | 5.38013 | 151.95, 152.54 | 0.593 |
| Occupied | 16 | 65,398 | 5.19361 | 5.16341 | 149.92, 150.29 | 0.376 |
| Seats | 20 | 133,827 | 5.40410 | 5.40985 | 152.12, 152.90 | 0.779 |
| Occupied | 20 | 128,626 | 5.19361 | 5.19961 | 150.22, 150.94 | 0.720 |

Gaps use the unrounded frequencies. The largest residual was 3.63 × 10⁻¹¹. That checks the discrete eigenproblem. The minimum spacing among the first twelve modes changes nonmonotonically with resolution in both states. Grid volume comes within 0.12% of mesh volume at 20 PPW, but even a close volume match can hide errors in individual wall positions. Sorting by frequency does not track mode shapes across grids or seat states.

For comparison, the [85 ms minivan records](../context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) have a reciprocal duration of 11.76 Hz. Both members of the close pair fit well within that interval. The measured 149 Hz and 144 Hz peaks come from separate source averages in a different vehicle. A frequency coincidence cannot identify an eigenmode. A vehicle comparison still needs registered boundaries, losses and the contribution of each mode to a given source and receiver.

### Does installing seats lower the longitudinal frequencies?

**Both longitudinal candidates move down on all three grids**, even though the seats reduce the enclosed air volume. The second candidate is mode **3** in frequency order. Comparing the two lowest frequencies alone would miss it.

Use a fresh [MPV export](#check-the-rigid-mpv-spectrum). It includes `fixed_trim.json` with the dashboard and console retained but no seats. Compare it to `seats.json` with all eight seats installed. Both are unoccupied. Run in the same isolated CPU environment.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_cabin_modes.py "$trial/mpv-scenes" --seat-removal
```

Compare the first four nonconstant pressure fields with the two longitudinal box shapes cos(π*x*/*L*) and cos(2π*x*/*L*) using the preset length *L* = 3.32 m. Apply the [modal assurance criterion (MAC)](#do-the-two-close-modes-keep-their-shapes) at the same 15,849 regular air points across all six grids. Pick the highest MAC for each shape and retain the other scores to check for ambiguity. The table reports each frequency in Hz and its MAC in parentheses. Changes are relative to the same grid without seats.

| PPW | First without seats | First with seats | Change | Second without seats | Second with seats | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 63.151 (0.931) | 57.907 (0.922) | −8.3% | 116.342 (0.536) | 109.027 (0.626) | −6.3% |
| 16 | 62.941 (0.942) | 56.927 (0.932) | −9.6% | 115.589 (0.569) | 107.558 (0.654) | −6.9% |
| 20 | 63.027 (0.929) | 57.405 (0.919) | −8.9% | 116.047 (0.517) | 108.831 (0.601) | −6.2% |

Mode 1 best matches the first cosine. For the second cosine the highest competing score is 0.191, also on mode 1. Mode 2 scores below 0.001 on both shapes throughout. The second match is weaker than the first. A cosine describes an ideal box, and restricting the comparison to common points can break orthogonality. The variation with resolution measures grid sensitivity only.

As a separate check, the second output table compares the four shapes directly between states on each grid. Each unseated candidate has its largest MAC at the corresponding seated candidate. For mode 1 this score exceeds 0.992 on all three grids. For mode 3 it ranges from 0.925 to 0.938. The second candidate thus resembles its counterpart across states more closely than it resembles the ideal cosine.

**Independent vehicle check.** M. A. Sanderson and T. Onsay (2007), [*CAE Interior Cavity Model Validation using Acoustic Modal Analysis*](https://doi.org/10.4271/2007-01-2167), used a rear woofer, a moving microphone array and a 10–250 Hz sweep in a minivan. They measured pressure relative to woofer acceleration. [Tables 1–2 and Figs. 13–15, PDF pp. 4–7](https://cdn.mediavalet.com/usva/roush/--HHbNQdD0uJED_AFqazIA/-ZCJLpegHEuv-aov-CXbbw/Original/CAEInteriorCavityModelVal.pdf#page=4) compare the same vehicle with all three rows removed and installed.

- Without seats they report 42.9 and 85.8 Hz for the first two longitudinal shapes. With seats they group **38.6, 40.7 and 49.4 Hz** under the first. The rigid preset gives one strong first match and cannot account for this grouping.
- The second longitudinal entry becomes **74.9 Hz** (fourth measured mode), down 12.7%. The rigid calculation gives the same direction and a smaller fractional shift. The studied vehicle has different dimensions, damping and flexible boundaries. This comparison cannot assign the difference to a particular cause or validate the preset against that vehicle.

Use the paper's test columns for those changes. Its box calculation on p. 1 gives *c* = 343 m/s and *L* = 3.8 m, implying *c*/(2*L*) ≈ 45.13 Hz. Table 1 prints 44.2 Hz. Keep both figures separate from the measured 42.9 Hz and from the 343.2 m/s clock used here.

### Do the two close modes keep their shapes?

**The two shapes almost exchange places between 12 and 20 PPW.** This happens with both seat states. The pair as a whole is much more consistent. Run the two [MPV commands](#check-the-rigid-mpv-spectrum) above to print the field and point comparisons with the spectrum.

The [shape check](../../scripts/_mode_shapes.py) samples the seventh and eighth nonconstant pressure fields at the same physical points. Start at the centers of the coarsest interpolation cubes. For every grid and both states, require all eight surrounding nodes to be interior air and off the voxel boundary, even at zero interpolation weight. This leaves 13,784 common points. Use trilinear interpolation. This restriction excludes near-wall behavior and can break orthogonality between sampled modes.

For a pair of grids *A*, *B* in the same state, MAC *ij* is the modal assurance criterion |*a*ᵢᵀ*b*ⱼ|² / (‖*a*ᵢ‖² ‖*b*ⱼ‖²). Columns are the real pressure samples in frequency order on each grid. The sign of a mode is arbitrary. To compare the **two-dimensional spaces**, orthonormalize each pair with thin QR and take the singular values of *Q*ₐᵀ*Q*ᵦ. Both approach one as the spaces coincide, including under swaps and rotations. The table shows the smaller singular value.

| State | PPW A → B | MAC 77 | MAC 78 | MAC 87 | MAC 88 | Smaller σ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Seats | 12 → 16 | 0.659 | 0.229 | 0.316 | 0.767 | 0.989 |
| Seats | 12 → 20 | 0.009 | 0.974 | 0.975 | 0.028 | 0.994 |
| Seats | 16 → 20 | 0.425 | 0.512 | 0.667 | 0.361 | 0.989 |
| Occupied | 12 → 16 | 0.251 | 0.620 | 0.680 | 0.417 | 0.986 |
| Occupied | 12 → 20 | 0.065 | 0.933 | 0.945 | 0.040 | 0.992 |
| Occupied | 16 → 20 | 0.492 | 0.497 | 0.614 | 0.365 | 0.988 |

**Point participation.** Scale each eigenvector to unit mean square over its entire enclosed grid before sampling. At the synthetic source *S* = (1.38, 0, 0.84) m and receiver *R* = (2.30, 0, 0.90) m, compare the interpolated values against the pinned source and receiver stencils. Exchange the roles and check again to absolute tolerance 10⁻¹¹. The dimensionless product *Sᵢ Rᵢ* is reciprocal and invariant to a sign flip of the eigenvector. Keep its sign. Use the unrounded values to sum the two products.

| State | PPW | S₇ R₇ | S₈ R₈ | Sum |
| --- | ---: | ---: | ---: | ---: |
| Seats | 12 | −0.00330 | −1.29592 | −1.29922 |
| Seats | 16 | −0.26982 | −0.93063 | −1.20045 |
| Seats | 20 | −1.07290 | −0.03653 | −1.10944 |
| Occupied | 12 | −0.06212 | −1.22507 | −1.28720 |
| Occupied | 16 | −0.54544 | −0.70602 | −1.25146 |
| Occupied | 20 | −1.14804 | +0.00005 | −1.14800 |

On the finest occupied grid, mode eight has small values at both points (absolute amplitudes 0.00383 and 0.01186). That mode has very little coupling here. On the coarsest grid, the eighth product dominates. The sum is invariant under an orthogonal rotation **within** one grid's pair, yet still changes with resolution. A pressure response would weight the products by different frequency-dependent factors including losses. This check cannot establish a peak level, decay time or correspondence to a microphone in a measured vehicle.

### Drive the rigid MPV

The independent graph calculation predicts the frequency and signed pressure contribution of each mode. Can the [pinned CPU engine](pffdtd_scene.md#run-the-cpu-reference) reproduce both when driven at a point? After the [MPV export](#check-the-rigid-mpv-spectrum), run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_cabin_modes.py "$trial/mpv-scenes" --drive
```

The [drive check](../../scripts/_driven_modes.py) marks every wall node rigid on the same voxel links. Use the two [coupling points](#do-the-two-close-modes-keep-their-shapes) in both directions. Add the interpolated source with weights λ² / *h* on update zero and subtract it on update one. Capture 85 ms from time zero including the initial zero field.

For each of modes 7–9, let *v* have unit mean square over the *N* interior nodes and *S*, *R* be its trilinear samples at the source and receiver. Before each update take *R v*ᵀ*p*[*n*] / *N* over the **whole** interior, including wall nodes. Compare with the [bipolar solution](#predict-the-microphone-waveform) for *n* ≥ 1,

```text
(λ² / h) (S R / N) cos((n − ½) θ) / cos(θ / 2),    θ = 2π f Δt.
```

No gain or delay is fitted. Separately infer frequency from the unforced samples using the [box recurrence](#check-rigid-cavity-modes). Reversing the points must also reproduce the complete microphone trace, including modes outside this projection. Both final field states must vanish outside the enclosure. The [offline tests](../../tests/test_driven_modes.py) step a small box directly and check sign, scale, timing, mode mixing and silent projections.

Over the two states, three grids and both drive directions the largest frequency discrepancy was 1.03 × 10⁻⁹ Hz or less (limit 10⁻⁷ Hz). The worst relative recurrence residual was below 5.4 × 10⁻¹² and the largest relative ℓ₂ error for an individual modal contribution was below 3.0 × 10⁻¹⁰ (limits 10⁻¹⁰ and 10⁻⁸). Post-drive energy drift stayed below 4.5 × 10⁻¹⁴ with no recorded loss. The worst full-trace reciprocity error was −263.87 dB (limit −40 dB).

**Short records.** Sum the signed contributions of modes 7 and 8 only, then check the complete microphone trace separately. Transform each from *t* = 0 up to but excluding 85 or 60 ms at the native clock. List every interior local power maximum from 145 to 160 Hz on a 0.01 Hz evaluation grid. There is no prominence or separation filter here. Finer sampling of a short spectrum adds no observation time.

| State | PPW | Pair 85 ms (Hz) | Pair 60 ms (Hz) | Mic 85 ms (Hz) | Mic 60 ms (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seats | 12 | 154.24 | 154.16 | 153.72 | 155.05 |
| Occupied | 12 | 152.03 | 152.08 | 151.48 | 151.70 |
| Seats | 16 | 152.53 | 152.51 | 148.64 | 151.41 |
| Occupied | 16 | 150.13 | 150.41 | 150.68 | 149.37 |
| Seats | 20 | 152.26 | 152.28 | 152.46 | 155.49 |
| Occupied | 20 | 150.22 | 150.50 | 152.43 | 149.25 |

Each window gives just one maximum for the pair. With seats at 16 PPW the two discrete frequencies are 151.95 and 152.54 Hz. The full 85 ms microphone spectrum peaks below both at 148.64 Hz. Other modes and the record boundary affect the sum. Only the full-field projections isolate each mode here. The [measured minivan peaks](../context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur) come from different sources and a different vehicle with losses.

### Can the microphone layout distinguish nearby modes?

Use the [verified McVAMPIRE archive](../context/IN_CAR_MCVAMPIRE.md#download-and-inspect) and the seated scene exported above. This check borrows the coordinates and record length only. It does not fit the [measured peaks](../context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_cabin_modes.py "$trial/mpv-scenes" \
    --array data/mcvampire/In-Car_McVAMPIRE_V1.0.zip
```

Translate the eight forward mouth points and fourteen microphones together as in the [early response comparison](../context/EARLY_WINDOWS.md). Place M1 at (0.635, −0.420, *z*) m. Require all eight corners at every point to lie in regular air. M1–4 lack support at *z* = 1.27 and 1.24 m on every grid. At the wave placement of 1.21 m, the same four fail at 12 PPW. All 22 points pass at 16 and 20 PPW. Only those two complete layouts enter the table.

A small minimum singular value (σmin) means that some unit combination of modes produces little signal. The [script](../../scripts/_modal_array.py) checks two different ways this can happen.

- **Time.** One column per ideal undamped complex tone at the simulated frequency, with unit norm over 2,040 samples at 24 kHz. Modes 7–9 span 151.95–159.22 Hz and 152.12–159.73 Hz on the two grids, less than 1/(85 ms) = 11.76 Hz apart from first to last.
- **Space.** One column per signed field with unit mean square over the cavity. Retain separate microphone rows. For *N* retained sites, divide each row in a site of *k* microphones by √(*Nk*). Pair consecutive microphones M1–12 into six sites, then use M13 and M14 individually. Try all 28 ways to remove two sites, reweighting the remaining six each time.

| PPW | Modes | Time σmin | Space σmin | Worst two sites removed | Remaining σmin |
| ---: | --- | ---: | ---: | --- | ---: |
| 16 | 7–8 | 0.06456 | 0.96152 | 1, 2 | 0.34194 |
| 20 | 7–8 | 0.08488 | 1.00729 | 1, 2 | 0.29042 |
| 16 | 7–9 | 0.03180 | 0.81391 | 3, 4 | 0.06415 |
| 20 | 7–9 | 0.04326 | 0.81170 | 3, 4 | 0.13794 |

The full array samples distinct spatial patterns even when the short tones are nearly dependent. Dropping M1–4 hurts the pair most. Including mode 9 moves the largest loss to M5–8 on both grids. Source position also matters. At seat 4 the absolute excitation of mode 9 is only 0.00803 and 0.00256, against RMS values of 0.67533 and 0.67125 across seats. These separate time and space checks give no measured pole estimates. Recovering those would require evidence about damping, excitation, registration and measurement noise.

Layout and duration derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Can the rigid modes predict another microphone site?

**The three simulated modes do poorly on the measured array.** The two grids agree that just two of eight forward mouths and one of six built-in loudspeakers beat predicting zero pressure. Distinct simulated shapes in the sampling check above do not establish that those shapes describe the measured field.

Use the [same seated scene and verified archive](#can-the-microphone-layout-distinguish-nearby-modes). Replace `--array` with `--predict` to include the pressure comparison. The original command still uses only layout and duration.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_cabin_modes.py "$trial/mpv-scenes" \
    --predict data/mcvampire/In-Car_McVAMPIRE_V1.0.zip
```

The [calculation](../../scripts/_mode_prediction.py) uses the same eight sites as the [spectral peak comparison](../context/IN_CAR_MCVAMPIRE.md#which-low-frequency-peaks-recur). The interval 140–160 Hz covers the lower shared peak and the three modeled frequencies. It was selected after inspecting the spectra. Use the original 24 kHz responses from time zero, first for 85 ms and then for 60 ms, without a taper. Evaluate complex pressure every 1 Hz. Adjacent frequency samples are correlated.

1. For each sweep and frequency, omit one whole microphone site. Fit a complex scalar per spatial pattern by least squares on the other seven sites. Use weight 1/2 per channel in a pair and 1 per singleton in the squared objective. Predict the omitted channels. Repeat until every microphone has been held out once.
2. Pool squared residuals across channels and frequencies with the same site weights. Divide by the corresponding measured energy and take the square root. Average this relative error across the sweeps in one family. A silent prediction scores 1. Values above 1 are worse.
3. **Uniform** predicts the mean pressure of the seven retained sites. **MPV** uses modes 7–9 at 1.21 m. The 12 PPW grid still lacks support for four microphones. **Other family** learns three real spatial patterns from all microphones of the six loudspeakers when testing mouths, and vice versa. Give each training sweep unit weighted norm. Concatenate its weighted real and imaginary columns, take the leading three left singular vectors across training sweeps and undo the microphone weights. This control knows the omitted microphones from separate recordings in the same vehicle.

| Window (ms) | Target | Uniform | MPV 16 PPW | MPV 20 PPW | Other family | Other family below 1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 85 | Forward mouths | 1.103 | 1.356 | 1.389 | 0.992 | 3/8 |
| 85 | Built-in | 1.104 | 1.171 | 1.212 | 0.852 | 5/6 |
| 60 | Forward mouths | 1.102 | 1.355 | 1.388 | 0.987 | 3/8 |
| 60 | Built-in | 1.103 | 1.166 | 1.209 | 0.865 | 5/6 |

**Known-field control.** Use the signed source and receiver samples for each simulated mode. Multiply their product by the derivative of a damped oscillator impulse, then sum the three terms. For decay *a* = ln(1000) / *T*₆₀ and damped angular frequency *b* = √((2π*f*)² − *a*²), the time factor is exp(−*at*) [cos(*bt*) − (*a* / *b*) sin(*bt*)]. Assume 120, 150 and 180 ms decay times in mode order for this synthetic signal only. With the same windows and three patterns, all four mean errors are below 10⁻¹². Omitting mode 9 raises them to 0.387–0.391.

Each frequency gets its own freely fitted coefficients. This tests spatial prediction, leaving the actual pole frequencies, damping and source signals unidentified. Simulated geometry, registration, boundary losses, direct sound and device responses all limit comparison with this one measured vehicle. A better next test needs independent geometry or device evidence and additional held-out measurements.

Measured spectra derived from Kaspar Müller and Tobias Wolff (Cerence GmbH), [In-Car McVAMPIRE V1.0](https://doi.org/10.5281/zenodo.12806684), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Verify the CPU updates

To check the analytical result against the external engine, export a fresh empty sedan in the CabinRIR `geometry` environment. These are the [burst test](../../tests/test_pffdtd_external.py) points in meters.

```python
from pathlib import Path

from cabinrir.geometry import load_cabin_spec
from cabinrir.geometry.shell import build_shell
from cabinrir.solvers.pffdtd_scene import export_scene

spec = load_cabin_spec("configs/vehicles/sedan.json")
shell = build_shell(spec, c0=343.2)
path = Path("outputs/sedan-grid.json")
path.parent.mkdir(exist_ok=True)
export_scene(
    path,
    shell,
    spec=spec,
    c0=343.2,
    source_positions=[[1.20, -0.01, 0.61]],
    receiver_positions=[[1.32, 0.04, 0.60], [1.00, -0.07, 0.60]],
)
```

Follow the [isolated CPU setup](pffdtd_scene.md#run-the-cpu-reference) through the dependency install. From the same shell with `trial` set, run the [optional diagnostic](../../scripts/archive/check_grid_updates.py). Omit `--ppw` to check just 8 PPW.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_grid_updates.py outputs/sedan-grid.json --ppw 8 10 12
```

1. Inject a unit impulse. Before it reaches a boundary, project the first two updated pressure fields onto exp(+j **k**·(**x** − **s**)), where **s** is the source. The first projection divided by the cell scaling must match the complex source gain above. The scaling is (*c*₀ Δ*t*)² / *h*³ on Cartesian and half that on FCC.
2. Check that the second projection divided by the first equals 2 cos(2π*f* Δ*t*). Test every direction and frequency with an absolute tolerance of 10⁻¹². The maximum error over the six runs here was 5.93 × 10⁻¹⁵.
3. Probe the receiver map separately. Before each readout, set one of the 16 monitor corners to one and the other 15 to zero. Check the physical channel order, weights and absence of leakage. Apply the recovered weights to the plane waves and compare with the analytical complex receiver gains. The two microphones must have disjoint stencils for this test.

These are the +X results at 1800 Hz. The script also prints both diagonals. R1 and R2 follow the export order.

| Grid | PPW | Direction | Excess (rad/m) | S (dB) | R1 (dB) | R2 (dB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Cartesian | 8 | axis | 0.484407 | -0.563 | -0.080 | -0.232 |
| FCC | 8 | axis | 0.001444 | -1.796 | -2.375 | -2.334 |
| Cartesian | 10 | axis | 0.303618 | -0.351 | -0.350 | -0.247 |
| FCC | 10 | axis | 0.000907 | -1.158 | -1.168 | -0.529 |
| Cartesian | 12 | axis | 0.208525 | -0.239 | -0.151 | -0.242 |
| FCC | 12 | axis | 0.000623 | -0.811 | -0.323 | -0.799 |

At these fixed points the excess wavenumber decreases with refinement. Endpoint loss can increase between grids. For example, the Cartesian R1 gain falls from −0.080 to −0.350 dB before recovering to −0.151 dB. At 12 PPW both FCC microphones still lose more level along X than their Cartesian counterparts.

To isolate a full 30 ms drive by time gating alone at 343.2 m/s would require over 10.29 m of excess reflected path. Use a shorter drive for an independent check of the native grid.

## Check spherical spreading

Run the [free-field diagnostic](../../scripts/archive/check_free_field.py) after the same isolated CPU setup. It creates temporary HDF5 inputs with no interior boundaries or materials. No scene file is needed.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_free_field.py --ppw 8 10 12
```

The two sources are at (0, 0, 0) and (0.007, −0.004, 0.003) m. Four receivers sit on grid nodes at 0.1716 m times (1, 0, 0), (2, 0, 0), (1, 1, 0) and (1, 1, 1). The other two are at (0.1505, 0.024, −0.035) and (0.296, 0.152, 0.065) m. All points are omnidirectional and fixed in meters across grids.

- Drive the eight source corners with the upstream impulse weights times a unit-sum Gaussian. Its standard deviation is 160 µs, centered at 960 µs and truncated at ±6 standard deviations. Record 3.5 ms on the native clock.
- Each update can cross at most one grid index along any axis. For each [exterior face](https://github.com/bsxfun/pffdtd/blob/aa319f6c86517cb95aabfae8656277da62c3ead5/python/fdtd/sim_fdtd.py#L867-L888), sum the minimum source-corner distance and minimum receiver-corner distance to that face in grid steps. Require at least as many steps as recorded samples. This excludes even the fastest discrete return.
- Advance one step per call so the pinned engine rebinds the previous field before each energy calculation. Check [energy balance and post-drive growth](pffdtd_scene.md#reproduce-the-physical-checks). Energy can stay constant until the pulse reaches an exterior face. The cabin check still requires net decay. Reverse all 12 pairs and require relative waveform error below 0.01 (−40 dB).
- Evaluate the discrete-time Fourier sums of the unscaled drive *X* and measured point response *Y* from 400 to 1800 Hz every 12.5 Hz. The 113 samples include all 49 overlap frequencies. This spacing samples a short response and does not provide independent 12.5 Hz resolution. Require |*X*| > 0.19. Compare to the scalar outgoing Green function in 1/m at distance *r* with no gain, delay or sample-period adjustment.

```text
Q = (Y / X) × 4πr × exp(+j2πfr/c₀)
```

**Error** is the largest |*Q* − 1|. **Phase** is the largest absolute angle of *Q* in radians. **Axis** gives 20 log₁₀|*Q*| for the 0.3432 m on-node path at 1800 Hz. **Tail** is the largest absolute change in *Q* when omitting samples after 3.15 ms. **Reverse** is the largest relative waveform error over the 12 pairs. Maxima can occur on different paths.

| Grid | PPW | Error | Phase (rad) | Axis (dB) | Tail | Reverse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | 0.158021 | 0.155896 | +0.0046 | 1.41e-07 | 1.88e-15 |
| FCC | 8 | 0.290956 | 0.089829 | +1.1067 | 7.00e-07 | 4.68e-15 |
| Cartesian | 10 | 0.099638 | 0.097411 | +0.0038 | 1.34e-09 | 2.19e-15 |
| FCC | 10 | 0.189631 | 0.055271 | +0.7021 | 1.35e-08 | 1.08e-14 |
| Cartesian | 12 | 0.068568 | 0.066790 | +0.0030 | 1.20e-09 | 2.43e-15 |
| FCC | 12 | 0.117580 | 0.029256 | +0.4853 | 1.01e-08 | 1.88e-14 |

Both grids reduce the worst error on these paths as resolution increases. The small axial phase error on FCC in the plane-wave check can coexist with a level error above 1 dB in spherical propagation. The [offline tests](../../tests/test_free_field.py) use exact integer delays and reject a one-tick shift or a factor-of-two gain. The script's limits of 0.30 complex error, 0.16 rad phase and 10⁻⁵ window sensitivity guard this specific experiment. They do not establish accuracy for a hybrid crossover.

The check concerns the native point transfer. It supplies no absolute transducer calibration in Pa, wall reflection check, or evidence for a global channel correction. The [output-clock experiment](crossover.md#cross-an-isolated-direct-path) applies the wave drive and sample conversion to this captured pulse and combines it with the corresponding geometric response.

### Move both endpoints within a cell

How much does the direct response change when the distance and direction stay fixed? Use [the isolated trial above](#check-spherical-spreading) on Cartesian grids. Each row uses a new excitation, both receivers and the same native clock, Gaussian drive, energy check and grid-face exclusion as the spherical spreading experiment.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_free_field.py --ppw 10 12 --subcell
```

Use receiver offsets **v** of (0.3432, 0, 0) and (0.1716, 0.1716, 0.1716) m from the source. Every component spans a whole number of cells on both grids. Move all three points by *ah* along **each** axis, where *h* is 17.16 mm at 10 PPW and 14.30 mm at 12 PPW. The same fraction *a* therefore represents different physical translations across grids.

For a point separation *r* = ‖**v**‖ let *G*(*r*) = exp(−jkr)/(4π*r*), with *k* = 2π*f* / 343.2. Divide the native pressure by the drive and *G*(*r*) to obtain *Q*. For an independent reference *C*, propagate analytically between the eight source corners and eight receiver corners. Each binary corner index **i** has trilinear weight *w*ᵢ, the product of *a* for each high coordinate and 1 − *a* for each low one.

```text
C = Σᵢ Σⱼ wᵢ wⱼ G(‖v + h(j − i)‖) / G(r)
Q − 1 = (C − 1) + (Q − C)
```

The corner term isolates interpolation with exact spherical propagation. The remainder includes the discrete evolution, native time sampling and finite capture with those same endpoints. Subtract complex pressures before taking magnitudes. The maxima below can occur on different paths or frequencies and need not add.

For both paths and all 49 frequencies from 1200 to 1800 Hz report maximum absolute total error, corner term and remainder. Shift measures |*Q*(*a*) − *Q*(0)| and Δ phase is the absolute argument of *Q*(*a*) times the conjugate of *Q*(0). Tail uses the full 400–1800 Hz window check above.

| PPW | *a* | Total | Corner | Remainder | Shift | Δ phase (rad) | Tail |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0 | 0.097395 | 0.000000 | 0.097395 | 0.000000 | 0.000000 | 1.21e-09 |
| 10 | 0.25 | 0.110777 | 0.058353 | 0.091165 | 0.061708 | 0.000599 | 3.65e-10 |
| 10 | 0.5 | 0.121229 | 0.077696 | 0.089102 | 0.081834 | 0.001087 | 2.29e-10 |
| 10 | 0.75 | 0.110777 | 0.058353 | 0.091165 | 0.061708 | 0.000599 | 3.65e-10 |
| 12 | 0 | 0.066789 | 0.000000 | 0.066789 | 0.000000 | 0.000000 | 1.20e-09 |
| 12 | 0.25 | 0.076917 | 0.040860 | 0.063800 | 0.042466 | 0.000287 | 7.88e-10 |
| 12 | 0.5 | 0.084484 | 0.054428 | 0.062808 | 0.056409 | 0.000517 | 6.09e-10 |
| 12 | 0.75 | 0.076917 | 0.040860 | 0.063800 | 0.042466 | 0.000287 | 7.88e-10 |

The largest change from moving the endpoints occurs at half a cell on both grids. The complex shift reaches 0.081834 at 10 PPW, yet phase moves by at most 0.001087 rad. Much of the propagation error is already present on the nodes where the corner term vanishes. Quarter and three-quarter offsets agree to the displayed precision. For the analytical sum the distribution of corner differences on each axis depends only on *a*(1 − *a*), as checked by an [independent 27-offset sum](../../tests/test_free_field.py).

This check isolates a common shift on two short direct paths. It cannot bound changes under unequal endpoint shifts, moving voxelized walls or interference between multiple paths. The [S4/M1 cabin result](crossover.md#resolve-the-s4m1-dip-by-reflection-order) uses a different normalization and includes reflections. A global delay correction would require separate timing evidence.

## Isolate one rigid reflection

A rigid plane in air has a positive pressure image. Use the same [isolated CPU environment](pffdtd_scene.md#run-the-cpu-reference), pulse, clock and 113 frequencies as above. The [script](../../scripts/archive/check_rigid_floor.py) builds its own room in a temporary directory.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_rigid_floor.py --ppw 8 10 12
```

The [inward box](../../scripts/_rigid_box.py) spans [−*a*, *a*] along X and Y and [0, *a*] along Z with *a* = 1.3728 m. All 12 triangles use the engine's rigid tag. Extend the grid down to −*a* with a 3.5-cell offset at both ends, placing the floor halfway between Z layers. Use a source at (0, 0, 0.12) m. R1 at (0, 0, 0.21) m and R2 at (0.16, 0, 0.13) m have image distances of 0.3300 and 0.2968 m. Add two shadow probes by negating the receivers' Z coordinates.

1. Record all four probes in air, then with the box, using identical grid indices and interpolation weights. Require both shadow records in the box to be exactly silent. Reverse the two interior paths in the box. Check energy balance on every run.
2. A grid node on a path from corner *s* to corner *r* in *N* steps satisfies |*i* − *s*| + |*i* − *r*| ≤ *N* along each axis. Bound *i* between (min *s* + min *r* − *N*) / 2 and (max *s* + max *r* + *N*) / 2, rounding outward. Keep this region plus a one-cell margin clear of the other five faces and the outer grid. This bound covers reversed paths too.
3. Check the reverse of every blocked link. In the region above, require exactly the two layers straddling the floor, keeping only even-parity nodes on FCC. Verify that all links crossing the floor are blocked and all others there are open. This also detects a hole that would pass a reverse-link test.
4. Subtract the air signal at each interior receiver from its in-box signal **before** transforming. Call the resulting transfer relative to the analytical image *D*, using the same normalization as *Q* above. Form *M* from the corresponding shadow probe in free air with that same image distance. Compare the entire difference waveform separately to the discrete prediction below.

### Two discrete references

On this Cartesian grid, mirroring each point also mirrors its interpolation corners. The rigid update replaces a missing neighbor by the boundary node itself. Hence the shadow waveform in air predicts the reflected waveform.

On FCC, mirroring across a half-cell plane flips lattice parity. The free-air mirror uses different corners. Also, removing four downward links changes tangential coupling. Use the original front stencils and solve for [transverse Fourier modes](../../scripts/_floor_modes.py) independently of the voxelizer. Write *m* = 0 for the first layer above the floor, *A* = (cos *q*ₓ + cos *q*ᵧ) / 2 and *B* = cos *q*ₓ cos *q*ᵧ. Summing the retained neighbor differences divided by four gives

```text
L_m = A (U_{m+1} + U_{m−1}) + (B − 3) U_m    in air
L_0 = A U_1 + (B − 2) U_0                    at the rigid floor
```

Start from rest and read before each update. Advance by 2*U* − *U*previous + λ²*L* with source scale λ²/(2*h*). Subtract the air solution from the half-space solution. Average over an even transverse period longer than the record in steps plus the largest horizontal corner separation in cells. Each horizontal axis contributes cosine weights 1/*P* at zero and π and 2/*P* elsewhere for period *P*. Trilinear weights factor by axis. Extend depth more than half a record beyond the deepest corner so no artificial return reaches a probe. [Offline tests](../../tests/test_floor_modes.py) compare against direct three-dimensional neighbor sums and count the paths for the first return.

### Rigid floor results

**Error** and **Phase** are maxima of |*D* − 1| and |arg *D*|. **Gap** is max |*D* − *M*|. **Tail** measures the change in *D* when dropping samples after 3.15 ms. **Discrete** and **Reverse** are relative waveform errors in the Euclidean norm, referenced to the discrete reflection and to the full interior forward signal, respectively.

| Grid | PPW | Probe | Error | Phase (rad) | Gap | Tail | Discrete | Reverse |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | R1 | 0.158331 | 0.147716 | 5.502e-15 | 2.31e-07 | 1.88e-15 | 6.45e-16 |
| Cartesian | 8 | R2 | 0.063934 | 0.058314 | 3.995e-15 | 8.12e-09 | 2.09e-15 | 8.09e-16 |
| FCC | 8 | R1 | 0.282433 | 0.017952 | 6.700e-02 | 3.90e-03 | 2.63e-14 | 2.89e-15 |
| FCC | 8 | R2 | 0.276934 | 0.179231 | 1.477e-01 | 3.98e-03 | 1.43e-14 | 1.25e-15 |
| Cartesian | 10 | R1 | 0.116602 | 0.096500 | 1.046e-14 | 2.94e-10 | 4.12e-15 | 7.19e-16 |
| Cartesian | 10 | R2 | 0.042581 | 0.037254 | 1.050e-14 | 1.89e-10 | 4.90e-15 | 1.11e-15 |
| FCC | 10 | R1 | 0.086732 | 0.052484 | 1.174e-01 | 3.24e-03 | 2.54e-14 | 2.02e-15 |
| FCC | 10 | R2 | 0.187190 | 0.133691 | 8.105e-02 | 3.30e-03 | 2.08e-14 | 2.16e-15 |
| Cartesian | 12 | R1 | 0.072715 | 0.068394 | 7.772e-15 | 4.29e-10 | 4.60e-15 | 8.84e-16 |
| Cartesian | 12 | R2 | 0.033106 | 0.027445 | 6.546e-15 | 8.43e-11 | 3.00e-15 | 8.62e-16 |
| FCC | 12 | R1 | 0.040291 | 0.018178 | 4.247e-02 | 2.57e-03 | 3.21e-14 | 1.97e-15 |
| FCC | 12 | R2 | 0.113657 | 0.113876 | 1.114e-01 | 2.62e-03 | 1.98e-14 | 3.40e-15 |

At 8 PPW the FCC mirror gap reaches 0.148 on R2 even though the independent discrete solution agrees with the recorded reflection to within 3 × 10⁻¹⁴ relative. The R1 mirror gap grows at 10 PPW while the analytical image error falls. These comparisons distinguish agreement with the update equations from accuracy in the continuum. The mirror gap alone cannot apportion the discrepancy between the boundary and the change in interpolation stencil.

The [regression checks](../../tests/test_rigid_floor.py) require error below 0.30, phase below 0.20 rad, tail change below 0.005, discrete error below 10⁻¹¹ and reverse error below 0.01. The gap limits are 10⁻¹² on Cartesian and 0.16 on FCC. These limits describe these two paths only. The window comparison does not bound the missing tail. The experiment supplies no wall displacement, fitted channel correction or validation of impedance boundaries.

### Shift the grid across a fixed rigid floor

How much of a single reflection's phase error can the position of the blocked links explain? Use the [same box and two receivers](#isolate-one-rigid-reflection). Keep the physical floor at *z* = 0 and every source and receiver position fixed. Move the origin of the Cartesian lattice vertically by *s* = ±*h*/4. This changes both the physical points' interpolation weights and the height of the plane halfway between the blocked layers.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_rigid_floor.py --ppw 8 10 12 --shift-floor-grid
```

The [link check](../../scripts/_rigid_box.py) verifies that the two layers straddle the physical floor at *s* − *h*/2 and *s* + *h*/2. The rigid Cartesian update has a discrete mirror plane at their midpoint. In free air, record the two original receivers and the two probes mirrored about that midpoint. A receiver at height *z* has its mirror at 2*s* − *z*. Keep the material-free box, direct subtraction, shadow silence, energy, finite-window, reciprocity and other-wall checks above. Only the numerical shadow probes move.

Let *r*₀ be the source distance to the image of the receiver across the physical floor and *r*ₛ the corresponding distance across the midpoint. Compare the same isolated pressure with each spherical image separately. Use signed Δ*r* = *r*ₛ − *r*₀. A lower midpoint lengthens the path.

- **Geometry** gives the predicted phase change −2π*f*Δ*r* / *c*₀ at 1500 Hz, in radians. **Observed** is the phase of the numerical reflection relative to the physical image at that frequency, including propagation and interpolation errors.
- **Physical** and **Midpoint** are the maximum absolute complex errors relative to the corresponding continuum image, including its spreading factor, over 1200–1800 Hz. Take each maximum separately. The earlier rigid regression limits use the midpoint reference and the full native band.
- **Discrete** compares the isolated waveform with the free-air mirror at the midpoint. **Reverse** compares the full forward and reverse pressure traces. Both use relative L₂.

| PPW | *s* / *h* | Probe | Δ*r* (mm) | Geometry | Observed | Physical | Midpoint | Discrete | Reverse |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | -0.25 | R1 | +10.725 | -0.294524 | -0.377344 | 0.482943 | 0.181953 | 2.32e-15 | 4.25e-16 |
| 8 | -0.25 | R2 | +9.088 | -0.249570 | -0.286272 | 0.354895 | 0.073255 | 2.36e-15 | 7.44e-16 |
| 8 | +0.25 | R1 | -10.725 | +0.294524 | +0.201955 | 0.201949 | 0.163232 | 3.46e-15 | 7.05e-16 |
| 8 | +0.25 | R2 | -8.975 | +0.246475 | +0.213484 | 0.239826 | 0.061666 | 2.96e-15 | 1.00e-15 |
| 10 | -0.25 | R1 | +8.580 | -0.235619 | -0.297125 | 0.380256 | 0.110240 | 2.80e-15 | 7.18e-16 |
| 10 | -0.25 | R2 | +7.262 | -0.199422 | -0.222177 | 0.275339 | 0.050413 | 2.80e-15 | 8.97e-16 |
| 10 | +0.25 | R1 | -8.580 | +0.235619 | +0.186429 | 0.194581 | 0.108644 | 4.78e-15 | 5.99e-16 |
| 10 | +0.25 | R2 | -7.190 | +0.197441 | +0.175780 | 0.200711 | 0.041718 | 6.04e-15 | 8.23e-16 |
| 12 | -0.25 | R1 | +7.150 | -0.196350 | -0.233497 | 0.297146 | 0.075661 | 2.77e-15 | 6.74e-16 |
| 12 | -0.25 | R2 | +6.047 | -0.166053 | -0.183315 | 0.226009 | 0.031034 | 2.03e-15 | 8.47e-16 |
| 12 | +0.25 | R1 | -7.150 | +0.196350 | +0.157387 | 0.166601 | 0.074634 | 6.27e-15 | 8.44e-16 |
| 12 | +0.25 | R2 | -5.997 | +0.164678 | +0.151006 | 0.173532 | 0.035613 | 4.75e-15 | 9.63e-16 |

On R1 at 10 PPW the midpoint moves by 8.58 mm between the two trials. The image path changes by twice that amount. The geometric phase change between trials is 0.471239 rad and the observed change is 0.483554 rad. R2 is oblique and changes by 0.397957 rad in the same records. A single delay would miss that path dependence.

Across all 12 cases the discrete return agrees with its free-air mirror within 7 × 10⁻¹⁵, yet the physical-image error reaches 0.482943. Changing the reference to the midpoint reduces the maximum error on each tested path. The remainder includes dispersion and endpoint interpolation. These two isolated rigid paths cannot establish an equivalent shift for sloping glass, a lossy panel or the [combined cabin response](crossover.md#resolve-the-s4m1-dip-by-reflection-order).

## Locate grid links at two cabin reflections

The [occupied hatchback S4/M1 path](crossover.md#resolve-the-s4m1-dip-by-reflection-order) has two first-order reflections. At the side glass and seat, some blocked grid links have midpoints in the air and others behind the panel. The signed mean can be small even when individual offsets are several millimeters.

Run `python -m pytest tests/test_reflection_links.py` with the dev and materials extras for an offline sloping plane. To check the actual voxelizer, use a checkout with the geometry extra and the [CPU reference environment](pffdtd_scene.md#run-the-cpu-reference) in `$trial`. Run from the repository root. The external interpreter needs the local source tree and the pinned PFFDTD Python code. The voxelizer uses placeholder resistances for scene setup. This check runs without fitting materials or propagating a wave.

```sh
base=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python scripts/archive/check_reflection_links.py --export "$base/scene"
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B \
    scripts/archive/check_reflection_links.py "$base/scene"
```

The [check](../../scripts/archive/check_reflection_links.py) uses seed 19 and 343.2 m/s. Trace M1 to S4 and center a 40 mm radius disk on each specular hit. The glass hit is at (1.0173, −0.6342, 1.0412) m and the seat hit at (1.6911, 0.5390, 0.3475) m. Treat coplanar triangles with matching inward normals and tags as one patch. The nearest other triangle is 173.5 mm away at the glass and 81.0 mm away at the seat. Both exceed the radius plus two grid steps, even at 10 PPW.

For every node within 40 mm plus one grid step of the hit, compare the six outgoing link states with independent plane crossings. Check the air-side material, reverse side and projected area factors. Count a crossing once from the air side if its **intersection** lies inside the disk. Measure the signed distance of the **midpoint** to the CAD plane, positive toward the air. Weight each link by *h*² |**n** · **e**| for step *h*, inward unit normal **n** and link direction **e**. Their sum approximates the disk area (5026.5 mm²). The mean and RMS use these weights. The extrema include every counted link.

| PPW | Panel | cos θ | X/Y/Z links | Area mm² | Mean mm | RMS mm | Min mm | Max mm |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | glass_side_rear | 0.919936 | 0/17/5 | 5200.8 | -0.241 | 5.077 | -6.370 | 6.941 |
| 10 | seat_fabric | 0.838305 | 16/0/5 | 4919.9 | -1.030 | 3.656 | -5.601 | 3.881 |
| 12 | glass_side_rear | 0.919936 | 0/25/5 | 5213.3 | -1.155 | 3.992 | -6.188 | 4.904 |
| 12 | seat_fabric | 0.838305 | 22/0/9 | 4860.6 | -0.823 | 3.635 | -6.244 | 4.470 |

Increasing resolution reduced glass RMS offset but increased its absolute mean. At the seat the RMS barely changed. For scale, moving a continuous plane 1 mm toward the air shortens a stationary reflected path by about 2 cos θ mm. At 1524 Hz this corresponds to a phase advance of 0.051 rad for the glass and 0.047 rad for the seat, holding the reflection gain fixed. The actual links do not move as a single plane. These samples locate the geometry only. They cannot determine a pressure error, explain the cancellation or justify changing the crossover delay.

### Isolate the hatchback endpoint weights

**At 1524 Hz the endpoint weights alone attenuate each of the three paths by 0.28–0.42 dB. Each phase change is below 0.0005 rad in magnitude.** Use the same exported scene and external environment [above](#locate-grid-links-at-two-cabin-reflections).

```sh
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B \
    scripts/archive/check_reflection_links.py "$base/scene" --coupling
```

For M1 at (0.84, −0.05, 1.085) m and S4 at (1.46, 0.66, 0.36) m, obtain the actual eight injection and eight readout corners from the engine. Rebuild the stencils in reverse and require the complex ratios to agree within 10⁻¹². Keep the positions, planes and speed of sound fixed.

For the direct path use the [spherical pressure sum](#move-both-endpoints-within-a-cell) with separate source and receiver weights. For each reflected path assume an infinite plane through the traced hit with unit pressure reflection. Mirror the receiver and **its original corners** about that plane, preserving the weights. Sampling new corners at the image would introduce a different interpolation. For each of the 64 pairs check that the ray to the mirrored corner intersects the plane inside the 40 mm disk.

Let *r* denote the point path length and *dᵢⱼ* the corresponding corner length, both direct or both mirrored. Use the following ratio of interpolated pressure to point pressure.

```text
C(f) = Σᵢ Σⱼ wᵢ wⱼ (r/dᵢⱼ) exp(−2πj f (dᵢⱼ − r) / 343.2)
```

Report 20 log₁₀|*C*| and arg *C* at the [original dip frequency](crossover.md#resolve-the-s4m1-dip-by-reflection-order). Take the maximum of |*C* − 1| and |arg *C*| separately over 1200–1800 Hz at 1 Hz spacing. Radius is the largest in-plane displacement of a corner hit from the point hit.

| PPW | Path | 1524 Hz (dB) | Phase (rad) | Max error | Max phase (rad) | Radius (mm) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Direct | -0.39153 | -0.000261 | 0.060999 | 0.000397 | — |
| 10 | glass_side_rear | -0.28477 | -0.000427 | 0.044729 | 0.000428 | 15.85 |
| 10 | seat_fabric | -0.42452 | +0.000455 | 0.066026 | 0.000659 | 17.17 |
| 12 | Direct | -0.30466 | +0.000460 | 0.047787 | 0.000754 | — |
| 12 | glass_side_rear | -0.30405 | -0.000072 | 0.047715 | 0.000121 | 13.19 |
| 12 | seat_fabric | -0.30768 | +0.000361 | 0.048266 | 0.000582 | 16.30 |

Refining the grid reduces the peak complex error on the direct and seat paths but increases it at the glass. These are per-path controls. Even small level changes can affect a sum near cancellation. The calculation omits finite-panel visibility, material response, grid evolution, other boundaries and multiple reflections. It supplies no common delay correction.

### Isolate the two inclined rigid returns

**At 1524 Hz, going from 10 to 12 PPW reduces the glass return's phase lag and increases the seat return's lag.** The result holds for every sample cut between 14 and 18 ms. It does not establish which reflection lags more at 12 PPW.

Use the same geometry checkout and exported scene as in the [link check](#locate-grid-links-at-two-cabin-reflections). This [calculation](../../scripts/archive/check_plane_returns.py) runs locally with NumPy once the CAD export is complete. It needs no external solver.

```sh
base=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/archive/check_reflection_links.py --export "$base/scene"
python scripts/archive/check_plane_returns.py "$base/scene"
python -m pytest tests/test_rigid_plane.py
```

Keep M1 and S4 in place. Replace each surface separately by an infinite rigid plane through its specular hit. Tags identify the original surfaces only. The image paths measure 2.1402 m and 1.5320 m. Use the scene minimum minus 3.5 grid steps as the origin on each axis, *h* = 343.2 / (2000 × PPW) m and *Δt* = λ*h* / 343.2 s with λ = 0.999 / √3. Use the [unit-sum Gaussian](../../scripts/archive/check_free_field.py) with σ = 0.16 ms. Record pressure before each update for 18 ms.

Subtract the free-air waveform from the plane waveform before evaluating the spectrum. Divide by the drive spectrum times the [interpolated image pressure](#isolate-the-hatchback-endpoint-weights). Use the corresponding direct reference for free air. No time or level adjustment is fitted.

| PPW | Plane | Air (rad) | Image (dB) | Image (rad) | Max phase | Max error | Cut | Phase range | Reverse |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | glass_side_rear | -0.0033 | +0.175 | -0.2420 | 0.3704 | 0.3620 | 0.0816 | -0.2551 to -0.2287 | 1.17e-13 |
| 10 | seat_fabric | -0.0033 | +0.772 | -0.0438 | 0.1051 | 0.1694 | 0.0245 | -0.0440 to -0.0340 | 6.11e-14 |
| 12 | glass_side_rear | -0.0023 | +0.347 | -0.0995 | 0.2285 | 0.2381 | 0.0326 | -0.1086 to -0.0930 | 3.89e-14 |
| 12 | seat_fabric | -0.0023 | +0.266 | -0.0999 | 0.1734 | 0.2116 | 0.0254 | -0.1097 to -0.0999 | 9.11e-14 |

- **Air** and **Image** give the phase and, for the image, level of the complex ratio at 1524 Hz. **Max phase** (absolute radians) and **Max error** (distance from unity) cover the reflection from 1200 to 1800 Hz at 1 Hz intervals.
- **Cut** is the maximum absolute change in either complex ratio when shortening the record one sample at a time down to 14 ms. **Phase range** covers the reflected phase at 1524 Hz over these windows, including 18 ms. The changes measure sensitivity to truncation. They do not bound the omitted tail.
- **Reverse** is the largest relative L2 waveform difference after exchanging the two omnidirectional points, across air, plane and their difference.

The image residual includes propagation along two legs and scattering by the grid steps. The direct path has a different length and direction. Its small phase error cannot remove dispersion from the reflected path. The infinite planes omit finite edges, losses, other surfaces and interactions between paths. Keep the [full cabin dip](crossover.md#resolve-the-s4m1-dip-by-reflection-order) separate.

<details>
<summary>How the finite three-dimensional update is evaluated</summary>

The [reference calculation](../../scripts/_rigid_plane.py) uses the six-neighbor pressure update
*u*ₙ₊₁ = (2*I* + λ²*L*)*u*ₙ − *u*ₙ₋₁ + (λ²/*h*)*x*ₙ **s**.
Here *L* sums neighbor differences without a spacing factor. Remove both directions of every link crossing the plane. **s** is the trilinear source stencil and *x* the drive. Sample with the receiver's trilinear weights.

Each plane is parallel to one grid axis. Fourier modes along that axis contribute 2 cos *q* − 2. The remaining two-dimensional difference operator *L*₂ has spectrum in [−8, 0]. Compute the first *N* Chebyshev moments of *B* = *I* + *L*₂ / 4 between the two bilinear stencils, where *N* is the sample count. A walk of length *k* visiting index *i* must satisfy |*i* − *s*| + |*i* − *r*| ≤ *k* on each coordinate for some source and receiver corners *s* and *r*. The finite section includes that range and a halo.

For each Chebyshev root cos θ, evolve the scalar recurrence with coefficient *A* = 2 + λ²(4 cos θ + 2 cos *q* − 6) and load *b*ₙ = λ²*x*ₙ / *h*. Check the final modal energy *v*ₙ² + *v*ₙ₋₁² − *A v*ₙ*v*ₙ₋₁ against accumulated work Σ (*v*ₖ₊₁ − *v*ₖ₋₁)*b*ₖ to within 10⁻⁹ of peak modal work.

Average the axial cosine terms with the original corner weights. If *D* is the largest axial corner separation in cells, use *Q* = floor((*N* + *D*) / 2) + 1 equally spaced midpoints on [0, π]. All terms have cosine order below 2*Q*, so the midpoint sum integrates them exactly up to roundoff. Each recorded sample has degree below *N* in cos θ. A cosine transform gives its polynomial coefficients to contract with the moments. The [independent tests](../../tests/test_rigid_plane.py) step a full three-dimensional array, check both tilted orientations and verify a half-cell floor against the mirrored stencil.

</details>

### Check propagation along each reflection leg

**The grid delays waves differently along the glass and seat paths.** Test that effect in unbounded air before attributing a return's phase to the wall. Reuse the [export above](#isolate-the-two-inclined-rigid-returns).

```sh
python scripts/archive/check_plane_returns.py "$base/scene" --legs
```

For each leg with displacement **d**, let *k* = 2π*f* / *c*₀. A Cartesian plane wave has phase steps **q** in radians per cell. The group velocity points along sin **q** (componentwise), which generally differs in direction from **q**. On the low branch, solve for the positive scale *a* by bisection.

```text
sin(qᵢ) = a dᵢ / maxⱼ |dⱼ|,    |qᵢ| < π/2
4 Σᵢ sin²(qᵢ/2) = [2 sin(λkh/2) / λ]²
phase relative to continuum = k |d| − q · d / h
```

Hold the continuum specular point fixed. Use it as a trilinear probe for the first free-air leg and a trilinear source for the second. Compare each record to its own continuum corner sum. For **return**, add the two phase predictions and use the original rigid-minus-air pressure and weighted image reference. No intermediate probe enters the reflection simulation.

All phases are in radians. **Observed** is the simulated phase at 1524 Hz relative to its reference. **Residual** subtracts the prediction. Negative values mean extra lag. **Cut range** covers the residual at 1524 Hz for every cut from 14 to 18 ms. **Max residual** is the largest absolute wrapped residual on the 1 Hz grid from 1200 through 1800 Hz at 18 ms.

| PPW | Plane | Path | Predicted | Observed | Residual | Cut range | Max residual |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | glass_side_rear | M1 to hit | -0.0847 | -0.0826 | +0.0021 | +0.0021 to +0.0021 | 0.0025 |
| 10 | glass_side_rear | hit to S4 | -0.0962 | -0.0962 | -0.0001 | -0.0001 to -0.0001 | 0.0001 |
| 10 | glass_side_rear | return | -0.1808 | -0.2420 | -0.0612 | -0.0743 to -0.0478 | 0.0989 |
| 10 | seat_fabric | M1 to hit | -0.0098 | -0.0108 | -0.0010 | -0.0010 to -0.0010 | 0.0012 |
| 10 | seat_fabric | hit to S4 | -0.0234 | -0.0221 | +0.0012 | +0.0012 to +0.0012 | 0.0015 |
| 10 | seat_fabric | return | -0.0331 | -0.0438 | -0.0107 | -0.0109 to -0.0009 | 0.0845 |
| 12 | glass_side_rear | M1 to hit | -0.0583 | -0.0568 | +0.0015 | +0.0015 to +0.0015 | 0.0018 |
| 12 | glass_side_rear | hit to S4 | -0.0661 | -0.0662 | -0.0001 | -0.0001 to -0.0001 | 0.0001 |
| 12 | glass_side_rear | return | -0.1244 | -0.0995 | +0.0249 | +0.0158 to +0.0313 | 0.0613 |
| 12 | seat_fabric | M1 to hit | -0.0067 | -0.0074 | -0.0007 | -0.0007 to -0.0007 | 0.0008 |
| 12 | seat_fabric | hit to S4 | -0.0161 | -0.0152 | +0.0009 | +0.0009 to +0.0009 | 0.0011 |
| 12 | seat_fabric | return | -0.0228 | -0.0999 | -0.0771 | -0.0869 to -0.0771 | 0.1396 |

The largest leg error stays below 0.003 rad. At 1524 Hz, refining the grid changes the glass return's residual from −0.0612 to +0.0249 rad and the seat's from −0.0107 to −0.0771 rad. Propagation alone does not explain the seat trend. This is a leading phase estimate at a fixed hit. The seat's last leg spans only about 1.16 wavelengths. Finite-distance effects, the reflection location and the stepped boundary can all contribute to the remainder. Do not use it as a material phase or a delay correction.

## Check a resistive floor

A point source near a resistive plane produces a return that continues after the specular image pulse. The same [two-probe experiment](#isolate-one-rigid-reflection) now uses a constant local normal resistance *Z* = 2ρ₀*c*₀ on the air side of the floor. Its normalized admittance β = ρ₀*c*₀ / *Z* is 0.5. This is a synthetic reference. It has no scattering term or fitted vehicle parameters.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/archive/check_rigid_floor.py --ppw 8 10 12 --resistive
```

### Discrete boundary

Use the [one-branch resistor](pffdtd_boundary.md) with DEF = (0, 2, 0). Check the branch loaded into the pinned engine and the [reachable floor links](../../scripts/_rigid_box.py). The front layer must carry material 0, the shadow layer the rigid marker. Each reachable area factor is 1 on Cartesian and 4/√2 on FCC. The engine multiplies the latter by 1/(2√2), giving an effective factor of 1 on both grids. Require energy balance, positive cumulative dissipation, decay after the drive, silent shadow probes and relative reciprocal error below 0.01 on the full front records.

For an independent [mode calculation](../../scripts/_floor_modes.py), use the FCC operator above or the six-neighbor Cartesian operator. At Cartesian depth *m* its two vertical neighbors have weight 1 and its center coefficient is 2 cos *q*ₓ + 2 cos *q*ᵧ − 6. Inject at scale λ²/*h* for Cartesian and λ²/(2*h*) for FCC. At the first air layer, the missing downward neighbors return one center value in either stencil. If *U*⁺ is the resulting rigid update, the resistor changes it to

```text
d = λβ/2
U_next = (U⁺ + d U_previous) / (1 + d)
```

Apply this to the wall run only. The [offline tests](../../tests/test_floor_modes.py) compare both grids with direct three-dimensional updates for β = 0 and 0.5. In the external check, subtract matched free air and require relative waveform error below 10⁻¹¹ against the discrete reflection.

### Finite-distance reference

Let *a* be horizontal separation, *H* the sum of the source and receiver heights above the plane, *r* = √(*a*² + *H*²) and μ = *H* / *r*. For the same unit-sum Gaussian *x* on each native clock, the [continuum calculation](../../scripts/_resistive_floor.py) uses the following reflected pressure. The first term is the plane-wave approximation at the specular angle.

```text
P_plane(t) = (μ − β)/(μ + β) · x(t − r/c₀)/(4πr)
W(D) = √((D + βH)² − (1 − β²)a²)
P(t) = P_plane(t) + β/(2π) ∫[r,∞) x(t − D/c₀) (D + βH)/W(D)³ dD
```

To derive the integral, take the Laplace variable *s* and transverse spatial frequency vector *k*. Each mode decays vertically at *q* = √(|*k*|² + *s*²/*c*₀²) with positive real part. The local boundary condition gives reflection factor (*q* − β*s*/*c*₀)/(*q* + β*s*/*c*₀). Expand it as one minus 2β*s*/*c*₀ times the integral of exp(−(*q* + β*s*/*c*₀)*u*) over *u* ≥ 0. Each integrand represents an image displaced down by *u*, at distance *R* = √(*a*² + (*H* + *u*)²), with extra delay β*u*/*c*₀. Change variable to *D* = *R* + β*u*. Then *R* d*D*/d*u* = *H* + *u* + β*R* = *W*. Integrating the time derivative by parts yields the leading term above and a tail proportional to −d(1/*W*)/d*D*.

For β = 0 the rigid image is exact. At β = μ the leading term vanishes while the tail remains. The integral of the kernel over all distances is 1/(*H* + β*r*), giving unit reflection relative to the rigid image at zero frequency for this finite geometry. The short record misses part of that tail.

Use 48-point Gauss–Legendre quadrature over emission time from zero to the smaller of 1.92 ms and *t* − *r*/*c*₀. Return zero before arrival. Normalize once on the drive clock. The [reference tests](../../tests/test_resistive_floor.py) check normal and oblique incidence, integrate over displaced images independently and double the quadrature order.

### Resistive results

Sample all three returns over the same 3.5 ms record. **Wave** and **Plane** are the largest absolute complex differences from *P*, divided bin by bin by the magnitude of the unobstructed rigid image spectrum. Use the same 113 frequencies from 400 to 1800 Hz. **Tail** is the maximum change in the normalized wave residual when both the numerical and continuum returns are cut at 3.15 ms. **Discrete** and **Reverse** use the waveform norms defined above.

| Grid | PPW | Probe | Wave | Plane | Tail | Discrete | Reverse |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | R1 | 0.119037 | 0.180472 | 4.737e-04 | 4.48e-14 | 5.26e-16 |
| Cartesian | 8 | R2 | 0.101314 | 0.221862 | 5.760e-04 | 1.69e-14 | 7.22e-16 |
| FCC | 8 | R1 | 0.061198 | 0.179165 | 1.513e-04 | 3.32e-14 | 1.81e-15 |
| FCC | 8 | R2 | 0.098795 | 0.220387 | 2.590e-04 | 1.63e-14 | 1.80e-15 |
| Cartesian | 10 | R1 | 0.086908 | 0.181556 | 3.982e-04 | 3.71e-14 | 8.06e-16 |
| Cartesian | 10 | R2 | 0.077127 | 0.223090 | 4.817e-04 | 2.16e-14 | 1.03e-15 |
| FCC | 10 | R1 | 0.070348 | 0.179794 | 1.510e-04 | 2.62e-14 | 2.88e-15 |
| FCC | 10 | R2 | 0.088834 | 0.221095 | 2.383e-04 | 1.89e-14 | 2.48e-15 |
| Cartesian | 12 | R1 | 0.073069 | 0.182275 | 3.475e-04 | 5.08e-14 | 7.28e-16 |
| Cartesian | 12 | R2 | 0.062514 | 0.223911 | 4.125e-04 | 2.91e-14 | 8.23e-16 |
| FCC | 12 | R1 | 0.055690 | 0.180212 | 1.243e-04 | 3.33e-14 | 1.50e-15 |
| FCC | 12 | R2 | 0.093055 | 0.221567 | 2.205e-04 | 2.72e-14 | 3.22e-15 |

In all twelve cases the numerical wave return is closer to the finite-distance reference than the plane-wave approximation by this maximum-error measure. The Cartesian errors decrease as the grid is refined. The FCC errors are nonmonotonic, for example R2 goes from 0.098795 to 0.088834 to 0.093055. Agreement with the discrete update to within 5.1 × 10⁻¹⁴ relative does not remove the physical error.

The plane-wave result omits the causal tail even with exact image distance and angle. Its error varies slightly with sampling clock and record length. A small **Tail** value means the difference of the two matched returns is stable to the shorter gate. It cannot bound the missing energy of either return. These results apply to a nearby source, a flat resistive surface and this drive. They leave frequency-dependent linings and vehicle registration open.
