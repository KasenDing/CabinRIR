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
