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

Follow the [isolated CPU setup](pffdtd_scene.md#run-the-cpu-reference) through the dependency install. From the same shell with `trial` set, run the [optional diagnostic](../../scripts/check_grid_updates.py). Omit `--ppw` to check just 8 PPW.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/check_grid_updates.py outputs/sedan-grid.json --ppw 8 10 12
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

The check leaves the production drive and readout unchanged. To isolate a full 30 ms drive by time gating alone at 343.2 m/s would require over 10.29 m of excess reflected path. A spherical-wave reference must still check absolute level and phase at independent positions. Any proposed correction also needs the [reciprocity and energy checks](pffdtd_scene.md#reproduce-the-physical-checks).
