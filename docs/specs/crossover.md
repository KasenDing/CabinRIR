# Coherent crossover and delay alignment

The [NumPy functions](../../src/cabinrir/solvers/crossover.py) combine two pressure responses on a shared sample clock. Use the [same physical source and receiver order](rir_tensor.md#file-layout), gain, polarity, sound speed and emission time. Resolve directivity and any reciprocal transpose before calling. See [ADR-0004](../adr/0004-coherent-crossover.md) for the design.

**Scope.** This is an offline signal processing step. The stochastic tail from the [CPU ray tracer](cpu_ray_tracing.md#timing-and-reproducibility) lacks coherent reflection phase. The [band-limited wave experiment](pffdtd_scene.md#run-a-band-limited-impulse) covers the overlap for a 1500 Hz crossover, but omits the low modes below 400 Hz. Its synthetic clock checks cannot establish broadband calibration or phase agreement between the physical solvers. The [three-monitor experiment](early_reflections.md#compare-three-monitors-with-both-wave-grids) checks that interval against coherent early impulses. It finds substantial residuals even on paths with similar relative levels. A physical hybrid run still requires validated solver responses, a common clock and a check of dispersion and level agreement for every path.

## Reproduce a known offset

From the project root, install `python -m pip install -e ".[dev,rir]"` and run `python -m pytest tests/test_crossover.py`. The functions require only NumPy. This synthetic example uses two microphones separated in arrival time by eight samples. The wave branch has an additional 2.25-sample delay on both paths.

```python
import numpy as np
from cabinrir.solvers.crossover import combine_bands, estimate_delay_samples

settings = {"sample_rate_hz": 16000, "crossover_hz": 2000}
offsets = np.arange(2048) - np.array([[[800], [808]]])
ray = (offsets == 0).astype(float)
t = offsets - 2.25
wave = np.sinc(t) * np.where(abs(t) < 384, np.cos(np.pi * t / 768) ** 4, 0)
lag = estimate_delay_samples(wave[0, 0], ray[0, 0], **settings)
samples, latency = combine_bands(wave, ray, wave_delay_samples=lag, **settings)

assert abs(lag - 2.25) < 1e-8
assert latency == 130
assert (samples.argmax(axis=-1) - latency).tolist() == [[800, 808]]
```

## Cross an isolated direct path

Use the [free-field setup](wave_grid.md#check-spherical-spreading) and its isolated PFFDTD interpreter. This diagnostic checks the clocks and the 1500 Hz split on 12 paths without cabin surfaces. Add `--crossover` to print two output rows after each native row.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 PYTHONPATH="$trial/pffdtd/python:$PWD/src" \
    "$trial/env/bin/python" -B scripts/check_free_field.py --ppw 8 10 12 --crossover
```

1. Capture both propagation directions using the short Gaussian. Convolve each 3.5 ms capture with the [30 ms wave drive](pffdtd_scene.md#run-a-band-limited-impulse) on the native clock. Right-pad with zeros through the interpolation lookahead and convert the digital weights to 16 and 48 kHz. Keep the Gaussian in the output.
2. For the high branch, render the omnidirectional direct transfer with the [early-path filter](early_reflections.md#render-finite-early-impulses) on each output clock. Convolve with the same continuous Gaussian sampled and normalized on that clock. Pad the low branch on the right to match lengths. Neither branch is advanced or peak-normalized.
3. Both filters carry 15 ms of latency. Use the known zero relative offset for every channel. The complementary filters add 128 or 384 samples (8 ms) and retain the complete linear convolution. The common filter latency is 23 ms, separate from the Gaussian center at 0.96 ms and the flight time.
4. Evaluate the full spectra by zero-padding to 160 ms and taking every other bin. For frequency *f* and path length *r* divide each branch by the reference below. *X* is the DTFT of the actual unit-sum Gaussian on the native clock. Use *L* = 0.015 s for either input and 0.023 s for the combined signal.

```text
reference = X(f) × exp(−j2πf (r/c₀ + L)) / (4πr)
```

From 400 to 1800 Hz the largest absolute complex change from the native wave ratio was **5.15e-05** after the drive and clock conversion. Dropping samples after 3.15 ms before filtering changed the ratio by at most **7.00e-07**. The geometric ratio differed from unity by at most **4.65e-05**. Limits for those three checks are 10⁻⁴, 10⁻⁵ and 10⁻⁴, respectively.

The table summarizes the **combined** transfer at the 49 overlap frequencies from 1200 to 1800 Hz. For the ratio *Q* to the reference, report the largest |*Q* − 1| and largest absolute phase. Step columns give the largest absolute change in level or phase between adjacent samples of *Q* spaced 12.5 Hz apart. Each maximum covers all 12 paths at both output rates.

| Grid | PPW | Error | Phase (rad) | Level step (dB) | Phase step (rad) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | 0.069427 | 0.065788 | 0.0385 | 0.00626 |
| FCC | 8 | 0.174697 | 0.045667 | 0.1515 | 0.00422 |
| Cartesian | 10 | 0.044371 | 0.041450 | 0.0245 | 0.00394 |
| FCC | 10 | 0.113154 | 0.034133 | 0.0957 | 0.00309 |
| Cartesian | 12 | 0.030769 | 0.028544 | 0.0195 | 0.00271 |
| FCC | 12 | 0.069649 | 0.012566 | 0.0575 | 0.00120 |

The [script](../../scripts/check_free_field.py) checks that error stays below 0.19 and phase below 0.08 rad for this point set. It also rejects adjacent changes of 0.2 dB or 0.01 rad or more. These regression limits apply at the sampled frequencies. The largest relative difference between reciprocal waveforms after combination was **1.10e-15**, below the 0.01 limit. The geometric branch is identical by construction under reversal for omnidirectional free-space points. The reverse test therefore measures how the numerical wave paths affect the combined result.

The output-clock change is small compared with propagation error. The [offline tests](../../tests/test_free_field.py) use exact delayed pulses and reject changed gain, swapped monitors, a small echo that introduces spectral ripple, and an incorrect latency. The short capture excludes boundary returns. Its window sensitivity cannot bound the unrecorded tail or establish equivalence to driving the engine for 81.5 ms. These are filtered direct-path tests. Blocked pairs, low cabin modes and emission-aligned HDF5 output remain separate work.

## Cross a direct path and one reflection

**A delay estimated at one microphone can make the other microphone worse.** The two solvers in this test already share an emission clock. An apparent lag from phase slope can include path-dependent propagation error. For these probes, retain the known clock as the control.

Use the same [isolated CPU setup](wave_grid.md#isolate-one-rigid-reflection) as the floor checks. The extra rows after each pair of native results use both complete front records. The two commands select a rigid floor and a [resistive floor](wave_grid.md#check-a-resistive-floor) respectively.

```bash
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B scripts/check_rigid_floor.py --ppw 8 10 12 --crossover
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B scripts/check_rigid_floor.py --ppw 8 10 12 --crossover --resistive
```

1. Keep direct and reflected pressure together in the 3.5 ms wave capture. Use the same drive, output filters and 1500 Hz crossover as in the [direct check](#cross-an-isolated-direct-path). On the geometric branch add the direct path and one image with pressure gain (μ − β)/(μ + β), where μ is the incidence cosine and β is 0 or 0.5. Use each path's own flight time and spreading. Neither point has directivity.
2. For the reference, add the direct Gaussian to the analytical finite-distance return on the **same native samples**. This includes the part of the resistive tail inside the gate. The geometric image omits that tail. Across 400–1800 Hz check the filtered wave and geometry against their respective native targets (recorded sum and analytical direct plus plane-wave term). Require each complex difference to be below 0.00025 times the reference magnitude.
3. Compare zero offset (**clock**) with a single delay estimated from the isolated free-air direct path to R1 at 16 kHz (**R1 fit**). Apply the same delay in seconds to both microphones at both rates in both directions. The free-air reference is independent of the floor. No level fit or delay estimate uses the reflected records.
4. Form the complex ratio *Q* of the combined spectrum to the reference after removing the known 15 ms input latency and the returned FIR latency in the comparison only. Keep the Gaussian and physical path delays. Require the reference magnitude to exceed 40% of the isolated direct magnitude. The dip near 1257 Hz at R2 with a rigid floor comes from interference between paths.

Each row below gives the maximum |*Q* − 1| across 49 frequencies from 1200 to 1800 Hz and both output rates. The sign of the estimated delay follows the [alignment convention](#estimate-a-common-delay).

| Grid | PPW | Floor | Estimate (µs) | R1 clock | R1 fit | R2 clock | R2 with R1 fit |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Cartesian | 8 | Rigid | +7.0071 | 0.045653 | 0.048584 | 0.058484 | 0.076125 |
| Cartesian | 8 | Resistive | +7.0071 | 0.044964 | 0.038730 | 0.053952 | 0.092653 |
| FCC | 8 | Rigid | -6.2435 | 0.173739 | 0.172385 | 0.225456 | 0.209055 |
| FCC | 8 | Resistive | -6.2435 | 0.165275 | 0.166036 | 0.176532 | 0.158296 |
| Cartesian | 10 | Rigid | +3.3123 | 0.035728 | 0.040568 | 0.050392 | 0.060760 |
| Cartesian | 10 | Resistive | +3.3123 | 0.032814 | 0.034465 | 0.048726 | 0.065619 |
| FCC | 10 | Rigid | +4.1914 | 0.072241 | 0.067033 | 0.172557 | 0.187273 |
| FCC | 10 | Resistive | +4.1914 | 0.075416 | 0.064255 | 0.125379 | 0.142792 |
| Cartesian | 12 | Rigid | +3.1066 | 0.019880 | 0.019060 | 0.039862 | 0.052817 |
| Cartesian | 12 | Resistive | +3.1066 | 0.022468 | 0.021014 | 0.048878 | 0.058467 |
| FCC | 12 | Rigid | +2.7991 | 0.047787 | 0.043761 | 0.133779 | 0.147443 |
| FCC | 12 | Resistive | +2.7991 | 0.052425 | 0.043066 | 0.072617 | 0.088974 |

The fitted delay reduced the maximum error in 8 of 12 cases at R1 and only 2 of 12 at R2. Both improved together only on the rigid FCC grid at 8 PPW. With a resistive floor on Cartesian at 8 PPW, for example, R1 improved from 0.045 to 0.039 while R2 worsened from 0.054 to 0.093.

The [script](../../scripts/_floor_crossover.py) also prints each rate, method, delay, receiver, complex error, absolute level and phase errors, adjacent changes and reciprocal error. The step sizes measure changes in *Q* per 12.5 Hz, so they exclude the continuum interference pattern. Each entry below is a maximum over all paths and rates.

| Timing | Level (dB) | Phase (rad) | Level step (dB) | Phase step (rad) | Reverse relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clock | 1.96346 | 0.163173 | 0.15693 | 0.012609 | 5.81e-16 |
| R1 fit | 1.96346 | 0.138049 | 0.15728 | 0.011268 | 5.86e-16 |

For these two probes the regression limits are 0.25 for complex error, 2.1 dB and 0.18 rad for absolute errors, 0.2 dB and 0.015 rad for steps, and 0.01 for the full reverse waveform error. The [offline tests](../../tests/test_floor_crossover.py) recover injected ±6 µs clock offsets on exact rigid images. None of these checks establishes a vehicle tolerance or reconstructs the unrecorded resistive tail.

## Apply the crossover to an array

The [measured steering comparison](../context/BEAMFORMING.md#wave-and-early-steering-through-the-crossover) combines wave pressure with early paths through two reflections. It keeps all 96 ms of the result at each output rate and checks cancellation on each microphone and across the array. On the seated MPV, microphone 4 shows over 20 dB of cancellation near 1443 Hz on both grids. The array norm alone misses that reduction. The experiment leaves full-band calibration and emission-aligned export open.

## Estimate a common delay

Supply two isolated 1-D broadband references of equal length with the same time origin. A positive result means the wave reference arrives later. The estimator evaluates the cross-spectrum `W · conj(R)` in 0.8–1.2 times the crossover frequency. For a pure delay *d* samples the unwrapped phase has slope −*d* against angular frequency in radians per sample. A least-squares line gives the estimate. Scaling each reference to unit peak before the FFT protects the phase calculation at extreme input levels.

Two checks guard the fit. Each reference must exceed 1% of its peak spectral magnitude throughout that band. After compensating the delay, the absolute phase residual must stay within 0.05 radians on every fitted bin. These are numerical screening choices. An overlapping echo, a notch or a polarity error can invalidate a reference. Inspect any rejected reference and establish timing independently before combining the branches. The estimator cannot distinguish a solver offset from a real change in propagation distance.

## Filter, align and retain latency

For 16 or 48 kHz sampling choose *f*<sub>c</sub> from 1500 through 4000 Hz. Both inputs need usable bandwidth through the overlap. The FIRs have finite stopband rejection. Check the actual input spectra outside the overlap as well.

- `crossover_filters` uses a Kaiser-windowed sinc (β = 8.6) normalized to unit DC gain. With *M* = ceil(12 · sample rate / crossover frequency), the filters have 2*M* + 1 taps. The high-pass response is the delayed unit impulse at *M* minus the low-pass. Their coherent sum is a pure delay, including at the crossover.
- `combine_bands` takes equal, finite arrays of shape `[sources, receivers, samples]`. For delay *d*, let *k* be the nearest integer. Delay the ray branch by max(*k*, 0) and the wave branch by max(−*k*, 0). For a residual *d* − *k* larger than 10⁻¹⁰ samples in magnitude, advance the wave branch by that signed residual with a 65-tap Kaiser-windowed sinc. Match its 32-sample center delay on the ray branch.
- The returned integer latency, measured from the original ray time zero, is *M* + max(*k*, 0) plus 32 when the fractional filter is active. The full linear convolution retains leading and trailing samples. Verify the common time origin, filter pre-ringing and any energy lost to cropping before writing an emission-aligned RIR. No gain or per-microphone shift is fitted.

[Offline tests](../../tests/test_crossover.py) cover spectral leakage, impulse reconstruction, known signed delays, complex errors through the crossover and reciprocal channel ordering on synthetic signals. These checks leave vehicle accuracy and actual solver reciprocity to the respective validation experiments.
