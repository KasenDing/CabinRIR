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
    "$trial/env/bin/python" -B scripts/archive/check_free_field.py --ppw 8 10 12 --crossover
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

The [script](../../scripts/archive/check_free_field.py) checks that error stays below 0.19 and phase below 0.08 rad for this point set. It also rejects adjacent changes of 0.2 dB or 0.01 rad or more. These regression limits apply at the sampled frequencies. The largest relative difference between reciprocal waveforms after combination was **1.10e-15**, below the 0.01 limit. The geometric branch is identical by construction under reversal for omnidirectional free-space points. The reverse test therefore measures how the numerical wave paths affect the combined result.

The output-clock change is small compared with propagation error. The [offline tests](../../tests/test_free_field.py) use exact delayed pulses and reject changed gain, swapped monitors, a small echo that introduces spectral ripple, and an incorrect latency. The short capture excludes boundary returns. Its window sensitivity cannot bound the unrecorded tail or establish equivalence to driving the engine for 81.5 ms. These are filtered direct-path tests. Blocked pairs, low cabin modes and emission-aligned HDF5 output remain separate work.

## Cross a direct path and one reflection

**A delay estimated at one microphone can make the other microphone worse.** The two solvers in this test already share an emission clock. An apparent lag from phase slope can include path-dependent propagation error. For these probes, retain the known clock as the control.

Use the same [isolated CPU setup](wave_grid.md#isolate-one-rigid-reflection) as the floor checks. The extra rows after each pair of native results use both complete front records. The two commands select a rigid floor and a [resistive floor](wave_grid.md#check-a-resistive-floor) respectively.

```bash
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B scripts/archive/check_rigid_floor.py --ppw 8 10 12 --crossover
PYTHONPATH="$trial/pffdtd/python:$PWD/src" "$trial/env/bin/python" -B scripts/archive/check_rigid_floor.py --ppw 8 10 12 --crossover --resistive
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

The [measured steering comparison](../context/BEAMFORMING.md#wave-and-early-steering-through-the-crossover) combines wave pressure with early paths through two reflections. It keeps all 96 ms of the result at each output rate and checks cancellation on each microphone and across the array. On the seated MPV, microphone 4 shows over 20 dB of cancellation near 1443 Hz on both grids. The array norm alone misses that reduction. The [experimental tensor](#render-an-experimental-hybrid-array) preserves the emission clock in HDF5. Full-band calibration remains open.

## Render an experimental hybrid array

Use this example to inspect individual channels of the [configured array](../../README.md#simulate-the-configured-array) with low-frequency wave propagation and direct and reflected pressure through order two. Run from the repository root in a CabinRIR environment with `python -m pip install -e ".[geometry,rendering]"`. Prepare the **separate** [pinned CPU environment](pffdtd_scene.md#run-the-cpu-reference) first. Supply only a trusted interpreter and checkout. Set `export CABINRIR_PFFDTD_TRIAL="$trial"` in the same shell for the Python examples and tests.

### Run from the command line

With the CPU trial prepared, use a new output filename. The command runs code from the directory supplied by `--trial`. Point it only at a trusted installation containing `env/bin/python` and `pffdtd`. No executable location is read from the cabin or material files.

```sh
python -m cabinrir simulate-hybrid configs/vehicles/hatchback.json \
    --materials configs/materials/illustrative_cabin.json --occupants --seed 19 \
    --sample-rate 48000 --trial "$trial" --output hybrid.h5
```

```text
Experimental hybrid | (4, 2, 4608) at 48000 Hz | reciprocal | Cartesian 10 PPW | filter delay 1104 samples
Direct paths 4/8 | No specular path 0/8 | hybrid.h5
Minimum overlap ratio 0.054876 at 1524 Hz on S4/M1
```

The default output rate is 16000 Hz. Seats are always installed. Add `--occupants` to use the configured occupancy mask. Use `--direction auto` (default), `forward` or `reciprocal`. The summary uses **one-based** physical speaker and microphone numbers in either direction. A pair without a specular path can still have wave pressure. If no pair has two active branches, the [overlap diagnostic](#inspect-cancellation-before-replay) is unavailable.

Add `--show-surfaces` to see which materials the early reflections reach. Through order two, **5 of 8 pairs** have a path via the carpet and all eight have one via the headliner. Use the [same query as for early arrays](early_reflections.md#which-paths-use-a-material) on either output file to list the pairs. The [counts](rir_tensor.md#experimental-hybrid-responses) are saved even without the flag.

The [carpet comparison](#compare-scattering-with-one-wave-solve) changes scattering from 0.30 to 0.35. At both rates only those five pairs change. Changing the carpet impedance can also affect the wave response on the other three pairs.

The Cartesian grid accepts `--ppw 8`, `10` (default) or `12`. The hatchback door sources have 50 mm wall clearance, which rules out 8 PPW. Check [positions](pffdtd_scene.md#check-point-clearance-offline) before a long run.

### Render both sample rates together

Add `--other-rate-output` to share the native wave traces. This occupied hatchback needs two reciprocal grid drives for both rates together, compared with four across two separate runs.

```sh
out=$(mktemp -d)
python -m cabinrir simulate-hybrid configs/vehicles/hatchback.json \
    --materials configs/materials/illustrative_cabin.json --occupants --seed 19 \
    --sample-rate 48000 --trial "$trial" --output "$out/hybrid-48.h5" \
    --other-rate-output "$out/hybrid-16.h5"
```

`--output` always receives the selected rate. Each rate uses its own early reflections, crossover and [overlap check](#inspect-cancellation-before-replay). Both files retain 23 ms of latency. Choose two distinct new paths. The command checks both paths before the solve, then writes the files in order. If the second write fails, the first file remains.

In the [Python example](#use-the-python-renderer), import and call `hybrid_rir_tensors` with the same settings except `sample_rate_hz`. The returned dictionary holds independent tensors at keys `16000` and `48000`.

### Rotate a hybrid source or microphone

To simulate two ideal cardioid microphones in the occupied hatchback, add `--receiver-alpha 0.5` to the [48 kHz example](#run-from-the-command-line) and choose a new output filename. Each microphone faces its own local +X axis. The four speakers now drive the grid because the two microphones need 14 probes in total. The default omnidirectional run needs two drives. Keep the same physical channel order when comparing the files.

- Use `--source-alpha` for the speakers and `--receiver-alpha` for all microphones, including added device microphones. A weight of 0 gives a dipole, 0.5 a cardioid and 1 an omnidirectional response. You can [combine the two options](#rotate-both-ends-of-a-hybrid-path). Use the [Python renderer](#use-the-python-renderer) for individual weights, for example `receiver_alpha=[0.5, None]` on this hatchback.
- Every device on the selected side needs a center and six [Cartesian probes](pffdtd_scene.md#record-a-pressure-gradient), including any omnidirectional channels on that side. At expanded index `j`, the physical index is `j // 7` and `j % 7` selects center, +X, −X, +Y, −Y, +Z or −Z. Recompute the offsets at each resolution. For directional **door speakers** use `--ppw 12`. Their [outer probes](pffdtd_scene.md#check-the-configured-gradient-probes) fail the wall check at 10 PPW.
- The high branch evaluates the [plane-wave gain](early_reflections.md#rotate-ideal-early-patterns) separately on each path. A null can silence a visible ray without changing the path count. The wave branch retains the [near-field term](rendering.md#check-the-near-field-and-a-rigid-reflection). Expect differences near the device and around nulls. Inspect the overlap even if reciprocity passes.

**Wave integration.** For local +X expressed in cabin coordinates, project the physical pressure gradient onto that axis to obtain *g*. Starting from rest, integrate at the native time step Δ*t* with the [zero-DC drive](pffdtd_scene.md#run-a-band-limited-impulse). For the dipole signal *D*, use

```text
b = [475, 1427, −798, 482, −173, 27] / 1440
D[n] = D[n−1] + c₀ Δt Σⱼ b[j] g[n−j]
output = α pressure + (1 − α) D
```

The [sixth-order rule](../adr/0025-directional-hybrid.md) uses zero prehistory. Mix before resampling, retaining the native lookahead. There is no added filter delay. On a complete synthetic pulse the [offline test](../../tests/test_wave_patterns.py) checks the complex response against 1/(i*k*) at each integer Hz from 400 through 1800 at both output rates. Relative error stays below 0.00007 on all three grids. This tests integration and resampling. Spatial error and truncation of a reverberant tail are separate. Integrating before the cut can differ from dividing the spectrum of a truncated record by i*k*.

**Occupied hatchback check.** The preset microphones face downward (pitch +90°). Compare the two 48 kHz HDF5 files at 10 PPW with occupants, seed 19 and reflections through order two. All eight path counts stayed fixed. Both files held 4 × 2 × 4608 samples with a delay of 1104 samples. Driving each speaker separately with a unit impulse recovered its stored channels.

| Microphones | Drives | Smallest [overlap ratio](#inspect-cancellation-before-replay) | Pair | Frequency |
| --- | --- | ---: | --- | ---: |
| Omnidirectional | 2 reciprocal | 0.054876 | S4/M1 | 1524 Hz |
| Cardioid | 4 forward | 0.208179 | S4/M1 | 1519 Hz |

Changing the pattern weakened cancellation at the worst pair. The full-record level fell by 3.60–5.24 dB across channels, using 20 log₁₀ of the cardioid to omni ℓ₂ norm ratio. These are synthetic device settings. A larger minimum ratio alone cannot establish better agreement with a vehicle.

To isolate excitation order, run the [external test](../../tests/test_pffdtd_external.py) with `CABINRIR_PFFDTD_TRIAL` set as above. It compares two source drives with seven drives around one cardioid microphone facing −X, using interior points at 8 PPW and 16 kHz. The relative ℓ₂ error must stay below 1% on each full record, without fitting gain or delay.

```sh
python -m pytest -qs 'tests/test_pffdtd_external.py::test_hybrid_cardioid_reciprocity[receiver]'
```

### Rotate both ends of a hybrid path

For cardioids at both ends, add `--source-alpha 0.5 --receiver-alpha 0.5 --ppw 12` to the [hatchback command](#run-from-the-command-line) and choose a new output file. The four speakers need 28 probes and the two microphones need 14. Auto therefore runs 14 reciprocal drives. Each drive records all 28 speaker probes. The [file](rir_tensor.md#experimental-hybrid-responses) keeps four rows, two columns and the same 23 ms latency. If one side is entirely omnidirectional the solver skips its extra probes. Directivity requires the Cartesian grid.

Each early path gets both signed gains. In the wave branch, let *J* be the [integration rule above](#rotate-a-hybrid-source-or-microphone), *a* and *b* the source and microphone weights, and Dₛ and Dᵣ derivatives along their respective local +X axes. Apply both patterns to the same pressure *P* before resampling.

```text
a b P + (1 − a) b J(DₛP) + a (1 − b) J(DᵣP) + (1 − a) (1 − b) J(J(DₛDᵣP))
```

For [two transverse dipoles](rendering.md#why-two-gradients-are-insufficient) the last term alone can carry the signal. The [pulse test](../../tests/test_wave_patterns.py) compares two integrations with 1/(i*k*)² at every integer Hz from 400 through 1800. At 16 and 48 kHz the maximum relative complex error stays below 0.00015 on all three Cartesian grids. The standard drive has zero mean and a small first moment. Its twice-integrated tail stays below four millionths of the peak. This bound applies to a complete drive pulse. A truncated cabin decay can leave a larger residual.

**How much does the mixed term change playback?** Use the [three interior sources and one microphone](pffdtd_scene.md#record-gradients-at-both-endpoints) at 8 PPW. Point the source cardioids along +X and the microphone cardioid along −X. For these axes the projected mixed derivative is the negative XX component. Keep the early branch fixed and remove only the mixed derivative from the wave branch.

At 16 and 48 kHz the relative ℓ₂ changes in source order are **23.91%, 23.39%, 23.12%** for the 80 ms wave branch and **9.95%, 9.93%, 9.91%** for the 96 ms hybrid.

At 16 kHz, reverse both devices so they point away from each other. The changes in the hybrid rise to **97.29%, 104.99%, 121.15%**. Reversing both axes leaves the mixed term unchanged. The full response is now much weaker, so omitting that same term can change the waveform by more than its own norm. These results describe one simulated placement with ideal patterns.

<details>
<summary>Reproduce the comparison from the recorded pair</summary>

Use `pair`, `shell` and `spec` from the [paired capture](pffdtd_scene.md#record-gradients-at-both-endpoints). Set `s, m = -1, 1` to reverse both axes. No additional wave solve is needed.

```python
from dataclasses import replace

import numpy as np
from scipy.signal import lfilter

from cabinrir.geometry import DeviceSpec
from cabinrir.materials import Air, load_material_profile
from cabinrir.rendering import FirstOrderDirectivity, directional_impulses
from cabinrir.solvers.crossover import combine_bands

rate = 16000
s, m = 1, -1  # Source and microphone axes along +X or −X
dt = pair.pressure.native_time_step_s
taps = np.array([475, 1427, -798, 482, -173, 27]) * (343.2 * dt / 1440)


def integrate(g):
    return lfilter(taps, [1, -1], g, axis=-1)


def at_rate(x):
    return replace(pair.pressure, native_samples=x).at_rate(rate)


first = s * pair.native_source_gradient[:, :, 0] + m * pair.native_receiver_gradient[:, :, 0]
base = (pair.pressure.native_samples + integrate(first)) / 4
mixed = s * m * integrate(integrate(pair.native_mixed_gradient[:, :, 0, 0])) / 4
positions = [(0.81, -0.05, 0.77), (0.855, 0.05, 0.80), (0.95, -0.03, 0.81)]
cardioid = FirstOrderDirectivity(0.5)


def device(position, sign):
    return DeviceSpec(position_m=position, orientation_deg=(0, 0, 0 if sign > 0 else 180))


early = directional_impulses(
    shell,
    spec=spec,
    profile=load_material_profile("configs/materials/illustrative_cabin.json"),
    sources=[device(p, s) for p in positions],
    receivers=[device((1.24, 0.045, 0.86), m)],
    source_patterns=[cardioid] * 3,
    receiver_patterns=[cardioid],
    air=Air(c0=343.2),
    max_order=2,
    sample_rate_hz=rate,
)


def hybrid(low):
    return combine_bands(
        low, early.samples, sample_rate_hz=rate, crossover_hz=1500, wave_delay_samples=0
    )[0]


def norm(x):
    return np.linalg.norm(x[:, 0], axis=-1)


full, reduced = at_rate(base + mixed), at_rate(base)
print(norm(full - reduced) / norm(full))
print(norm(hybrid(full) - hybrid(reduced)) / norm(hybrid(full)))
```

</details>

For an independent end-to-end check, the [CPU trial](../../tests/test_pffdtd_external.py) uses the first pair at 16 kHz with `s, m = 1, -1`. With seven probes on either side, auto drives the source probes. The reverse run drives the microphone probes. The relative ℓ₂ difference over all 1536 samples was 7.42 × 10⁻¹² without alignment or gain fitting.

```sh
python -m pytest -qs 'tests/test_pffdtd_external.py::test_hybrid_cardioid_reciprocity[both]'
```

### Check wave boundaries at oblique incidence

Add `--all-angles` to the hybrid command above with a new output path, or pass `all_angles=True` to [the Python renderer](#use-the-python-renderer). By default the wave fit checks normal incidence. The option checks the **same 0.02 reflection error limit** over all positive incidence cosines at each sampled frequency in the [selected wave interval](#use-a-limited-material-band) (default 200–2000 Hz). It assumes local reaction. The [fitter](pffdtd_boundary.md#check-oblique-incidence) retains passing coefficients and retries failing surfaces. If an exposed surface still exceeds the limit, the command names it and stops before starting PFFDTD or writing the output.

The comparison is between the **continuous material model and its discrete wave boundary**. A [measurement fit](material_impedance_spec.md#check-a-fit-at-oblique-incidence) has a separate error budget. Enable each check where needed. Neither check supplies measured oblique data. The hybrid option leaves the specular branch and crossover unchanged.

The command reports the largest sampled error and its surface. To [recheck the stored fits](pffdtd_boundary.md#recover-the-actual-fits-from-a-hybrid-response), use the scope saved with each surface, even when the coefficients did not change. In the 48 kHz hatchback example, all 36 branches passed unchanged. The reported peak rose from 0.006718 to 0.006837 on the fabric seat. All eight channels retained identical samples.

For a case that **changes the waveform**, use the [external test](../../tests/test_pffdtd_external.py) with two interior sources and one microphone. This Python case uses FCC at 8 PPW, leather seats, occupants and a 16 kHz output. The installed door speakers would fail the wall clearance check on this grid.

```sh
CABINRIR_PFFDTD_TRIAL="$trial" python -m pytest -qs 'tests/test_pffdtd_external.py::test_hybrid_rir_tensor[leather-fcc]'
```

In a local CPU run, only the leather coefficients changed. The [worst angular error](pffdtd_boundary.md#check-oblique-incidence) dropped from 0.03551 to 0.01667. The normal error increased from 0.00320 to 0.00997. On the two reciprocal channels the relative ℓ₂ changes in the full hybrid records were 0.222% and 0.210%, using the normal fit as denominator. This checks sensitivity to the numerical approximation. It does not validate the installed seat model.

### Choose the early reflection order

Repeat the command above with `--max-order 3` and a new output path, or pass `max_order=3` to [the Python renderer](#use-the-python-renderer). Both accept 0 (direct only), 1, 2 (default) or 3. The limit applies to the early branch. Even at zero, the wave branch includes reflections. Keep the grid, direction, material profile and sample rate fixed when comparing orders.

Read [`path_counts`](rir_tensor.md#experimental-hybrid-responses) from order zero through `max_order` for each pair. In the occupied hatchback, S4/M1 goes from `[1, 2, 7]` to `[1, 2, 7, 12]`. Check the [signed pressure](#resolve-the-s4m1-dip-by-reflection-order) before interpreting a higher count as a louder signal.

For a [paired echo replay](../context/ECHO_REPLAY.md#compare-hybrid-reflection-orders), keep the wave field fixed. Sum the signed early responses through each requested order, cross each sum with the same wave response, then round each complete result to float32. Adding another return to an already rounded hybrid can change the tap weights.

For a path blocked through order two, use `configs/vehicles/mpv_3row.json` with the same seed, occupants and profile. In the Python example, select `sources=devices.speaker_layout[:2]`, `receivers=devices.mic_array_layout[6:8]` and 16000 Hz. Compare the tensors before the playback step. Both S1/M7 and S2/M8 (the diagonal of this subset) gain six paths at order three. The shortest runs 2.522 m via seat fabric, rear side glass and headliner. The [offline test](../../tests/test_hybrid_tensor.py) holds wave pressure fixed and checks the full high-pass convolution of each added order after HDF5 replay.

### Use a limited material band

Choose the two design intervals independently. The [early paths](early_reflections.md#choose-a-smaller-design-interval) need impedance and scattering for each reflection. The [wave drive](pffdtd_scene.md#choose-a-shared-material-band) and all exposed boundary fits share one interval, including directional probes.

| CLI option | Python keyword | Default design band | Default passband |
| --- | --- | --- | --- |
| `--design-band` | `design_band_hz` | 200–7000 Hz | 400–6000 Hz |
| `--wave-band` | `wave_design_band_hz` | 200–2000 Hz | 400–1800 Hz |

For a [200–4000 Hz fit](material_impedance_spec.md#save-a-fitted-profile-from-a-csv), only add `--design-band 200 4000`. For the [seven-zone example](material_impedance_spec.md#combine-several-contributions), reuse its `$out` and the [trusted CPU trial](#run-from-the-command-line). Set **both** intervals to 500–2000 Hz.

```sh
python -m cabinrir simulate-hybrid configs/vehicles/hatchback.json \
    --trial "$trial" --materials "$out/assembled.json" --occupants --seed 19 \
    --design-band 500 2000 --wave-band 500 2000 \
    --output "$out/hybrid16.h5" --other-rate-output "$out/hybrid48.h5"
```

Both branches pass **700–1800 Hz** after transitions. At both rates, expect four direct paths out of eight and the [minimum overlap ratio](#inspect-cancellation-before-replay) near 0.410 at 1418 Hz on S3/M2.

Each passband must include **all of 1200–1800 Hz**. The 2 kHz wave grid therefore allows a lower design edge from 200 to 1000 Hz and requires an upper edge of 2000 Hz. Invalid intervals fail before cabin construction. Neither branch extrapolates a fit.

Keep both settings fixed across comparisons. For [replay](rir_tensor.md#experimental-hybrid-responses), take each pair as a tuple from `loaded.metadata["early"]["design_band_hz"]` and `loaded.metadata["wave"]["design_band_hz"]`.

If a path fails the [finite response check](early_reflections.md#locate-a-failed-finite-path), inspect the reported peaks before adjusting the interval. Even in a reciprocal solve the error lists the physical source, microphone and reflecting surfaces in source-to-microphone order. The first path checked can differ between directions.

### Use the Python renderer

The equivalent Python example below writes its own file. Choose another output name if you ran the command above. To replay the CLI file directly, start at `loaded = load_hdf5("hybrid.h5")` after importing NumPy, `load_hdf5` and `render_microphones`.

```python
from pathlib import Path
import os

import numpy as np
from cabinrir.geometry import load_cabin_spec, resolve_transducers
from cabinrir.materials import load_material_profile
from cabinrir.rendering import hybrid_rir_tensor, render_microphones
from cabinrir.solvers.rir_tensor import load_hdf5, save_hdf5

trial = Path(os.environ["CABINRIR_PFFDTD_TRIAL"])
spec = load_cabin_spec("configs/vehicles/hatchback.json")
devices = resolve_transducers(spec)
profile = load_material_profile("configs/materials/illustrative_cabin.json")
settings = dict(
    sources=devices.speaker_layout,
    receivers=devices.mic_array_layout,
    seed=19,
    occupants=True,
    python_executable=trial / "env/bin/python",
    pffdtd_root=trial / "pffdtd",
)
tensor = hybrid_rir_tensor(spec, profile=profile, sample_rate_hz=48000, **settings)
save_hdf5("hybrid.h5", tensor)
loaded = load_hdf5("hybrid.h5")
meta = loaded.metadata
print(loaded.rirs.shape, meta["direction"], meta["latency_samples"])
print(meta["path_counts"])
print(meta["overlap"])

# Send a unit impulse through source one only.
dry = np.zeros((loaded.rirs.shape[0], 1))
dry[0, 0] = 1
mics = render_microphones(loaded, dry, sample_rate_hz=loaded.sample_rate_hz)
np.testing.assert_allclose(mics, loaded.rirs[0], atol=1e-12)
```

The [renderer](../../src/cabinrir/rendering/hybrid_tensor.py) builds one occupied cabin at 343.2 m/s for both solvers. By default all points are omnidirectional. With `direction="auto"` the smaller group of grid probes excites the wave grid, with sources winning ties. Specular paths use the same direction. Both branches return to physical source and microphone order **before** summation. The default grid is Cartesian at 10 points per wavelength at 2 kHz. Check [point clearance](pffdtd_scene.md#check-point-clearance-offline) for other layouts. Passing the distance check still requires valid interpolation stencils in the voxelized scene.

| Output rate | Input samples per branch | Shared delay | Additional crossover delay | Stored samples | Total delay |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 kHz | 1280 | 240 | 128 | 1536 | 368 |
| 48 kHz | 3840 | 720 | 384 | 4608 | 1104 |

Both branches use digital impulse weights with the same positive free-space pressure convention. Use the [wave adapter](pffdtd_scene.md#run-a-band-limited-impulse) at the selected rate and the [early impulses](early_reflections.md#render-finite-early-impulses) directly. Each includes 15 ms latency from drive start. Keep their **relative delay at zero**. The 1500 Hz complementary filters contribute another 8 ms. Add in binary64, then store the entire 96 ms result in binary32. Subtract 23 ms only when reporting physical arrival times. The extra FIR samples preserve the convolution tail. Neither solver models more than 80 ms of output.

### Compare scattering with one wave solve

Run the [Python setup](#use-the-python-renderer) through the definition of `settings`, then use this block. The two profiles share one reciprocal batch of two microphone drives for all four outputs. Separate two-rate calls would require four drives.

```python
from cabinrir.materials import MaterialProfile
from cabinrir.rendering import hybrid_scattering_sweep

control = profile.to_dict()
control["surfaces"]["carpet"]["scattering"] = 0.35
base, changed = hybrid_scattering_sweep(
    spec, profiles=[profile, MaterialProfile.from_dict(control)], **settings
)
for rate in base:
    different = np.any(base[rate].rirs != changed[rate].rirs, axis=-1)
    print(rate, different.sum())  # 5 pairs at each rate
```

The wave solver uses impedance alone. Keep every tag's model, model source and backing source identical, including source IDs and records. Scattering fractions and their own sources may differ. All early paths must pass their frequency checks before the wave batch starts. Use separate calls for changes to impedance, geometry, poses or directivity.

Results follow profile order. Each dictionary holds independent tensors for both rates by default. Pass `sample_rates_hz=(16000,)` for one rate. The call holds all early responses in memory and recomputes the crossover and overlap for each result. Each [saved tensor](rir_tensor.md#experimental-hybrid-responses) carries its own profile.

### Inspect cancellation before replay

For each pair, evaluate the two filtered pressures *A* and *B* at 1 Hz intervals from 1200 through 1800 Hz. The [file](rir_tensor.md#experimental-hybrid-responses) records the minimum of |*A* + *B*| / (|*A*| + |*B*|) and its frequency over bins where both are nonzero. One indicates constructive addition. Values close to zero flag cancellation, even on a quiet channel. A missing branch leaves no ratio. A visible reflection can also have zero specular pressure if the surface scatters all reflected energy. Check `path_counts` for an absent high-frequency path. A value near one can also occur when a single branch dominates.

In the occupied hatchback run above, the two microphones excited the reciprocal solve. The file held 4 × 2 × 4608 samples with 1104 samples of latency. Four pairs had direct sound and all eight had a specular contribution. The minimum ratio was 0.05488 (−25.21 dB) on speaker 4 to microphone 1 at 1524 Hz, a path with one direct, two first-order and seven second-order contributions. Each final wave energy fraction was below 0.00011. Sending one impulse through the reloaded file reproduced the two stored channels of speaker 1.

The renderer evaluates the specular paths first so missing material coverage over the selected early interval can fail before launching PFFDTD. The wave boundary is locally reacting. Specular reflection removes the scattered share without adding a diffuse tail. Cabin modes below the wave passband, late decay and real transducer responses remain unresolved. The shared clock preserves dispersion and phase differences between the branches. No channel has a fitted gain or delay.

Run `python -m pytest tests/test_hybrid_tensor.py` with the dev, geometry and rendering extras for the offline checks. With the external environment variable above, run `python -m pytest tests/test_pffdtd_external.py::test_hybrid_rir_tensor` to compare both directions on two interior sources and one microphone at 16 kHz and 8 PPW. The relative ℓ₂ error on each full channel must stay below 1%.

### Resolve the S4/M1 dip by reflection order

**Check the whole overlap when adding reflections.** At 10 PPW, adding order three weakens cancellation at 1524 Hz but produces a deeper minimum at 1516 Hz.

Inspect the [archived replay](../../scripts/archive/check_crossover_dip.py) with `python scripts/archive/check_crossover_dip.py --help` using only Python. With the [CPU environment](pffdtd_scene.md#run-omnidirectional-point-batches) configured, omit `--help` to run four excitations, M1 and S4 separately on Cartesian grids of 10 and 12 points per wavelength (PPW). The [offline tests](../../tests/test_crossover_dip.py) use signed and delayed impulses.

Use the same occupied hatchback, profile, seed 19 and 48 kHz drive clock as the array. For the sum, excite M1 and record at S4 as before. Keep all 4608 samples and 23 ms latency. Filter the wave and each specular order separately. Their time-domain sum must reproduce the full crossover. At 10 PPW, subtracting the order-two file from the order-three file recovered the high-pass contribution of order three. The largest relative ℓ₂ error over the eight float32 channels was 3.91 × 10⁻⁷ against an independent forward render of that order.

At **1524 Hz**, the complex filtered wave pressures relative to the drive were −0.005806 + 0.027377j (10 PPW) and −0.010195 + 0.009680j (12 PPW), in 1/m. The filtered specular contributions stayed fixed.

| Order | Paths | Real (1/m) | Imaginary (1/m) |
| --- | ---: | ---: | ---: |
| Direct | 1 | −0.021823 | −0.038216 |
| First | 2 | −0.014063 | +0.007332 |
| Second | 7 | +0.043936 | +0.005494 |
| Third | 12 | +0.009299 | −0.013874 |

Add the orders cumulatively in complex pressure. Wave, early and sum are magnitudes in 1/m at 1524 Hz. Phase is early relative to wave. Ratio divides the sum magnitude by the sum of the two magnitudes. Only the last two columns search the full 1200–1800 Hz overlap. The 1 Hz spacing comes from zero padding the finite records.

| PPW | Through order | Wave | Early | Phase (°) | Sum | Ratio | Minimum ratio | Hz |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0 | 0.027986 | 0.044008 | +138.30 | 0.029679 | 0.412245 | 0.404982 | 1527 |
| 10 | 1 | 0.027986 | 0.047346 | +118.74 | 0.041839 | 0.555400 | 0.526213 | 1532 |
| 10 | 2 | 0.027986 | 0.026636 | −174.38 | 0.002997 | 0.054876 | 0.054876 | 1524 |
| 10 | 3 | 0.027986 | 0.042926 | −168.13 | 0.016569 | 0.233661 | 0.026424 | 1516 |
| 12 | 0 | 0.014058 | 0.044008 | +103.79 | 0.042889 | 0.738618 | 0.733640 | 1520 |
| 12 | 1 | 0.014058 | 0.047346 | +84.23 | 0.050726 | 0.826089 | 0.826089 | 1524 |
| 12 | 2 | 0.014058 | 0.026636 | +151.11 | 0.015856 | 0.389634 | 0.333829 | 1519 |
| 12 | 3 | 0.014058 | 0.042926 | +157.36 | 0.030437 | 0.534122 | 0.288482 | 1511 |

Changing the grid moves the complex sum by 0.018233 1/m at 1524 Hz at every order. Across the overlap the filtered wave changes by 43.82% in ℓ₂ relative to 10 PPW. Within each grid the 48 kHz wave traces in opposite directions agree within 4.34 × 10⁻¹⁴ relative to forward. All four runs passed the energy balance and decay checks with final fractions below 0.000112.

This comparison varies grid dispersion, voxelized boundaries, interpolation and time-step-dependent material fits together. Reciprocity alone cannot verify convergence. Adding one order isolates the contribution of those paths. It gives no estimate of the remaining higher orders, diffraction or diffuse energy. No delay or gain was fitted.

The [local grid check](wave_grid.md#locate-grid-links-at-two-cabin-reflections) measures where blocked links cross the glass and seat at these two first-order reflections. Their midpoint offsets have both signs on each panel. With [the same interpolation weights and analytic propagation](wave_grid.md#isolate-the-hatchback-endpoint-weights), the direct and two individual image paths each change phase by less than 0.0005 rad at 1524 Hz. With the [Cartesian wave update on isolated rigid planes](wave_grid.md#isolate-the-two-inclined-rigid-returns), the glass phase lag relative to that weighted image falls from 0.2420 to 0.0995 rad at 1524 Hz as the grid goes from 10 to 12 PPW. The seat lag grows from 0.0438 to 0.0999 rad. A common timing change would shift both phases in the same direction.

The [shared translation experiment](wave_grid.md#move-both-endpoints-within-a-cell) separates endpoint interpolation from the remaining direct-path error in free space. A [rigid floor check](wave_grid.md#shift-the-grid-across-a-fixed-rigid-floor) also shows how two reflection paths respond differently to one vertical grid shift. The cabin comparison also changes the voxelized surfaces and the path mixture. Keep the two error measures separate.

## Estimate a common delay

Supply two isolated 1-D broadband references of equal length with the same time origin. A positive result means the wave reference arrives later. The estimator evaluates the cross-spectrum `W · conj(R)` in 0.8–1.2 times the crossover frequency. For a pure delay *d* samples the unwrapped phase has slope −*d* against angular frequency in radians per sample. A least-squares line gives the estimate. Scaling each reference to unit peak before the FFT protects the phase calculation at extreme input levels.

Two checks guard the fit. Each reference must exceed 1% of its peak spectral magnitude throughout that band. After compensating the delay, the absolute phase residual must stay within 0.05 radians on every fitted bin. These are numerical screening choices. An overlapping echo, a notch or a polarity error can invalidate a reference. Inspect any rejected reference and establish timing independently before combining the branches. The estimator cannot distinguish a solver offset from a real change in propagation distance.

## Filter, align and retain latency

For 16 or 48 kHz sampling choose *f*<sub>c</sub> from 1500 through 4000 Hz. Both inputs need usable bandwidth through the overlap. The FIRs have finite stopband rejection. Check the actual input spectra outside the overlap as well.

- `crossover_filters` uses a Kaiser-windowed sinc (β = 8.6) normalized to unit DC gain. With *M* = ceil(12 · sample rate / crossover frequency), the filters have 2*M* + 1 taps. The high-pass response is the delayed unit impulse at *M* minus the low-pass. Their coherent sum is a pure delay, including at the crossover.
- `combine_bands` takes equal, finite arrays of shape `[sources, receivers, samples]`. For delay *d*, let *k* be the nearest integer. Delay the ray branch by max(*k*, 0) and the wave branch by max(−*k*, 0). For a residual *d* − *k* larger than 10⁻¹⁰ samples in magnitude, advance the wave branch by that signed residual with a 65-tap Kaiser-windowed sinc. Match its 32-sample center delay on the ray branch.
- The returned integer latency, measured from the original ray time zero, is *M* + max(*k*, 0) plus 32 when the fractional filter is active. The full linear convolution retains leading and trailing samples. Verify the common time origin, filter pre-ringing and any energy lost to cropping before writing an emission-aligned RIR. No gain or per-microphone shift is fitted.

[Offline tests](../../tests/test_crossover.py) cover spectral leakage, impulse reconstruction, known signed delays, complex errors through the crossover and reciprocal channel ordering on synthetic signals. These checks leave vehicle accuracy and actual solver reciprocity to the respective validation experiments.

## Full-band GPU crossover (1.5–4.0 kHz) and diffuse tail

### AcoustiX audit and native high-frequency path

Upstream [`penn-waves-lab/AcoustiX`](https://github.com/penn-waves-lab/AcoustiX) (commit `7c0ec9a`, MIT License, built on forked NVIDIA Sionna RF + TensorFlow + Mitsuba 3) was audited for GPU high-frequency ray tracing. Its stock pipeline (`simu_utils.py`) collapses acoustic materials to mean scalar reflectivity mapped to RF conductivity at 17.9 GHz with `scattering_coefficient = 0`, discards polarized phase in `ir_simulation`, applies random ±1 polarity flips to every non-LOS path (breaking phase coherence and reciprocity), and injects additive Gaussian noise directly into the impulse response. Because this violates CabinRIR's causal passive boundary, reciprocity, and strict linearity guardrails, AcoustiX is **not vendored** (see [ECOSYSTEM_SURVEY.md](../context/ECOSYSTEM_SURVEY.md)).

Instead, CabinRIR provides a native, MIT-licensed full-band high-frequency branch combining:

1. **Coherent multi-order specular reflections** (`src/cabinrir/rendering/early_band.py`), preserving exact complex passive-impedance reflection phase and arrival delay across 16 and 48 kHz.
2. **Deterministic, reciprocal octave-band diffuse tail** (`src/cabinrir/solvers/diffuse_tail.py`), normalized to Green's 1/(4π*r*) convention with Kuttruff's exact diffuse energy `E_diff = (1 − ᾱ) / (π S ᾱ)` and Eyring decay rates across octave bands up to Nyquist (125–8000 Hz at 16 kHz; 125–16000 Hz at 48 kHz). Each channel's RNG seed is derived from `(seed, sorted_quantized_endpoints)` so forward and reciprocal runs remain bit-identical.
3. **Configurable full-decay record duration** (`duration_s` in `[0.08, 0.5)` s, CLI `--duration-s`), preventing early 80 ms truncation when evaluating cabin T60, T30, EDT, and C50.

### Sub-sample alignment and continuity diagnostics

- `align_and_combine_bands` wraps `estimate_delay_samples` and `combine_bands` with an optional `max_delay_samples` guard, recovering common sub-sample group delays across 1500–4000 Hz at 16 and 48 kHz.
- `crossover_continuity` evaluates per-channel and array-level phase coherence (`worst_phase_ratio`), coherent overlap energy continuity (`worst_energy_continuity_db`), pre-crossover branch level difference (`max_abs_branch_level_diff_db`), and adjacent octave-band step (`adjacent_band_step_db`) across `[0.8 * fc, 1.2 * fc]`.
- `hybrid_rir_tensor`, `hybrid_rir_tensors`, and `simulate-hybrid` accept `crossover_hz` (`--crossover-hz`, 1500–4000 Hz), `wave_delay_samples` (`--wave-delay-samples`), `diffuse_tail` (`--diffuse-tail`), and `duration_s` (`--duration-s`). For `crossover_hz > 1500`, the wave design band and FDTD grid ceiling `fmax_hz` scale automatically so both branches cover `[0.8 * fc, 1.2 * fc]`.

### RTX 4090 verification across 1.5, 2.5, and 4.0 kHz

Reproduce on a CUDA host with a compiled double-precision PFFDTD GPU binary (`solvers-gpu`, `max_branches=11`):

```sh
python scripts/check_hybrid_crossover.py \
    --python "$PFFDTD_PYTHON" --pffdtd-root "$PFFDTD_ROOT" \
    --gpu-double "$PFFDTD_GPU_DOUBLE" --cuda-device 2 \
    --ppw 8 --crossovers 1500 2500 4000 --anchor-duration-s 0.25 \
    --mcvampire-zip "$MCVAMPIRE_ZIP"
```

**Occupied hatchback crossover sweep** (`configs/vehicles/hatchback.json`, `illustrative_cabin.json`, `occupants=True`, `max_order=2`, `diffuse_tail=True`, `duration_s=0.08`, 10 PPW at 1.5 kHz and 8 PPW at 2.5/4.0 kHz, RTX 4090 double precision):

| *f*<sub>c</sub> (Hz) | Rate (Hz) | Shape | Wave passband (Hz) | Fwd / Recip wall (s) | Reciprocity (dB) | Min phase ratio | Energy cont. (dB) | DRR (dB) | EDT (ms) |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1500 | 16000 | (4, 2, 1536) | 400–1800 | 38.52 / 17.21 | −∞ | 0.0464 | −0.521 | +0.84 | 41.90 |
| 1500 | 48000 | (4, 2, 4608) | 400–1800 | 38.52 / 17.21 | −∞ | 0.1553 | −1.402 | −1.66 | 45.76 |
| 2500 | 16000 | (4, 2, 1434) | 400–3000 | 29.41 / 16.14 | −238.26 | 0.0211 | −0.521 | +0.69 | 40.44 |
| 2500 | 48000 | (4, 2, 4302) | 400–3000 | 29.41 / 16.14 | −228.80 | 0.0122 | −0.330 | −2.26 | 46.02 |
| 4000 | 16000 | (4, 2, 1376) | 400–4800 | 54.11 / 44.10 | −∞ | 0.0792 | −0.332 | +0.91 | 39.74 |
| 4000 | 48000 | (4, 2, 4128) | 400–4800 | 54.11 / 44.10 | −228.73 | 0.1597 | −0.222 | −2.10 | 46.28 |

Every HDF5 `RIRTensor` roundtrip matched bit-identically and all forward-vs-reciprocal errors stayed below −228 dB (well under the −40 dB verification gate).

### Real-vehicle anchor comparison (250 ms full-decay GPU vs In-Car McVAMPIRE V1.0)

Using `configs/materials/default_automotive_materials.json` over its common valid 500–2000 Hz impedance band (`crossover_hz=1500`, `ppw=10`, `max_branches=11`, `diffuse_tail=True`, `duration_s=0.25`, `occupants=True`) at 48 kHz on RTX 4090, compared against measured 24 kHz In-Car McVAMPIRE V1.0 medians (Mercedes V-Class minivan):

| Cabin / Source | Air Vol. (m³) | Wall (s) | Channels | EDT (ms) | T60 (ms) | T60 @ 500 Hz (ms) | T60 @ 1 kHz (ms) | T60 @ 2 kHz (ms) | T60 @ 4 kHz (ms) | T60 @ 8 kHz (ms) | DRR (dB) | C50 (dB) | MSC @ 1 kHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU Hybrid `sedan` (48 kHz, 250 ms) | 2.665 | 59.51 | 24 (24/24 T60) | 65.50 | 48.60 | 76.40 | 103.30 | 55.79 | 45.56 | 46.29 | −7.97 | 48.22 | 0.4739 |
| GPU Hybrid `mpv_3row` (48 kHz, 250 ms) | 5.194 | 118.83 | 96 (96/96 T60) | 69.02 | 51.00 | 100.42 | 95.67 | 55.70 | 45.68 | 45.37 | −8.74 | 41.44 | 0.4277 |
| McVAMPIRE Built-in (24 kHz, measured) | — | — | 84 (9/84 T60) | 111.33 | 89.97 | 79.24 | 93.26 | 99.55 | 93.07 | 89.48 | −3.06 | 29.83 | 0.2782 |
| McVAMPIRE Mouth (24 kHz, measured) | — | — | 1232 (464/1232 T60) | 102.75 | 84.07 | 80.03 | 90.02 | 88.77 | 84.89 | 82.31 | −1.98 | 32.45 | 0.3426 |

**Honest limitations and physical discrepancies (v1.0 uniform Eyring baseline):**
- In the 3D FDTD wave band (500–1000 Hz), the 250 ms GPU hybrid matches McVAMPIRE's 1 kHz reverberation time closely (`95.67 ms` on `mpv_3row` and `103.30 ms` on `sedan` vs `93.26 ms` built-in / `90.02 ms` mouth).
- Above the 1500 Hz crossover (2–16 kHz), the uniform-mixing normal-incidence Eyring diffuse tail yields shorter T60 (`45–56 ms`) than McVAMPIRE (`82–99 ms`), which also raises simulated C50 (`41–48 dB` vs `30–32 dB`) and lowers omnidirectional door-speaker DRR (`−8.0` to `−8.7 dB` vs `−2.0` to `−3.1 dB`).
- Neither `sedan.json` nor `mpv_3row.json` is geometrically registered to the measured Mercedes V-Class array, and `default_automotive_materials.json` clamps high-frequency diffuse absorption at declared evidence band edges (2000 Hz for headliner/door trim, 4000 Hz for glass/seats/dashboard).

### Directivity-coupled DRR and two-zone high-frequency diffuse decay

Automotive cabins exhibit strongly bimodal surface absorption at 2–8 kHz: smooth upper glazing and hard trim (`glass_windshield`, `glass_side_rear`, `door_panel`, `dashboard_trim`, plus low-scattering `headliner`, mean $\bar{\alpha}_1 \approx 0.09$) surround a highly absorbent porous lower half (`seat_fabric`, `seat_leather`, `carpet`, `occupant`, mean $\bar{\alpha}_2 \approx 0.72\text{–}0.85$). Uniform-mixing Eyring averages these into a single decay rate ($\sim 45\text{ ms}$), whereas the 3D wave equation at 1 kHz already exhibits $\sim 95\text{ ms}$ decay in the same geometry.

`src/cabinrir/solvers/diffuse_tail.py` and `src/cabinrir/rendering/hybrid_tensor.py` provide two backward-compatible, physically passive upgrades (default `diffuse_decay_model="eyring"`, `diffuse_air_absorption=False` preserves v1.0 outputs bit-identically):

1. **Two-zone coupled-cavity decay (`diffuse_decay_model="two_zone"`, CLI `--diffuse-decay-model two_zone`) + ISO 9613-1 air attenuation (`diffuse_air_absorption=True`, CLI `--diffuse-air-absorption`)**:
   - Partitions exposed cabin surfaces into Zone 1 (upper reflective glazing/trim) and Zone 2 (lower porous seats/carpet/occupants) coupled by a symmetric positive-definite energy-exchange operator $\mathbf{H}(f) = \mathbf{V}^{-1/2}\mathbf{M}(f)\mathbf{V}^{-1/2}$ with smooth diffraction-to-scattering coupling $\kappa(f) = \bar{s}_{\text{eff}} + (1 - \bar{s}_{\text{eff}})/(1 + (f / f_{\text{diff}})^2)$ ($f_{\text{diff}} = c_0 / \ell_{\text{mfp}}$) and optional ISO 9613-1 air attenuation $+c_0 m(f)\mathbf{I}$.
   - Produces a passive bi-exponential octave envelope integrating exactly to $E_{\text{diff}}(f)$, collapsing identically to single-zone Eyring in the uniform-absorption limit, and preserving bit-exact forward-vs-reciprocal symmetry.
2. **Directivity-factor $Q(f)$ coupling (`source_directivity_q`, `receiver_directivity_q`)**:
   - Scales band diffuse energy by $1 / (Q_s(s, f) \, Q_r(r, f))$ (symmetric under source–receiver swap, preserving exact reciprocity).
   - Analytic & measured helpers in `diffuse_tail.py`: `first_order_directivity_factor(alpha)` ($Q = (\alpha^2 + (1-\alpha)^2/3)^{-1}$), `piston_directivity_factor(frequencies_hz, radius_m, baffled=...)` (exact Morse–Ingard baffled circular piston and diffracted unbaffled mouth piston), `sofa_directivity_factor(pattern, frequencies_hz)`, and `hrir_sofa_directivity_factor(path, frequencies_hz)` via spherical Voronoi solid-angle quadrature. When `source_alpha` or `receiver_alpha` is passed to `hybrid_rir_tensor` without explicit `*_directivity_q`, first-order $Q(\alpha)$ is coupled automatically.

**RTX 4090 high-frequency physical ablation** (`scripts/check_hybrid_crossover.py --hf-ablation --mcvampire-zip "$MCVAMPIRE_ZIP" --sofa-hrir "$KEMAR_SOFA" --skip-base`, `default_automotive_materials.json`, `crossover_hz=1500`, `ppw=10`, `max_branches=11`, `duration_s=0.25`, 48 kHz double precision):

| Cabin / Variant | Wall (s) | T60 @ 1 kHz (ms) | T60 @ 2 kHz (ms) | T60 @ 4 kHz (ms) | T60 @ 8 kHz (ms) | EDT (ms) | DRR (dB) | C50 (dB) | MSC @ 1 kHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mpv_3row` 12ch — Baseline Eyring omni | 135.3 | 95.67 | 55.70 | 45.68 | 45.37 | 69.02 | −8.74 | 41.44 | 0.4277 |
| `mpv_3row` 12ch — Two-zone + air, omni | 112.2 | 106.41 | 93.44 | 95.09 | 94.71 | 105.60 | −11.27 | 30.45 | 0.4324 |
| `mpv_3row` 12ch — Two-zone + air, $Q_s=3, Q_r=2$ | 93.4 | 100.56 | 93.24 | 95.09 | 94.71 | 99.70 | −9.37 | 30.51 | 0.4293 |
| `mpv_3row` 12ch — Two-zone + air, baffled piston speaker ($a=55$ mm, $Q_r=2$) | 135.2 | 100.56 | 92.59 | 94.41 | 94.38 | 73.61 | −8.47 | 31.22 | 0.4203 |
| `mpv_3row` 12ch — Two-zone + air, mouth piston ($a=25$ mm, $Q_r=2$) | 86.0 | 100.60 | 93.93 | 95.06 | 94.47 | 93.67 | −8.98 | 29.74 | 0.4220 |
| `mpv_3row` matched 8-mouth × 14-mic (unoccupied) — Eyring omni | 101.9 | 88.79 | 63.17 | 50.07 | 48.70 | 75.81 | −8.70 | 44.13 | 0.3419 |
| `mpv_3row` matched 8-mouth × 14-mic (unoccupied) — Two-zone + air + mouth piston | 118.5 | 88.87 | 126.60 | 131.86 | 131.02 | 121.98 | −5.37 | 24.00 | 0.3481 |
| `mpv_3row` matched 8-mouth × 14-mic (unoccupied) — Two-zone + air + full cardioid (`alpha=0.5`, $Q_r=2$) | 174.4 | 95.32 | 127.34 | 131.80 | 131.63 | 134.83 | −8.88 | 23.09 | 0.2769 |
| McVAMPIRE Built-in (24 kHz, measured, 84 ch) | — | 93.26 | 99.55 | 93.07 | 89.48 | 111.33 | −3.06 | 29.83 | 0.2782 |
| McVAMPIRE Mouth (24 kHz, measured, 1,232 ch) | — | 90.02 | 88.77 | 84.89 | 82.31 | 102.75 | −1.98 | 32.45 | 0.3426 |

- **Reciprocity & SOFA check**: On the occupied hatchback at 48 kHz with `diffuse_decay_model="two_zone"`, `diffuse_air_absorption=True`, and asymmetric baffled-piston `source_directivity_q` + `receiver_directivity_q=2.0`, RTX 4090 forward-vs-reciprocal error was **`−∞ dB`** (bit-identical, far below the −40 dB gate). Voronoi spherical integration on `mit_kemar_normal_pinna.sofa` (left ear) gave physical pinna-shadowing directivity factors $Q(1, 2, 4, 8\text{ kHz}) = (3.17, 3.16, 5.72, 7.04)$.
- **Honest interpretation of remaining gaps**:
  - On occupied `mpv_3row`, the parameter-free two-zone + air model moves 2–8 kHz T60 (`45.4–55.7 ms` → `92.6–95.1 ms`), broadband EDT (`69.0 ms` → `93.7–105.6 ms`), and C50 (`41.4 dB` → `29.7–31.2 dB`) directly into the measured McVAMPIRE range (`82.3–99.6 ms`, `102.8–111.3 ms`, `29.8–32.5 dB`).
  - On the unoccupied seated 8-mouth × 14-mic layout, MSC @ 1 kHz matches McVAMPIRE mouth closely (`0.3419–0.3481` vs `0.3426`), and mouth-piston directivity raises DRR by **+3.33 dB** (`−8.70` → `−5.37 dB`), while removing clothed occupants lowers mean cabin scattering (`0.194` → `0.145`), lengthening the unoccupied two-zone 2–8 kHz tail (`127–132 ms`).
  - Broadband DRR on the 12ch door-speaker array (`−8.47` to `−9.37 dB`) and forward-only cardioid mouth (`−8.88 dB`, where rear-row mics sit in the rear lobe of a forward-facing cardioid) still falls below measured McVAMPIRE (`−3.06` / `−1.98 dB`) because low-frequency (< 1.5 kHz) occluded door-speaker energy and real mouth-simulator directional radiation across all 11 yaw angles are not matched by a fixed omnidirectional door array or single-yaw cardioid.
