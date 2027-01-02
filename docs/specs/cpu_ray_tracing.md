# CPU ray tracing on a closed cabin mesh

The [adapter](../../src/cabinrir/solvers/pra_adapter.py) runs a **forward**
simulation from point sources to omnidirectional receivers. Sources are
omnidirectional by default and can use [first-order](#rotate-a-ray-source) or
[SOFA](#trace-a-sofa-source) patterns.
It returns an [RIRTensor](rir_tensor.md) ordered by source, receiver and sample.
This is a geometric acoustics baseline. It models direct sound, reflections
and scattering. It omits diffraction, low-frequency cabin modes and the wave-solver crossover.

## Run a synthetic example

Install with `python -m pip install ".[dev,solvers-cpu]"` and run
`python -m pytest tests/test_pra_adapter.py`. The extra includes NumPy,
Trimesh, h5py and [pyroomacoustics](https://github.com/LCAV/pyroomacoustics).
Version 0.11.1 handles microphones with no visible image source, including
an occluded receiver sharing a room with a visible one. Earlier versions
can fail on this case.

This box uses uniform illustrative energy coefficients. The example requires
no CAD software, external dataset or GPU.

```python
import trimesh

from cabinrir.solvers.pra_adapter import simulate_rir

box = trimesh.creation.box(extents=[2.0, 1.5, 1.2])
box.apply_translation([1.0, 0.0, 0.6])
result = simulate_rir(
    vertices=box.vertices,
    faces=box.faces[:, ::-1],  # Trimesh creates outward faces. CabinRIR expects inward.
    tags=["door_panel"] * len(box.faces),
    materials={"door_panel": {"absorption": [0.3] * 7, "scattering": 0.2}},
    source_positions=[[0.5, -0.25, 0.6]],
    receiver_positions=[[1.5, -0.25, 0.8], [1.5, 0.25, 0.8]],
    seed=37,
)
print(result.rirs.shape)  # (1, 2, 1920)
```

For a generated `CabinShell`, pass `cabin.mesh.vertices`, `cabin.mesh.faces`
and `cabin.tags` directly. These faces already point into the air.

## Trace the configured array

Run all speakers and microphones in a [vehicle preset](../../configs/vehicles) with the [synthetic JCA control](../../configs/materials/synthetic_jca.json). From the repository root, choose a new output path and run

```sh
python -m pip install -e ".[geometry,solvers-cpu]"
python -m cabinrir simulate-rays configs/vehicles/hatchback.json \
    --materials configs/materials/synthetic_jca.json --occupants --seed 19 --output rays.h5
```

The occupied hatchback gives 4 × 2 × 1920 samples at 16 kHz. Add `--sample-rate 48000` for 5760 samples per path. Seats are always present. Omit `--occupants` to leave them unoccupied. Append [device microphones](rendering.md#add-device-microphones-to-the-installed-array) with `--device-mic`. The command traces forward with [Green's function gain](#compare-direct-gains-across-solvers) and stores the mesh, configuration, material inputs and ray settings in [HDF5](rir_tensor.md#cpu-ray-scattering).

The array command defaults to `--n-rays 8192 --receiver-radius-m 0.03`. The coupe's overhead microphones have about 0.035 m clearance at seed 19. The Python adapter's 0.08 m default would cross a surface there. Smaller collection spheres generally need more rays. Vary the seed and ray count before interpreting the [stochastic tail](#timing-and-reproducibility). In the [hatchback check](https://github.com/KasenDing/CabinRIR/issues/444), energy from 25 to 120 ms varied by up to 3.82 dB across four seeds with 8192 rays per speaker.

The control uses one synthetic foam at 80 mm on seats, 15 mm on the roof, 10 mm on the floor and 25 mm on occupants. Leather adds a 0.5 kg/m² limp sheet. Glass and hard trim use fixed resistances. All tags scatter 0.2. The 125–16000 Hz interval covers the native octave centers by design. These assumptions have no installed-vehicle validation. Reflections use energy at normal incidence and omit phase and low-frequency modes. The [minivan comparison](../context/EARLY_WINDOWS.md#do-cpu-rays-close-the-energy-gap) uses this profile to check early energy at measured microphone positions across ray seeds and receiver radii.

### Rotate a ray source

To give each speaker a cardioid, repeat the command above with `--source-alpha 0.5` and a new output path. The hatchback speakers face inward along +Y on the left and −Y on the right. To turn a speaker, change its [explicit pose](parametric_cabin_spec.md#resolve-channel-counts) and rerun the trace.

For individual sources, pass two additional keywords to `simulate_rir`. For example, `source_orientations_deg=[(0, 0, 90), (0, 0, -90)]` and `source_alpha=[0.5, None]` give a cardioid facing +Y and an omnidirectional source. Supply one roll, pitch, yaw triple per source whenever you pass weights. Positive pitch turns local +X downward. Roll leaves this axis fixed.

The [first-order gain](early_reflections.md#rotate-ideal-early-patterns) is `g = alpha + (1 - alpha) cos(θ)`, measured from local +X. Direct pressure uses signed *g*. A dipole (0) reverses polarity to the rear. A cardioid (0.5) has a rear null. Omnidirectional sources (1 or `None`) keep unit gain.

Each [launched ray](https://github.com/LCAV/pyroomacoustics/blob/v0.11.1/pyroomacoustics/directivities/analytic.py#L233-L244) carries *g²* times its omnidirectional energy in every scattering pass. This keeps on-axis gain fixed. The spherical mean of *g²* is `alpha² + (1 - alpha)² / 3`, so a cardioid emits one third of the omnidirectional power at the same drive. The stochastic tail loses individual reflection phases.

**A microphone in the rear null can still receive reflections.** In the [box test](../../tests/test_pra_adapter.py), making only the wall in front of the cardioid reflective restores energy behind it at both sample rates. Scaling a finished response by the direct gain would silence that return.

### Trace a SOFA source

For [front-pole measurements](rendering.md#front-pole-loudspeaker-measurements), add `--source-ring-axis INDEX x` when interpolating. Check the grid density against withheld directions before trusting high-frequency ray energy.

On Python 3.12, use the [example writer](../../scripts/make_example_patterns.py) to generate a synthetic source on 62 bearings. Skip the writer and `sofar` for your own [FreeFieldDirectivityTF file](rendering.md#use-sofa-directivity-on-a-visible-path).

```sh
python -m pip install -e ".[geometry,solvers-cpu]" sofar==1.3.1
d=$(mktemp -d)
python scripts/make_example_patterns.py "$d/patterns" --ray-source
python -m cabinrir simulate-rays configs/vehicles/hatchback.json \
    --materials configs/materials/synthetic_jca.json --occupants --seed 19 \
    --source-sofa 0 "$d/patterns/source.sofa" --sofa-max-angle-deg 45 \
    --output "$d/rays.h5"
```

Repeat `--source-sofa INDEX FILE` for other zero-based speakers. The CLI's `--source-alpha` applies to every speaker and conflicts with a file. In Python, pass one path or `None` per source in `source_sofa`, a pose per source in `source_orientations_deg` and optionally `source_alpha` with `None` at file indices.

Each launch needs all [native octave centers](#inputs-and-conventions). Each visible direct path needs every integer Hz from 200 through 7000. Frequencies must match exactly. Directions default to exact lookup. The example permits [ring interpolation](rendering.md#interpolate-between-measured-bearings) up to 45° for this synthetic grid. Use `--source-phase-center INDEX DX DY DZ C0` only with a [known local offset](rendering.md#align-a-known-phase-center) and angular limit. Check coverage again when changing the pose or ray count.

**Timing changes for the entire array.** Direct pressure retains phase and uses the [early drive filter](early_reflections.md#render-finite-early-impulses). Reflections use squared pressure ratios at launch, then the same filter on the stochastic response. All channels retain 15 ms of latency (240 or 720 samples) and a 400–6000 Hz passband. The capture includes this delay. The default capture lasts 120 ms. Keep the [file digests and timing](rir_tensor.md#cpu-ray-scattering) for replay. See [ADR-0034](../adr/0034-sofa-ray-sources.md) for the unity check and phase limits.

For a [longer SOFA direct response](early_reflections.md#extend-a-filtered-path), add `--path-duration-s 0.2 --duration-s 0.22` or pass `path_duration_s=0.2, duration_s=0.22` to `simulate_rir`. Both clocks start at the digital drive. The total capture must hold the direct record. Changing only `duration_s` leaves the 80 ms direct record in place. Ray arrays without SOFA use the backend's direct response and accept only the default path duration.

### Choose how to interpolate ray energy

By default, interpolate complex pressure ratios *g* and square the magnitude. For a measured grid with rapid phase changes, test `--sofa-ray-interpolation magnitude` or `sofa_ray_interpolation="magnitude"` in `simulate_rir`. This requires a SOFA source and an [angular limit](rendering.md#interpolate-between-measured-bearings). With weights *w*, each reflected launch uses (Σ *wᵢ* |*gᵢ*|)². Visible direct paths still interpolate complex pressure with any configured phase center. Ideal sources keep their launch weights.

Compare both methods on withheld directions. On the [BRAS release](https://doi.org/10.14279/depositonce-6726.3) (Aspöck et al., CC BY-SA 4.0), using 10° rings and 648 withheld cell centers, the relative L2 error of 8 kHz launch power fell from 44.87% to 3.75% for the Genelec 8020c and from 73.67% to 7.79% for the QSC K8. Some individual directions got worse. A real cancellation between samples can disappear. See [#506 for the split and checks](https://github.com/KasenDing/CabinRIR/issues/506) and [ADR-0036](../adr/0036-ray-magnitude.md) for the trade-off. Both releases use spherical harmonic interpolation. Verify [direct-path duration](early_reflections.md#extend-a-filtered-path) separately.

## Compare two hatchback configurations

Run this [single-source experiment](../../scripts/simulate_hatchback.py) from the repository root with Python 3.12. Use new filenames for the two runs. You can skip the [four-speaker simulation](../../README.md#simulate-the-configured-array).

```bash
python -m pip install -e ".[geometry,solvers-cpu,calibration]"
python scripts/simulate_hatchback.py --output vacant.h5
python scripts/simulate_hatchback.py --driver --output driver.h5
```

The source is at (0.785, −0.55, 0.90) m. The first microphone lies on the centerline at the same X and Z. The second lies farther back on the same side. The driver blocks only the first direct path. Reflections still reach both microphones.

To simulate a device instead, run `python scripts/simulate_hatchback.py --driver --device-mics --output device.h5`. This uses the first entry in `transducers.arbitrary_devices` with [local offsets](rendering.md#place-microphones-on-a-device) of −0.06 and +0.06 m along its X axis. The preset has zero rotation, so the two receivers lie at (0.46, −0.22, 0.85) and (0.58, −0.22, 0.85) m. This spacing is synthetic. The microphones are omnidirectional.

The HDF5 metadata retains the resolved positions in `receiver_positions` and the device pose in `cabin_spec.configuration`. The optional `cabin_spec.receiver_device` records the zero-based `arbitrary_device_index` and ordered local `offsets_m` for this example. The [v1 reader](rir_tensor.md) needs no device model to use the stored channels.

The [integration test](../../tests/test_cpu_cabin.py) isolates line of sight with fully absorbing surfaces, then checks the example with reflections. The example uses absorption 0.3 and scattering 0.2 at every surface and octave, including the driver. These are illustrative coefficients. The reported C50 and decay estimates depend on the finite capture length and stochastic energy tail. The detected onset on a blocked path need not be a direct arrival.

## Inputs and conventions

- Use rows of XYZ coordinates in **meters** in the [cabin frame](../adr/0002-cabin-coordinate-frame.md).
  Each face contains three zero-based vertex indices. Use every vertex and
  connect all faces through shared edges. The adapter checks this boundary
  after rounding coordinates to float32, including closure, winding,
  nondegenerate triangles and volume sign.
  It expects an air cavity with no handles or self-intersections. It cannot
  detect all intersections. Apply the [geometry checks](parametric_cabin_spec.md#5-automated-watertightness-verification-gate)
  before simulation to enforce the feature floor and clearances.
- Supply one [surface tag](parametric_cabin_spec.md#4-semantic-surface-tags-mandatory-export-contract)
  per triangle. Each used tag needs an `absorption` vector in [0, 1] and
  `scattering` in [0.1, 1] as a scalar or equal-length vector. These are
  energy fractions. At 16,000 Hz the octave centers are 125, 250, 500,
  1,000, 2,000, 4,000 and 8,000 Hz. At 48,000 Hz append 16,000 Hz.
  The backend extends the outer bands to DC and Nyquist. The 8 kHz entry
  at 16 kHz sampling is a truncated edge band. The [decay metrics](rir_metrics.md)
  use only complete octaves and stop at 4 kHz at that rate.
  Supply a complete table or a [material profile](#using-a-material-profile).
  The adapter does no band extrapolation.
- Keep all points strictly inside the cavity and each source outside every
  receiver sphere. The receiver radius controls ray collection. Choose it
  small enough to fit within the local wall clearances. The adapter rejects
  spheres crossing a triangle. Check convergence by
  increasing the number of rays.
- The Python adapter defaults to `sample_rate_hz=16000`, `c0=343` m/s, `n_rays=2048`
  per source per scattering group, `receiver_radius_m=0.08` m and `duration_s=0.12` s.
  These parameters are intended for a small CPU experiment.

## Octave-dependent scattering

One ray has one outgoing direction at each reflection. In pyroomacoustics 0.11.1 the [engine](https://github.com/LCAV/pyroomacoustics/blob/v0.11.1/pyroomacoustics/libroom_src/room.cpp#L1173-L1208) uses mean wall scattering to sample that direction. A frequency-dependent correction on the next segment alone cannot preserve the right mix of directions across later reflections.

The [adapter](../../src/cabinrir/solvers/pra_adapter.py) groups octave centers that share the same scattering fraction **on every exposed tag**. Each group gets a fresh trace with the same seed, ray count and full absorption vectors. Only the scattering fractions are held constant across bands in that trace. Keep the group's octave energy rows for each microphone and source, then synthesize one response including line of sight. This keeps the backend's multiband absorption and energy cutoff. See [ADR-0012](../adr/0012-octave-scattering.md).

For example, with a single exposed tag at 16 kHz, scattering `[0.1, 0.1, 0.1, 1, 0.1, 0.1, 0.1]` takes two passes. Only 1 kHz uses the fully scattered trace. With several tags, changing a second surface at 2 kHz can require a third pass. Unused tags never add passes. Scalar fractions, flat vectors and material profiles take one pass. Budget for up to seven passes per source at 16 kHz or eight at 48 kHz.

For a control, let only the floor and ceiling reflect and only at 1 kHz, with absorption 0.1 and scattering 1. All other bands absorb completely. Vary their scattering from 0.1 to 1. The [regression tests](../../tests/test_pra_adapter.py) require identical samples across both settings at each rate. Separate tests compare the grouped energy histograms with independent flat-scattering runs for a 2 × 3 array.

```bash
python -m pytest tests/test_pra_adapter.py -k 'absorbed_octaves or scattering_groups'
```

## Using a material profile

Pass a validated `MaterialProfile` directly as the `materials` argument of
`simulate_rir`. The adapter evaluates only the tags present in the mesh,
using `Air(c0=c0)` with the same sound speed as the solver. It stores the
complete profile with its sources, the air parameters, the evaluation
convention and the resolved energy table in `metadata["material_spec"]`.
An explicit energy table still works without a profile.

To inspect coverage before tracing, install the `materials` extra and use
the [band converter](../../src/cabinrir/solvers/energy_bands.py). This example
uses the illustrative floor and door surfaces.

```python
from cabinrir.materials import load_material_profile
from cabinrir.solvers.energy_bands import resolve_profile_bands

profile = load_material_profile("configs/materials/illustrative_cabin.json")
table = resolve_profile_bands(profile, ["door_panel", "carpet"], 16000)
print(table["carpet"]["absorption"])
```

For a generated cabin, replace the tag list with `cabin.tags`. The converter
reports all unsupported tag and frequency pairs together. Each coefficient
is the normal-incidence absorption at the nominal center. This approximation
omits angular dependence, integration across the passband and reflection phase.
Scattering uses the profile's scalar fraction across all centers.

The [illustrative profile](material_impedance_spec.md#36-material-profiles)
cannot cover a full cabin at these rates. At 125 Hz both seat options and the
headliner fall outside their Miki intervals. At 48 kHz sampling, 16 kHz is
also out of range for these surfaces and the occupant. A single Miki layer
can never cover both 125 Hz and 16 kHz because their ratio of 128 exceeds
the model's open validity span of 100. A limp membrane inherits the bounds of
its backing. Use inputs validated over the required bands. Keep the original
complex impedance model for wave calculations.

## Compare direct gains across solvers

The Python default `simulate_rir(..., source_normalization="pra")` keeps the native
pyroomacoustics direct pressure gain of 1/r at distance r in meters. The array
commands use the free-space Green function convention 1/(4πr). To use that
reference for the ray example as well, run

```bash
python scripts/simulate_hatchback.py --source-normalization green --output green.h5
```

This multiplies **every** pressure sample by 1/(4π) once, including the
stochastic tail. It preserves relative microphone levels, timing and the
direct-to-reverberant ratio. Treat the factor as a source convention. It
does not calibrate sound pressure level, boundary losses or tail energy.

The [direct-path test](../../tests/test_cpu_cabin.py) uses a seated, occupied
three-row MPV with a clear 0.686 m path at 343 m/s, fully absorbing ray
boundaries and zero reflection order for the early solver. At 1 kHz, native
ray magnitudes exceed the early result by 21.988 and 21.986 dB at 16 and
48 kHz respectively. With `green`, the differences are +0.004 and +0.002 dB.
The direct peaks arrive at 2 ms after removing the early filter's 15 ms delay.
This integer-delay check leaves fractional arrivals and reflected paths open.

## Timing and reproducibility

The adapter reverses triangle corners for pyroomacoustics and uses image
order zero for line of sight. Ray tracing supplies all reflections, avoiding
duplicate image paths across coplanar triangles. It uses 2 ms energy bins
and a stochastic pressure tail. Omnidirectional direct paths obey point-source reciprocity.
Individual stochastic tails can differ after exchanging the endpoints.

In pyroomacoustics 0.11.1, changing the seed alone preserves the initial
ray directions for an
[omnidirectional source](https://github.com/LCAV/pyroomacoustics/blob/v0.11.1/pyroomacoustics/room.py#L2365-L2429).
The [Fibonacci grid](https://github.com/LCAV/pyroomacoustics/blob/v0.11.1/pyroomacoustics/doa/utils.py#L176-L212)
uses vertical coordinates `(2i + 1) / N − 1` for *i* from 0 to *N* − 1.
Increasing the ray count *N* changes the grid. The [measured minivan check](../context/EARLY_WINDOWS.md#should-we-split-a-fixed-ray-count-across-seeds)
compares repeated runs with one larger trace at equal total ray counts.

For arrays without SOFA, the output starts at emission time. The adapter disables the backend's
zero-phase high-pass filter, removes its 40-sample fractional-delay latency
and zeros samples before `floor(distance * sample_rate_hz / c0)` to discard
filter pre-ringing. Cropping the fractional-delay filter can change direct
energy and low-frequency gain for arrivals between samples. Keep this
limitation in mind when comparing absolute levels or DRR across positions.
The adapter truncates or zero-pads every channel to
`round(duration_s * sample_rate_hz)`. A fully occluded, perfectly absorbing
scene can yield silence.

The 81-tap fractional-delay filter uses `sinc_lut_granularity = 20`,
the pyroomacoustics 0.11.1 default. The adapter sets and records it under
`ray_tracing` at both output rates and restores the caller's setting even on
failure. Older tensors remain readable. If this field is absent, the file
alone cannot establish which lookup table generated an off-sample arrival.

Supply a nonnegative integer `seed`. Calls through this adapter are serialized
because pyroomacoustics uses package-wide NumPy and C++ random generators.
The adapter reseeds both, runs one worker and restores the previous backend
constants. Other users of pyroomacoustics in that process will see the changed
random state. Use separate processes for independent concurrent runs.

The seed reproduces a fixed configuration. Sources share random draws during
[tail synthesis](https://github.com/LCAV/pyroomacoustics/blob/v0.11.1/pyroomacoustics/simulation/rt.py#L319-L374).
In the [four-speaker check](https://github.com/KasenDing/CabinRIR/issues/506),
changing interpolation for one source changed the other three waveforms even
though their energy histograms stayed identical. Compare reflected energy
over several seeds when changing configurations.

Metadata records the original mesh and tags in `cabin_spec`, the resolved
octave table in `material_spec`, positions, speed, seed, solver version and
tracing settings. `direction` is `forward` and `crossover_hz` is null. The
backend uses float32 geometry and endpoints. For repeatability, keep the
same face order, channel order, dependency versions and platform.
