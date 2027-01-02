# System Architecture

Start with the [CPU array](../README.md#simulate-the-configured-array). It computes direct sound and early reflections from a cabin and a material profile. The [CPU ray baseline](specs/cpu_ray_tracing.md) and the [full-band hybrid wave + early + diffuse solver](specs/crossover.md#full-band-gpu-crossover-1540-khz-and-diffuse-tail) (also available on CPU via [experimental wave and early hybrid](specs/crossover.md#render-an-experimental-hybrid-array)) are separate ways to produce an array. See the [v2.0 Technical Report](TECHNICAL_REPORT.md) for the consolidated scientific synthesis and the [roadmap](ROADMAP.md#current-milestone) for shipped `v2.0` capabilities and open post-`v2.0` questions.

## 1. End-to-End Pipeline

| Step | Implementation | Contract and example test |
| --- | --- | --- |
| Build the air volume | [Geometry](../src/cabinrir/geometry/) | [CabinSpec and tagged surfaces](specs/parametric_cabin_spec.md) · [interior tests](../tests/test_interior.py) |
| Assign boundaries | [Materials](../src/cabinrir/materials/) | [MaterialProfile](specs/material_impedance_spec.md#36-material-profiles) · [profile tests](../tests/test_material_profile.py) |
| Predict pressure | [Early paths](../src/cabinrir/rendering/early_band.py), [solvers](../src/cabinrir/solvers/) (incl. [multi-GPU batch factory](../src/cabinrir/solvers/batch_runner.py)) and [hybrid arrays](../src/cabinrir/rendering/hybrid_tensor.py) | [Early pressure by order](specs/early_reflections.md#render-finite-early-impulses) · [hybrid tests](../tests/test_hybrid_tensor.py) · [batch factory tests](../tests/test_batch_runner.py) |
| Store and replay the array | [HDF5 reader and writer](../src/cabinrir/solvers/rir_tensor.py) and [static/dynamic rendering](../src/cabinrir/rendering/) | [RIRTensor v1](specs/rir_tensor.md) · [dynamic LTV rendering](specs/dynamic_rir.md) · [channel tests](../tests/test_rendering.py) · [dynamic tests](../tests/test_dynamic_rir.py) |
| Add playback effects or noise | [Augmentation](../src/cabinrir/augmentation/) | [Playback](specs/playback.md) and [noise](specs/noise.md) · [playback tests](../tests/test_playback.py) |
| Compare to recordings | [Calibration](../src/cabinrir/calibration/) (incl. [TDOA/polarity registration](../src/cabinrir/calibration/registration.py)) | [Metrics](specs/rir_metrics.md) · [metric tests](../tests/test_calibration_metrics.py) · [registration tests](../tests/test_array_registration.py) |

See [local checks](../CONTRIBUTING.md#local-checks) for dependencies. The figure shows the [target architecture](adr/0001-hybrid-wave-ga-and-parametric-cabin.md). Compiled PFFDTD CUDA propagation (`solvers-gpu`), 1.5–4.0 kHz full-band hybrid crossover, sub-voxel group-delay alignment, and deterministic Green-normalized octave-band diffuse tails are integrated and verified in [#12](https://github.com/KasenDing/CabinRIR/issues/12).

<p align="center">
  <img src="assets/architecture.svg" alt="Target hybrid solver, frequency partition and illustrative absorption by zone" width="100%" />
</p>

## 2. Coordinate Frame & Unit Conventions

All modules strictly enforce **SI units** (`m`, `Hz`, `s`, `Pa·s/m²`, `kg/m³`) and a single right-handed cabin coordinate frame:

- **Origin `(0, 0, 0)`**: Intersection of the cabin floor plane (`Z = 0`), vehicle longitudinal centerline (`Y = 0`), and lower firewall / windshield base projection (`X = 0`).
- **`+X`**: Rearward (toward rear seats / cargo bay).
- **`+Y`**: Vehicle right when facing forward (the driver in a left-hand-drive vehicle has negative Y).
- **`+Z`**: Upward (floor pan toward headliner).
- **Orientation angles**: Azimuth φ increases from +X toward +Y (counterclockwise viewed from +Z). Elevation θ increases upward from the XY plane. See [ADR-0002](adr/0002-cabin-coordinate-frame.md) for examples.

## 3. Core Data Contracts

### 3.1 `CabinSpec` (Geometry & Occupancy)

The [configuration loader](../src/cabinrir/geometry/spec.py) requires `body_class`, `envelope` and `target_transition_hz`. Optional sections describe interiors, occupants and transducers. JSON and optional YAML share the [same validation rules](specs/parametric_cabin_spec.md). The [empty-shell builder](specs/parametric_cabin_spec.md#empty-cabin-shells) uses only the envelope and transition frequency once the spec has been validated.

For a spec with an interior layout, [`build_cabin`](../src/cabinrir/geometry/interior.py) returns a `CabinShell` with the dashboard and console volumes removed. With `seats=True` it also cuts [individual seats](specs/parametric_cabin_spec.md#individual-seats) from the air volume. With `occupants=True` it includes seats and [seated silhouettes](specs/parametric_cabin_spec.md#seated-occupants) in mask order. The interior also supports optional [front](specs/parametric_cabin_spec.md#optional-a-pillar-trim), [side](specs/parametric_cabin_spec.md#optional-b-pillar-trim) and [rear](specs/parametric_cabin_spec.md#optional-rear-pillar-trim) pillar trim. Both builders use the same mesh checks and material vocabulary.

The full contract covers the following inputs.

- `body_class`: `sedan`, `hatchback`, `suv`, `mpv_3row`, `pickup`, or `coupe`.
- `envelope`: cabin length/width/height, windshield rake, rear glass rake, roof curvature, and cargo coupling flag.
- `interior` describes two or three rows of seats, optional [lateral centers](adr/0006-lateral-seat-centers.md), seat adjustments, headrest height and [width](adr/0022-headrest-width.md), trim, console dimensions, dashboard depth, pillar width and optional trim depths at the [windshield](adr/0009-windshield-trim.md), [side windows](adr/0008-b-pillar-trim.md) and [rear glass](adr/0010-rear-glass-trim.md).
- `occupants` gives a per-seat mask, stature and head yaw/pitch.
- `transducers` accepts channel presets or explicit positions and orientations for speakers and microphones, plus arbitrary device poses. The [layout resolver](specs/parametric_cabin_spec.md#resolve-channel-counts) expands counts without CAD dependencies or changes to the input. Grille and enclosure modeling is planned.
- `target_transition_hz`: sets the minimum geometric feature floor (≥ *c*<sub>0</sub> / (4 · *f*<sub>trans</sub>)).

### 3.2 `MaterialProfile` and `MaterialSpec` (Causal Boundary Physics)

The [profile loader](specs/material_impedance_spec.md#36-material-profiles) maps each surface tag to a `MaterialSpec`. It records separate sources for the boundary model and scattering coefficient. A membrane can cite its facing mass and porous backing independently. Geometry and material profiles share the [same tags](../src/cabinrir/surfaces.py) without importing each other's optional dependencies.

- **Wave-domain inputs** include Miki, JCA and JCAL layers, [internal air spaces](adr/0023-internal-air-layer.md), impervious membranes, [moving textiles](specs/material_impedance_spec.md#permeable-woven-facing), stationary screens at the [face](specs/material_impedance_spec.md#stationary-resistive-facing) or [inside the lining](adr/0030-internal-resistive-sheet.md), [mass-law panels](adr/0031-mass-law-panel.md) and resistive surfaces. The [PFFDTD boundary fitter](specs/pffdtd_boundary.md) checks the complex reflection of each model at a given time step. The [complex impedance fit](adr/0005-complex-impedance.md) accepts local sweeps and stores a continuous passive surface with explicit frequency limits.
- **High-frequency inputs** include normal-incidence absorption α(*f*) derived from the same impedance, plus a scattering fraction 0.1 ≤ *s* ≤ 1. The current profile format uses one scattering value per surface.

The [seeded sampler](specs/material_impedance_spec.md#4-sampling-material-profiles) selects complete zone constructions from an explicit collection. It checks each candidate on the requested frequency grid and returns an ordinary profile with both seat coverings. The geometry determines which covering appears on the mesh. [`configs/materials/default_automotive_materials.json`](../configs/materials/default_automotive_materials.json) supplies the literature-sourced seven-zone baseline over 500–2000 Hz, and `automotive_material_bounds()` provides the SI-bounded candidate population for multi-vehicle sampling.

### 3.3 `RIRTensor` (Simulation Output)

The [HDF5 v1 format](specs/rir_tensor.md) stores one `float32` array per file at 16 or 48 kHz. Its axes are always physical source, physical receiver and sample time. Metadata records the solver's execution direction, positions in meters, configuration snapshots, seed, solver version, crossover, sound speed and any computed acoustic descriptors.

The reader and writer use the optional `rir` extra. [ADR-0003](adr/0003-rir-tensor-hdf5.md) explains why a reciprocal pass keeps the same channel order as a forward pass. The [CPU forward adapter](specs/cpu_ray_tracing.md) records the mesh and octave energy table. The [hatchback example](../scripts/simulate_hatchback.py) adds configuration, build flags and [metrics](specs/rir_metrics.md). The [hybrid renderer](specs/rir_tensor.md#experimental-hybrid-responses) saves combined wave, early-specular, and optional deterministic diffuse-tail responses with the actual boundary fits. Use SOFA for [device directivity](specs/rendering.md#use-sofa-directivity-on-a-visible-path). Standalone wave export and SOFA export of simulated RIRs remain post-`v1.0` follow-up work.

The [linear renderer](specs/rendering.md) convolves synchronous source tracks with the physical channels stored in the tensor, and the [dynamic LTV renderer](specs/dynamic_rir.md) (`cabinrir.rendering.dynamic`) extends linear convolution to continuous talker head yaw/pitch trajectories and delay-aligned translating devices via exact-identity periodic Hann overlap-add. Nonlinear playback distortion, causal micro time-varying echo-path perturbation, and driving noise remain strictly separate inside `cabinrir.augmentation`.

The [direct and reflected path reference](specs/early_reflections.md) evaluates complex pressure at selected frequencies directly on a verified cabin. It retains each geometric path and its local endpoint bearings. Directional gains, including [SOFA ratios](specs/rendering.md#use-sofa-directivity-on-a-visible-path), apply before summation. [Finite impulses](specs/early_reflections.md#render-finite-early-impulses) retain each reflection order and a common latency at 16 or 48 kHz. The [directional HDF5 example](specs/rendering.md#render-an-array-through-directional-hdf5) saves the summed weights, latency and pattern checksums for microphone rendering. Keep this calculation separate from stored scalar responses that already include early arrivals.

## 4. Hybrid Crossover & Reciprocity Strategy

The [PFFDTD scene exporter](specs/pffdtd_scene.md) writes verified inward meshes and ordered source and receiver positions for the upstream geometry reader. The [CPU reference experiment](specs/pffdtd_scene.md#run-the-cpu-reference) runs the upstream voxelizer and wave engine separately on an occupied hatchback. It checks grid links, source interpolation, energy balance and reciprocal signals using synthetic resistors or [fitted profile boundaries](specs/pffdtd_scene.md#run-with-a-fitted-profile). For each exposed tag it verifies the grid clock and material parameters before packaging and checks every loaded branch against the original assignment. The [point adapter](specs/pffdtd_scene.md#run-omnidirectional-point-batches) reuses those checks on verified shells, can excite the smaller endpoint set, and optionally executes a compiled [CUDA GPU binary](specs/pffdtd_scene.md#run-on-cuda-gpu-solvers-gpu) (`solvers-gpu`) with up to 12 passive DEF branches (including 11-band fits) and configurable grid ceiling `fmax_hz` (2000–6000 Hz). It returns native-clock responses to the specified burst or a [band-limited response](specs/pffdtd_scene.md#run-a-band-limited-impulse) with a known 15 ms latency at 16 and 48 kHz.

The [low-frequency comparison](context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site) uses a separate point drive and resistive boundaries at 140–160 Hz. It scores held-out microphone sites. That interval falls below the [default wave passband](specs/crossover.md#use-a-limited-material-band) of 400–1800 Hz. Keep the [M13 reversal and exclusion](context/IN_CAR_MCVAMPIRE.md#what-changes-if-one-channel-is-reversed) separate from the released baseline.

### 4.1 Crossover Frequency Selection

The [hybrid renderer](specs/crossover.md#render-an-experimental-hybrid-array) supports crossover frequencies from **1500 through 4000 Hz** at 16 and 48 kHz (default 1500 Hz). For crossovers above 1500 Hz, the wave design band and FDTD grid ceiling `fmax_hz` scale automatically so both wave and high-frequency passbands cover `[0.8 * fc, 1.2 * fc]`. The high-frequency branch combines CabinRIR's causal complex-impedance multi-order specular renderer with an optional deterministic, reciprocal octave-band diffuse tail (`src/cabinrir/solvers/diffuse_tail.py`) normalized to Green's `1/(4πr)` convention; upstream AcoustiX (`7c0ec9a`) was audited and excluded from vendoring because its stock RF/random-sign pipeline breaks phase coherence and reciprocity (see [ECOSYSTEM_SURVEY.md](context/ECOSYSTEM_SURVEY.md)).

The [offline crossover](specs/crossover.md) uses complementary linear-phase FIR filters, optional sub-sample group-delay alignment (`align_and_combine_bands` / `wave_delay_samples`), and overlap phase/energy continuity diagnostics (`crossover_continuity`). [ADR-0004](adr/0004-coherent-crossover.md) explains how to estimate a common delay from isolated references. The renderer stores the full result with its shared filter delay in HDF5.

### 4.2 Reciprocity Batching for Multi-Device Scenarios

For scalar point responses with *S* sources and *M* microphones, the CPU adapter needs min(*S*, *M*) excitations. Each excitation records the opposite set. [Cartesian pressure gradients](specs/pffdtd_scene.md#record-a-pressure-gradient) expand the differentiated side to seven points per device before comparing the costs. The [physical endpoint](adr/0013-wave-gradients.md) stays fixed when excitation reverses.

[First-order wave rendering](specs/rendering.md#rotate-a-first-order-wave-pattern) combines pressure and a projected gradient. The [directional hybrid](specs/crossover.md#rotate-a-hybrid-source-or-microphone) integrates each projected gradient on the native clock and applies the same device orientations to each early path ([ADR-0025](adr/0025-directional-hybrid.md)). For [two directional endpoints](specs/rendering.md#rotate-the-source-and-microphone-together), record both stencils in one batch with 7 min(*S*, *M*) drives in auto mode. Project the [nine mixed derivatives](adr/0018-paired-wave-gradients.md) onto both axes and [integrate twice](adr/0026-paired-hybrid.md) before resampling. Compiled CUDA GPU execution supports pressure and gradient batches; measured device calibration remains open.

## 5. Calibration & Validation Strategy

1. **Geometric Anchor Check** — Compare dimensions and closed passenger air volumes against the [2012 Camry detailed v5a](context/VEHICLE_CHECKS.md#cabin-facing-surfaces-closures-and-comparable-air-volumes) (cabin-facing surfaces, structural closures, retained foam solids, and empty/trim/seated volume bounds completed in [#15](https://github.com/KasenDing/CabinRIR/issues/15); modal spacing and surveyed array landmarks remain post-`v1.0` work). The [2020 Rogue](context/VEHICLE_CHECKS.md#rogue-geometry-candidate) remains a candidate pending verification of usage terms.
2. **Acoustic Measurement Anchor**: The [24 kHz analysis](context/IN_CAR_MCVAMPIRE.md#evaluate-the-measurements) uses positions relative to microphone 1 and preserves measured channel timing. Full-decay 250 ms GPU hybrid `sedan` and `mpv_3row` anchor runs were compared against all 1,316 **[In-Car McVAMPIRE](https://zenodo.org/records/12806684)** paths (14 overhead mics, 6 speakers, 8 seats × 11 orientations) in [#12](https://github.com/KasenDing/CabinRIR/issues/12) across octave-band *T*<sub>60</sub>, EDT, DRR, C50, and MSC; exact array landmark registration and 2–8 kHz diffuse-tail calibration remain active post-`v1.0` research.
3. **Downstream Speech ML Gate**: The `v1.0` [multi-vehicle GPU sim-to-real evaluation](context/SPEECH_BENCHMARK.md#multi-vehicle-gpu-sim-to-real-benchmarks-v04--v10) ([#13](https://github.com/KasenDing/CabinRIR/issues/13)) verified single-talk ERLE gains over shoebox ISM across In-Car McVAMPIRE, Microsoft AEC-Challenge, and synchronized live AISHELL-5 recordings plus lowest neural CER on live AISHELL-5, while honestly recording double-talk SDR trade-offs and blind unconditioned beamformer permutation limits for post-`v1.0` follow-up.
