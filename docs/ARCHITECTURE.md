# System Architecture

CabinRIR is structured as a modular, four-stage pipeline separating **parametric geometry & causal material physics**, **hybrid acoustic simulation**, **multi-device rendering**, and **real-vehicle calibration**.

## 1. End-to-End Pipeline

<p align="center">
  <img src="assets/architecture.svg" alt="CabinRIR hybrid parametric architecture, frequency-domain partition, and cabin absorption budget" width="100%" />
</p>
<p align="center">
  <em><strong>Figure 1.</strong> End-to-end hybrid architecture (<strong>a</strong>), frequency-domain crossover partition between GPU FDTD wave simulation and high-frequency ray tracing (<strong>b</strong>), and interior sound-absorption budget by zone (<strong>c</strong>).</em>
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

For a spec with an interior layout, [`build_cabin`](../src/cabinrir/geometry/interior.py) returns a `CabinShell` with the dashboard and console volumes removed. With `seats=True` it also cuts [individual seats](specs/parametric_cabin_spec.md#individual-seats) from the air volume. With `occupants=True` it includes seats and [seated silhouettes](specs/parametric_cabin_spec.md#seated-occupants) in mask order. Both builders use the same mesh checks and material vocabulary. Pillar geometry remains planned.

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

The [seeded sampler](specs/material_impedance_spec.md#4-sampling-material-profiles) selects complete zone constructions from an explicit collection. It checks each candidate on the requested frequency grid and returns an ordinary profile with both seat coverings. The geometry determines which covering appears on the mesh.

### 3.3 `RIRTensor` (Simulation Output)

The [HDF5 v1 format](specs/rir_tensor.md) stores one `float32` array per file at 16 or 48 kHz. Its axes are always physical source, physical receiver and sample time. Metadata records the solver's execution direction, positions in meters, configuration snapshots, seed, solver version, crossover, sound speed and any computed acoustic descriptors.

The [reader and writer](../src/cabinrir/solvers/rir_tensor.py) use the optional `rir` extra. [ADR-0003](adr/0003-rir-tensor-hdf5.md) explains why a reciprocal pass keeps the same channel order as a forward pass. The [CPU forward adapter](specs/cpu_ray_tracing.md) records the mesh and octave energy table. The [hatchback example](../scripts/simulate_hatchback.py) adds configuration, build flags and [metrics](specs/rir_metrics.md). The [experimental hybrid renderer](specs/rir_tensor.md#experimental-hybrid-responses) saves a combined wave and early response with the actual boundary fits. Standalone wave export and SOFA writing remain planned.

The [linear renderer](specs/rendering.md) convolves synchronous source tracks with the physical channels stored in the tensor. It preserves the full tail and receiver order for both forward and reciprocal simulations. Nonlinear processing and noise remain separate from the linear response.

The [direct and reflected path reference](specs/early_reflections.md) evaluates complex pressure at selected frequencies directly on a verified cabin. It retains each geometric path and its local endpoint bearings. Directional gains, including [SOFA ratios](specs/rendering.md#use-sofa-directivity-on-a-visible-path), apply before summation. [Finite impulses](specs/early_reflections.md#render-finite-early-impulses) retain each reflection order and a common latency at 16 or 48 kHz. The [directional HDF5 example](specs/rendering.md#render-an-array-through-directional-hdf5) saves the summed weights, latency and pattern checksums for microphone rendering. Keep this calculation separate from stored scalar responses that already include early arrivals.

## 4. Hybrid Crossover & Reciprocity Strategy

The [PFFDTD scene exporter](specs/pffdtd_scene.md) writes verified inward meshes and ordered source and receiver positions for the upstream geometry reader. The [CPU reference experiment](specs/pffdtd_scene.md#run-the-cpu-reference) runs the upstream voxelizer and wave engine separately on an occupied hatchback. It checks grid links, source interpolation, energy balance and reciprocal signals using synthetic resistors or [fitted profile boundaries](specs/pffdtd_scene.md#run-with-a-fitted-profile). For each exposed tag it verifies the grid clock and material parameters before packaging and checks every loaded branch against the original assignment. The [CPU point adapter](specs/pffdtd_scene.md#run-omnidirectional-point-batches) reuses those checks on verified shells and can excite the smaller endpoint set. It returns native-clock responses to the specified burst or a [band-limited response](specs/pffdtd_scene.md#run-a-band-limited-impulse) with a known 15 ms latency at 16 and 48 kHz. Full-band output and GPU execution remain planned.

The [low-frequency comparison](context/IN_CAR_MCVAMPIRE.md#can-low-frequency-wave-responses-predict-an-omitted-site) uses a separate point drive and resistive boundaries at 140–160 Hz. It scores held-out microphone sites. The 400–1800 Hz hybrid passband does not cover that interval. Keep the [M13 reversal and exclusion](context/IN_CAR_MCVAMPIRE.md#what-changes-if-one-channel-is-reversed) separate from the released baseline.

### 4.1 Crossover Frequency Selection

- **Default target crossover**: *f*<sub>c</sub> ∈ [1.5 kHz, 4.0 kHz], comfortably above the 300–600 Hz cabin Schroeder frequency so all modal resonances and major seat/headrest diffraction stay inside the wave solver.
- The [offline crossover](specs/crossover.md) uses a complementary FIR pair with one estimated timing offset for the whole array. [ADR-0004](adr/0004-coherent-crossover.md) records the reference requirements and latency convention. The [experimental CPU renderer](specs/crossover.md#render-an-experimental-hybrid-array) supplies a known zero offset at 1500 Hz and stores the full result with its shared filter delay. Dispersion, phase and gain still need verification for each physical path.

### 4.2 Reciprocity Batching for Multi-Device Scenarios

For scalar point responses with *S* sources and *M* microphones, the CPU adapter needs min(*S*, *M*) excitations. Each excitation records the opposite set. [Cartesian pressure gradients](specs/pffdtd_scene.md#record-a-pressure-gradient) expand the differentiated side to seven points per device before comparing the costs. The [physical endpoint](adr/0013-wave-gradients.md) stays fixed when excitation reverses.

[First-order wave rendering](specs/rendering.md#rotate-a-first-order-wave-pattern) combines pressure and a projected gradient. The [directional hybrid](specs/crossover.md#rotate-a-hybrid-source-or-microphone) integrates each projected gradient on the native clock and applies the same device orientations to each early path ([ADR-0025](adr/0025-directional-hybrid.md)). For [two directional endpoints](specs/rendering.md#rotate-the-source-and-microphone-together), record both stencils in one batch with 7 min(*S*, *M*) drives in auto mode. Project the [nine mixed derivatives](adr/0018-paired-wave-gradients.md) onto both axes and [integrate twice](adr/0026-paired-hybrid.md) before resampling. GPU capture and measured device calibration remain open.

## 5. Calibration & Validation Strategy

1. **Geometric Anchor Check** — Compare dimensions with the [2012 Camry detailed v5a](context/VEHICLE_CHECKS.md#does-the-front-floor-reach-the-windshield-base). Establish registration and acoustic closure before comparing air volumes, modal spacing and early reflection times with reference cavities. The [2020 Rogue](context/VEHICLE_CHECKS.md#rogue-geometry-candidate) remains a candidate pending verification of usage terms.
2. **Acoustic Measurement Anchor**: The [24 kHz analysis](context/IN_CAR_MCVAMPIRE.md#evaluate-the-measurements) uses positions relative to microphone 1 and preserves measured channel timing. After floor registration and path matching, validate simulated octave-band *T*<sub>60</sub>, EDT, DRR, and inter-microphone coherence against **[In-Car McVAMPIRE](https://zenodo.org/records/12806684)** (14 overhead mics, 6 speakers, 8 seats × 11 orientations).
3. **Downstream Speech ML Gate**: Verify that AEC (ERLE, PESQ, SDR) and beamforming (SIR, WER) models trained on CabinRIR synthetic data generalize measurably better to real in-car recordings than shoebox ISM baselines.
