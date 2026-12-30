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

The full contract covers the following inputs.

- `body_class`: `sedan`, `hatchback`, `suv`, `mpv_3row`, `pickup`, or `coupe`.
- `envelope`: cabin length/width/height, windshield rake, rear glass rake, roof curvature, and cargo coupling flag.
- `interior` describes two or three rows of seats, seat adjustments, headrest height, trim, console dimensions, dashboard depth and pillar width.
- `occupants` gives a per-seat mask, stature and head yaw/pitch.
- `transducers` accepts channel presets or explicit positions and orientations for speakers and microphones, plus arbitrary device poses. Grille and enclosure modeling is planned.
- `target_transition_hz`: sets the minimum geometric feature floor (≥ *c*<sub>0</sub> / (4 · *f*<sub>trans</sub>)).

### 3.2 `MaterialSpec` (Causal Boundary Physics)

Maps every semantic surface tag to:

- **Wave-domain parameters**: Miki (`flow_resistivity`, `thickness`) or JCA (`porosity`, `flow_resistivity`, `tortuosity`, `viscous_length`, `thermal_length`, `thickness`), or verified complex impedance curve *Z*<sub>n</sub>(*f*), compiled into passive pole-residue boundary coefficients for FDTD.
- **High-frequency GA parameters**: 6-to-11 octave-band absorption α(*f*) derived consistently from the porous model, plus surface scattering coefficient *s*(*f*) ≥ 0.1 to account for trim below the selected feature floor.

### 3.3 `RIRTensor` (Simulation Output)

Stored in **HDF5** (for ML training pipelines) with optional **SOFA** export:

- `rirs`: `float32` array of shape `[N_sources, N_receivers, N_samples]` at target sample rate (`16kHz` or `48kHz`).
- `metadata`: full `CabinSpec`, `MaterialSpec`, `seed`, solver version, crossover frequency `f_c`, `c0`, source/receiver coordinates, and computed acoustic descriptors (`T60`, `EDT`, `DRR`, `C50`).

## 4. Hybrid Crossover & Reciprocity Strategy

### 4.1 Crossover Frequency Selection

- **Default target crossover**: *f*<sub>c</sub> ∈ [1.5 kHz, 4.0 kHz], comfortably above the 300–600 Hz cabin Schroeder frequency so all modal resonances and major seat/headrest diffraction stay inside the wave solver.
- **Crossover filter**: Linear-phase FIR or phase-matched Linkwitz–Riley filter pair, accompanied by a **group-delay alignment check** correcting any sub-voxel staircasing offset between the FDTD grid and the continuous ray-tracing mesh.

### 4.2 Reciprocity Batching for Multi-Device Scenarios

When simulating *N*<sub>s</sub> sources (built-in speakers, multiple talkers, and arbitrary devices) and *N*<sub>m</sub> microphones:

1. If transducers are omnidirectional (or decomposed into spherical harmonic / pressure-gradient components), run FDTD from min(*N*<sub>s</sub>, *N*<sub>m</sub>) excitation points.
2. Record full-cabin pressure (and local finite-difference pressure gradients at target device/mouth zones) in a single GPU pass per excitation.
3. Synthesize arbitrary talker head directivity or cardioid/beamforming mic patterns in post-processing without re-running the wave solver.

## 5. Calibration & Validation Strategy

1. **Geometric Anchor Check**: Extract cleaned interior cavities from 1–2 public CCSA/NHTSA FE vehicles (e.g., 2015 Toyota Camry sedan, 2020 Nissan Rogue SUV) to verify that the parametric generator reproduces first-order modal spacing and early reflection arrival times.
2. **Acoustic Measurement Anchor**: Validate octave-band *T*<sub>60</sub>, EDT, DRR, and inter-microphone coherence against **[In-Car McVAMPIRE](https://zenodo.org/records/12806684)** (14 overhead mics, 6 speakers, 8 seats × 11 orientations).
3. **Downstream Speech ML Gate**: Verify that AEC (ERLE, PESQ, SDR) and beamforming (SIR, WER) models trained on CabinRIR synthetic data generalize measurably better to real in-car recordings than shoebox ISM baselines.
