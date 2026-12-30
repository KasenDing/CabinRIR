# Problem Statement: In-Cabin Automotive RIR Simulation

## 1. Background, Vision & Target Applications

Modern vehicles host an increasingly dense set of speech and audio systems inside a single compact enclosure (*V* ≈ 2–4 m³):

- **Multi-speaker / multi-microphone vehicle systems**: Acoustic Echo Cancellation (AEC), multi-channel beamforming, near-field pickup, audio zoom, and In-Car Communication (ICC) across 4–16 cabin loudspeakers (door woofers, dashboard tweeters, headrest/rear speakers) and 2–14 distributed microphones (overhead console, A-pillars, mirror, seats).
- **Arbitrary in-cabin devices**: Smartphones mounted on the dashboard or windshield, held by a passenger, or resting on the center console or lap—creating unpredictable source-to-receiver geometries and strong near-boundary reflections.
- **Occluded multi-zone human speech**: Drivers and front/rear passengers speaking with varying head yaw and pitch while seats, headrests, center consoles, and other occupants physically block direct line-of-sight paths.

Collecting dense, real-vehicle multi-channel RIR datasets across every vehicle class, seat trim, occupancy state, and device placement is prohibitively expensive. At the same time, standard open-source room RIR simulators were designed for large architectural rooms and fail to transfer reliably to real cars.

**CabinRIR's vision** is to provide an open, MIT-licensed, parametric automotive cabin simulation framework that reproduces the essential wave and geometric physics of real vehicles on a single workstation GPU—giving speech researchers and audio engineers a reproducible, license-clean foundation for training and benchmarking in-vehicle algorithms.

## 2. Four Core Physical & Engineering Bottlenecks

### 2.1 High Schroeder Frequency & Breakdown of Pure Geometric Acoustics

The Schroeder frequency marks the lower boundary above which modal overlap supports statistical geometric acoustics (GA):

<p align="center">
  <strong><em>f</em><sub>s</sub> &nbsp;=&nbsp; 2000 &middot; &radic;(<em>T</em><sub>60</sub> / <em>V</em>)</strong>
</p>

For a typical passenger cabin (*V* ≈ 2–4 m³, *T*<sub>60</sub> ≈ 0.05–0.15 s), ***f*<sub>s</sub> lies between 220 Hz and 550 Hz** (commonly 300–600 Hz; for example, *f*<sub>s</sub> ≈ 335 Hz when *V* = 3.55 m³ and *T*<sub>60</sub> = 0.10 s). At 300–600 Hz, acoustic wavelengths span **0.57–1.14 m**—comparable to cabin height, seat depth, and headrest dimensions.

Pure shoebox Image Source Method tools (`gpuRIR`, standard `pyroomacoustics`) and energy-based ray tracing break down in this regime because they omit:

- Standing-wave cabin modes below ~500 Hz.
- Edge diffraction around seat backrests, headrests, and human torsos.
- Coherent low/mid-frequency inter-microphone phase differences essential for multi-microphone beamforming and linear AEC echo-path estimation.

Empirical evaluation (Götz et al., 2025) confirms that time-domain wave solvers (DG-FEM) closely reproduce measured modal peaks and dips, octave-band energy decays, and downstream audio-algorithm scores (e.g., PESQ), whereas pure GA simulators exhibit substantial deviations.

### 2.2 Complex Surface Impedance vs. Real-Valued Absorption

The same seat geometry can absorb very different amounts of sound depending on the cushion, facing, frequency and mounting. The [hatchback comparison](context/MATERIAL_CHECKS.md#how-seat-trim-changes-the-hatchback-estimate) changes the seat constructions and keeps the other surfaces fixed. Its estimates are sensitive to whether a covering can move or pass air.

- **Fabric seats** act as open-cell porous absorbers (polyurethane foam + cloth), best modeled via equivalent-fluid porous models (Delany–Bazley–Miki or Johnson–Champoux–Allard).
- **Leather/vinyl seats** combine an impervious or micro-perforated skin over foam, producing a **mass-spring resonance** and significant reflection phase shifts.

Standard GA simulators accept only real-valued, angle-independent absorption coefficients α(*f*), discarding reflection phase. Attempting to invert α(*f*) → *Z*<sub>n</sub>(*f*) directly is mathematically ill-posed and distorts modal frequencies below 500 Hz.

### 2.3 Absence of Open, Watertight, Multi-Vehicle Interior 3D Assets

Building a multi-vehicle simulation pipeline from existing 3D car assets hits three structural barriers:

- **Public ML 3D datasets** (`DrivAerNet++`, `ShapeNetCore`, `Objaverse`) are exterior aerodynamic shells only, non-watertight, missing semantic interior labels, or restricted to non-commercial licenses (`CC-BY-NC`).
- **Commercial 3D marketplaces** (`TurboSquid`, `CGTrader No AI`, `Hum3D`) impose AI/ML training restrictions or Editorial-only brand clauses, and ship floating graphics shells requiring heavy manual cavity extraction.
- **Public crash Finite Element (FE) models** (NHTSA / GMU CCSA) separate interior components cleanly by Part ID, but contain unsealed structural gaps and bolt holes that leak acoustic energy in wave solvers and cannot be parametrically morphed across vehicle classes.

### 2.4 The Linear RIR vs. Automotive AEC Sim-to-Real Gap

Even a physically exact RIR represents a **Linear Time-Invariant (LTI)** acoustic channel. In real vehicles, loudspeaker excursion and suspension nonlinearities, amplifier clipping, door-panel rattling, head movement, and road/wind/HVAC noise break LTI assumptions. Recent AEC benchmarks (arXiv:2505.19480, 2025) report steep degradation when models trained on matched synthetic RIRs are tested on real RIRs (e.g., ICCRN dropping from 43.08 dB ERLE to 3.73 dB ERLE). An effective cabin simulation platform must therefore pair physically accurate linear RIRs with optional loudspeaker nonlinearity and multi-speed noise augmentation.

## 3. Why CabinRIR Is Feasible Now

Two physical properties make an open-source, self-contained automotive cabin simulator practical on standard research hardware:

1. **Small-volume GPU wave cost**: Because a 3 m³ cabin is ~167× smaller than a 500 m³ lecture hall, a 7-point Cartesian FDTD grid (6 points/wavelength, 24 bytes/node) requires only **~1.0M nodes (~24 MB)** at *f*<sub>max</sub> = 4 kHz (Δ*x* ≈ 14.3 mm) and **~8.4M nodes (~200 MB)** at *f*<sub>max</sub> = 8 kHz (Δ*x* ≈ 7.1 mm).
2. **Acoustic reciprocity**: Time-domain wave simulation captures pressure at *all* spatial grid points in one pass. Running FDTD from the smaller transducer set (e.g., 4–8 cabin microphones) simultaneously generates low/mid-frequency transfer functions to every loudspeaker, passenger mouth, and arbitrary smartphone location in the cabin.
