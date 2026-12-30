# Problem Statement: In-Cabin Automotive RIR Simulation

## 1. Motivation & Target Speech Applications

In-vehicle voice interaction spans multiple tightly coupled acoustic scenarios inside a single compact enclosure ($V \approx 2\text{--}4\text{ m}^3$):

- **Multi-speaker / multi-microphone vehicle systems**: Acoustic Echo Cancellation (AEC), multi-channel beamforming, near-field pickup, audio zoom, and In-Car Communication (ICC) across 4–16 cabin loudspeakers (door woofers, dashboard tweeters, headrest/rear speakers) and 2–14 distributed microphones (overhead console, A-pillars, sun visor, seats).
- **Arbitrary in-cabin devices**: Smartphones mounted on the dashboard/windshield, held by a passenger, or resting on the center console/lap—introducing unpredictable source-to-receiver geometry and strong near-boundary reflections.
- **Occluded multi-zone human speech**: Driver and front/rear passengers speaking with varying head yaw/pitch while seats, headrests, center consoles, and other occupants physically block direct line-of-sight paths.

Collecting dense, real-vehicle multi-channel RIR datasets across every vehicle body type, seat trim, occupancy configuration, and device placement is prohibitively expensive. Conversely, standard open-source room RIR simulators fail to transfer reliably to real cars.

---

## 2. Four Core Physical & Engineering Bottlenecks

### 2.1 High Schroeder Frequency & Breakdown of Pure Geometric Acoustics

The Schroeder frequency marks the lower boundary above which modal overlap supports statistical geometric acoustics (GA):

$$f_s = 2000 \sqrt{\frac{T_{60}}{V}}$$

For a typical passenger cabin ($V \approx 2\text{--}4\text{ m}^3$, $T_{60} \approx 0.05\text{--}0.15\text{ s}$), **$f_s$ lies between 220 Hz and 550 Hz** (commonly 300–600 Hz; e.g., $f_s \approx 335\text{ Hz}$ for $V = 3.55\text{ m}^3, T_{60} = 0.10\text{ s}$). At 300–600 Hz, acoustic wavelengths are **0.57–1.14 m**—comparable to cabin height, seat depth, and headrest dimensions.

Pure shoebox Image Source Method (`gpuRIR`, standard `pyroomacoustics`) and energy-based ray tracing fail in this regime because they omit:
- Standing-wave cabin modes below ~500 Hz.
- Edge diffraction around seat backrests, headrests, and human torsos.
- Coherent low/mid-frequency inter-microphone phase differences essential for multi-microphone beamforming and linear AEC echo-path estimation.

Empirical evaluation (Götz et al., 2025) confirms that time-domain wave solvers (DG-FEM) closely reproduce measured modal peaks/dips, octave-band energy decays, and downstream audio-algorithm scores (e.g., PESQ), whereas pure GA simulators exhibit substantial deviations.

### 2.2 Complex Surface Impedance vs. Real-Valued Absorption

In automotive sound packages, absorption is heavily concentrated in soft trim: **seats (~47%), headliner (~17%), carpet (~9%), door panels (~9%), and rear package tray (~7%)**.

- **Fabric seats** act as open-cell porous absorbers (polyurethane foam + cloth), best modeled via equivalent-fluid porous models (Delany-Bazley-Miki or Johnson-Champoux-Allard).
- **Leather/vinyl seats** combine an impervious or micro-perforated skin over foam, producing a **mass-spring resonance** and significant reflection phase shifts.

Standard GA simulators accept only real-valued, angle-independent absorption coefficients $\alpha(f)$, discarding reflection phase. Attempting to invert $\alpha(f) \to Z_n(f)$ directly is mathematically ill-posed and distorts modal frequencies below 500 Hz.

### 2.3 Absence of Open, Watertight, Multi-Vehicle Interior 3D Assets

Building a multi-vehicle simulation pipeline from existing 3D car assets hits three structural barriers:
- **Public ML 3D datasets** (`DrivAerNet++`, `ShapeNetCore`, `Objaverse`) are either exterior aerodynamic shells only, non-watertight, lacking semantic interior labels, or restricted to non-commercial licenses (`CC-BY-NC`).
- **Commercial 3D marketplaces** (`TurboSquid`, `CGTrader No AI`, `Hum3D`) impose AI/ML training restrictions or Editorial-only brand clauses, and ship floating graphics shells requiring heavy manual cavity extraction.
- **Public crash Finite Element (FE) models** (NHTSA / GMU CCSA) separate interior components cleanly by Part ID, but contain unsealed structural gaps and bolt holes that leak acoustic energy in wave solvers and cannot be parametrically morphed across vehicle classes.

### 2.4 The Linear RIR vs. Automotive AEC Sim-to-Real Gap

Even a physically exact RIR represents a **Linear Time-Invariant (LTI)** acoustic channel. In real vehicles, loudspeaker excursion/suspension nonlinearities, amplifier clipping, door-panel rattling, head movement, and road/wind/HVAC noise break LTI assumptions. Recent AEC benchmarks (arXiv:2505.19480, 2025) report dramatic degradation when models trained on matched synthetic RIRs are tested on real RIRs (e.g., ICCRN dropping from 43.08 dB ERLE to 3.73 dB ERLE). Therefore, an effective cabin simulation platform must pair physically accurate linear RIRs with optional loudspeaker nonlinearity and multi-speed noise augmentation.

---

## 3. Why CabinRIR Is Feasible Now

Two physical properties make an open-source, self-contained automotive cabin simulator practical on standard research hardware:

1. **Small-volume GPU wave cost**: Because a $3\text{ m}^3$ cabin is ~167× smaller than a $500\text{ m}^3$ lecture hall, a 7-point Cartesian FDTD grid (6 points/wavelength, 24 bytes/node) requires only **~1.0M nodes (~24 MB)** at $f_{\max} = 4\text{ kHz}$ ($\Delta x \approx 14.3\text{ mm}$) and **~8.4M nodes (~200 MB)** at $f_{\max} = 8\text{ kHz}$ ($\Delta x \approx 7.1\text{ mm}$).
2. **Acoustic reciprocity**: Time-domain wave simulation captures pressure at *all* spatial grid points in one pass. Running FDTD from the smaller transducer set (e.g., 4–8 cabin microphones) simultaneously generates the low/mid-frequency transfer functions to every loudspeaker, passenger mouth, and arbitrary smartphone location in the cabin.
