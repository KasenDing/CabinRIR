# System Architecture

CabinRIR is structured as a modular, five-stage pipeline separating **parametric geometry**, **causal material physics**, **hybrid acoustic simulation**, **multi-device rendering**, and **real-car calibration**.

---

## 1. End-to-End Pipeline

```mermaid
flowchart TB
    subgraph S1["Stage 1: Parametric Cabin & Scene"]
        P1["CabinSpec (YAML/JSON)<br/>~30 physical params + 6 presets"] --> G1["CadQuery Watertight Generator<br/>(min feature >= lambda_trans / 4)"]
        M1["MaterialSpec (JSON)<br/>7-zone Miki / JCA bounds"] --> G2["Semantic Surface Tagging<br/>(glass, seats, headliner, carpet, trim, occupants)"]
        G1 --> G2
    end

    subgraph S2["Stage 2: Hybrid Acoustic Simulation"]
        G2 --> W1["Low/Mid-Freq Wave Solver<br/>PFFDTD (CUDA GPU, 20 Hz - f_c)"]
        G2 --> R1["High-Freq Ray Tracing<br/>AcoustiX / pyroomacoustics (> f_c)"]
        W1 --> X1["Phase-Aligned Crossover<br/>(Linear-Phase / Linkwitz-Riley)"]
        R1 --> X1
    end

    subgraph S3["Stage 3: Multi-Device & Speech ML Output"]
        X1 --> D1["Reciprocity & Directivity Rendering<br/>(Speakers, Mic Arrays, Arbitrary Phones, SOFA)"]
        D1 --> O1["Standardized RIRTensor<br/>(HDF5 / SOFA + Metadata)"]
        O1 --> A1["Optional AEC/BF Augmentation<br/>(Speaker Nonlinearity + Multi-Speed Noise)"]
    end

    subgraph S4["Stage 4: Validation & Calibration"]
        V1["Public Measured Anchors<br/>(In-Car McVAMPIRE, IR64-CAR)"] --> C1["Inverse Material Calibration<br/>& Objective Metrics (T60, EDT, C50, Modal Error)"]
        O1 --> C1
        C1 -.->|"Update bounds"| M1
    end
```

---

## 2. Coordinate Frame & Unit Conventions

All modules strictly enforce **SI units** (`m`, `Hz`, `s`, `Pa*s/m^2`, `kg/m^3`) and a single right-handed cabin coordinate frame:

- **Origin `(0, 0, 0)`**: Intersection of the cabin floor plane (`Z = 0`), vehicle longitudinal centerline (`Y = 0`), and lower firewall / windshield base projection (`X = 0`).
- **`+X`**: Rearward (toward rear seats / cargo bay).
- **`+Y`**: Leftward (driver side in LHD vehicles).
- **`+Z`**: Upward (floor pan toward headliner).
- **Orientation angles**: Azimuth $\phi$ measured counter-clockwise from `+X` in the XY plane; elevation $\theta$ measured upward from the XY plane.

---

## 3. Core Data Contracts

### 3.1 `CabinSpec` (Geometry & Occupancy)
Validated configuration schema (YAML/JSON) defining:
- `body_class`: `sedan | hatchback | suv | mpv_3row | pickup | coupe`
- `envelope`: cabin length/width/height, windshield rake, rear glass rake, roof curvature, cargo coupling flag.
- `interior`: seat row count (`2 | 3`), seat fore-aft slide, seatback recline, headrest height/width, center console dimensions, dashboard depth, A/B-pillar widths.
- `occupants`: per-seat occupancy boolean, torso/head scale, head yaw/pitch.
- `transducers`: fixed vehicle loudspeakers (position, normal, enclosure/grille flag), fixed mic arrays, and arbitrary mobile devices (mount/handheld/lap coordinates and orientations).
- `target_transition_hz`: sets the minimum geometric feature floor ($\ge c_0 / (4 f_{\text{trans}})$).

### 3.2 `MaterialSpec` (Causal Boundary Physics)
Maps every semantic surface tag to:
- **Wave-domain parameters**: Miki (`flow_resistivity`, `thickness`) or JCA (`porosity`, `flow_resistivity`, `tortuosity`, `viscous_length`, `thermal_length`, `thickness`), or verified complex impedance curve $Z_n(f)$, compiled into passive pole-residue boundary coefficients for FDTD.
- **High-frequency GA parameters**: 6-to-11 octave-band absorption $\alpha(f)$ derived consistently from the porous model plus surface scattering coefficient $s(f) \ge 0.1$ (compensating omitted micro-trim $< 2.5\text{--}5\text{ cm}$).

### 3.3 `RIRTensor` (Simulation Output)
Stored in **HDF5** (for ML training pipelines) with optional **SOFA** export:
- `rirs`: float32 array of shape `[N_sources, N_receivers, N_samples]` at target sample rate (`16 kHz` or `48 kHz`).
- `metadata`: full `CabinSpec`, `MaterialSpec`, `seed`, solver version, crossover frequency `f_c`, `c0`, source/receiver coordinates, and computed acoustic descriptors (`T60`, `EDT`, `DRR`, `C50`).

---

## 4. Hybrid Crossover & Reciprocity Strategy

### 4.1 Crossover Frequency Selection
- Default target crossover: **$f_c \in [1.5\text{ kHz}, 4.0\text{ kHz}]$** (well above the $300\text{--}600\text{ Hz}$ cabin Schroeder frequency so all modal resonances and major seat/headrest diffraction live cleanly inside the wave solver).
- Crossover filter: Linear-phase FIR or phase-matched Linkwitz-Riley filter pair, accompanied by a **group-delay alignment check** correcting any sub-voxel staircasing offset between the FDTD grid and the continuous ray-tracing mesh.

### 4.2 Reciprocity Batching for Multi-Device Scenarios
When simulating $N_s$ sources (built-in speakers + multiple talkers + arbitrary devices) and $N_m$ microphones:
1. If transducers are omnidirectional (or decomposed into spherical harmonic / pressure-gradient components), run FDTD from $\min(N_s, N_m)$ excitation points.
2. Record full-cabin pressure (and local finite-difference pressure gradients at target device/mouth zones) in a single GPU pass per excitation.
3. Synthesize arbitrary talker head directivity or cardioid/beamforming mic patterns in post-processing without re-running the wave solver.

---

## 5. Calibration & Validation Strategy

1. **Geometric Anchor Check**: Extract cleaned interior cavities from 1–2 public CCSA/NHTSA FE vehicles (e.g., 2015 Toyota Camry sedan, 2020 Nissan Rogue SUV) to verify that the parametric generator reproduces first-order modal spacing and early reflection arrival times.
2. **Acoustic Measurement Anchor**: Validate octave-band $T_{60}$, EDT, DRR, and inter-microphone coherence against **[In-Car McVAMPIRE](https://zenodo.org/records/12806684)** (14 overhead mics, 6 speakers, 8 seats × 11 orientations).
3. **Downstream Speech ML Gate**: Verify that AEC (ERLE/PESQ/SDR) and beamforming (SIR/WER) models trained on CabinRIR synthetic data generalize measurably better to real in-car recordings than shoebox ISM baselines.
