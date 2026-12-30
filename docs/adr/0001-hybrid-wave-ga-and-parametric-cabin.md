# ADR-0001: Hybrid Wave + Ray-Tracing Architecture and Parametric Watertight Cabin Generation

- **Status**: Accepted
- **Date**: 2026-12-29
- **Decision Makers**: CabinRIR Maintainers

## Context

We need an open-source, MIT-compatible automotive cabin RIR simulation framework capable of supporting multi-speaker car audio, multi-microphone arrays, arbitrary in-cabin devices (e.g., smartphones), and human speech with seat/occupant occlusion across all major passenger vehicle body types.

Two foundational architectural choices must be locked in before implementation:

1. **Acoustic Solver Strategy**: Pure geometric acoustics (GA) vs. full-band FEM/BEM vs. hybrid low/mid-frequency GPU wave solver + high-frequency ray tracing.
2. **3D Geometry Strategy**: Scraping/buying and cleaning real vehicle 3D models per car vs. building a Python parametric watertight cabin generator anchored by 1–2 real-vehicle validations.

## Decisions

### Decision 1: Hybrid GPU FDTD (Low/Mid-Freq) + Ray Tracing (High-Freq)

We adopt a **hybrid acoustic pipeline**:

- **20 Hz to *f*<sub>c</sub> ∈ [1.5, 4.0] kHz**: Explicit 3D GPU FDTD (`PFFDTD`, MIT) with passive causal boundary impedance fitting (Miki/JCA) and acoustic reciprocity batching.
- **Above *f*<sub>c</sub>**: High-frequency ray tracing (`AcoustiX` on GPU or `pyroomacoustics v0.10+` on CPU, both MIT) with SOFA directivity and elevated scattering coefficients compensating omitted micro-trim.

**Rationale**:

- Pure GA fails below the 300–600 Hz cabin Schroeder frequency and distorts inter-microphone phase and seat/headrest diffraction.
- Full-band 3D frequency-domain FEM (e.g., COMSOL at 4–7 kHz) requires 45–94 GB RAM and hours per sweep.
- Because a car cabin is only 2–4 m³, GPU FDTD up to 4 kHz requires only ~1.0M nodes (~24 MB), making wave-accurate low/mid-frequency simulation fast and affordable on a single workstation GPU.

### Decision 2: Parametric Watertight Cabin Generator + Real-Vehicle Validation Anchors

We build a **pure-Python `CadQuery` parametric cabin generator** (~30 physical parameters covering Sedan, Hatchback, SUV, 3-Row MPV, Pickup, and Coupe) as the primary geometry engine, while reserving cleaned CCSA FE models and measured `In-Car McVAMPIRE` recordings solely as **validation and calibration anchors**.

**Rationale**:

- Open 3D ML car datasets lack watertight interiors; commercial 3D assets carry `No AI` / `Editorial Only` clauses; raw crash FE models have structural gaps that leak acoustic energy and cannot be parametrically morphed.
- CabinRIR uses λ<sub>trans</sub> / 4 as a geometry simplification rule. The [geometry specification](../specs/parametric_cabin_spec.md) gives the corrected values at 343 m/s. Each solver has its own discretization and stability requirements.
- Procedural generation guarantees watertightness, controlled minimum feature size, automatic semantic material tagging, and seamless domain randomization across all vehicle classes.

## Consequences

- **Positive**: Clean MIT license hygiene; fast single-GPU wave simulation; zero manual mesh patching per vehicle; automatic multi-vehicle diversity for speech ML generalization.
- **Trade-offs / Risks**: Procedural geometry approximates rather than clones any single OEM's sculpted dashboard; sub-voxel FDTD staircasing requires careful group-delay alignment across the crossover filter; loudspeaker nonlinear distortion must be modeled in a separate post-RIR augmentation stage for AEC training.
