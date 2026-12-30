# CabinRIR Roadmap

Our goal is to generate reproducible, physically grounded multi-channel cabin impulse responses on a single workstation and validate them against real vehicles.

## Current milestone

**Build and verify an empty sedan shell.** The [quickstart](../README.md#quickstart) already validates the [synthetic sedan](../configs/vehicles/sedan.json) on a CPU. The next deliverable is a reproducible air cavity that a contributor can generate and inspect from that same file.

- [ ] Document one CPU command that builds the shell with CadQuery and reports its enclosed volume and surface tags. Keep validation usable without CAD dependencies.
- [ ] Test the [mesh requirements](specs/parametric_cabin_spec.md#5-automated-watertightness-verification-gate) on the generated triangles, including watertightness, inward normals, volume, one tag per triangle and the unrounded minimum feature size.
- [ ] Verify that changing a supported dimension changes the shell and that repeating a build with the same inputs and seed reproduces the geometry and tags.

Seats, occupants, additional body styles and acoustic solvers follow separately. Maintainers own this milestone. [First contributions](../CONTRIBUTING.md#first-contributions) can proceed independently.

## Phase 0 — Foundation, Context & Governance

**Goal**: Establish transparent technical specifications, open-source governance, and agent-ready context before writing solver code.

- [x] Repository setup, MIT license, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, GitHub issue/PR templates
- [x] `AGENTS.md` engineering manual, coordinate conventions, and license hygiene policy
- [x] `docs/PROBLEM_STATEMENT.md`, `docs/ARCHITECTURE.md`, `docs/context/ECOSYSTEM_SURVEY.md`, and `ADR-0001`
- [x] Initial specifications: `docs/specs/parametric_cabin_spec.md` and `docs/specs/material_impedance_spec.md`

### Ongoing outreach

- [ ] Publish initial `good first issue` tickets for geometry and materials. Maintainers continue engineering work regardless of ticket publication or assignment.

## Phase 1 — Cabin Geometry

**Goal**: Generate watertight, semantically tagged 3D cabin cavities across all 6 core vehicle classes from a single YAML/JSON spec.

- [x] Validate the JSON envelope subset of `CabinSpec` with units, cargo consistency and a configurable sound speed for the feature floor
- [x] Configure a CPU-only [check workflow](../.github/workflows/checks.yml) for the synthetic sedan example, pytest and Ruff
- [ ] Generate and verify a closed sedan shell with floor, firewall, windshield, roof, side and rear glass
- [ ] Extend `CabinSpec` to cover interior, occupants and transducers, and support YAML inputs
- [ ] Add coupled cargo geometry and verify closed and open cargo layouts
- [ ] Add parametric interior blocks: independent front/rear/third-row seats (cushion, backrest, headrest), dashboard, center console, A/B/C pillars
- [ ] Add parametric seated occupant silhouettes (torso + head with yaw/pitch) for occlusion modeling
- [ ] Ship 6 canonical presets: `sedan`, `hatchback`, `suv`, `mpv_3row`, `pickup`, `coupe`
- [ ] Verify watertightness, inward normals, air volume, semantic tags and minimum feature and edge sizes across 100 randomized seeds

## Phase 2 — Causal Acoustic Material Library & Calibration

**Goal**: Provide physically grounded, causal boundary impedance models for all 7 cabin zones plus an in-situ calibration workflow.

- [ ] Implement Miki and JCA porous-layer impedance calculators with strict physical validity checks (0.01 < *f* / σ < 1.00 for DBM/Miki)
- [ ] Publish `configs/materials/default_automotive_materials.json` covering glass, fabric seats, leather seats, headliner, carpet, plastic/soft trim, and seated occupants
- [ ] Implement physically bounded domain randomizer (sampling causal porous parameters rather than independent per-band α)
- [ ] Build `In-Car McVAMPIRE` download & metric evaluation script (octave-band *T*<sub>60</sub>, EDT, DRR, C50, inter-mic MSC)
- [ ] Prototype inverse material fitting (GA/PSO or differentiable ray-tracing calibration) from sparse measured cabin RIRs

## Phase 3 — Hybrid Wave + Ray-Tracing Solver Pipeline

**Goal**: End-to-end automated generation of full-band (16 kHz / 48 kHz) multi-channel cabin RIRs on a single GPU.

- [ ] Build `PFFDTD` adapter: automated voxelization, 11-band passive boundary impedance fitting, GPU execution, and HDF5 extraction
- [ ] Build high-frequency ray-tracing adapters: `pyroomacoustics v0.10+` (CPU, SOFA directivity) and `AcoustiX` (GPU Sionna RT, phase-preserving)
- [ ] Implement reciprocity batching engine (pressure + gradient recording for arbitrary device & talker positions)
- [ ] Implement phase-aligned crossover stitching (low/mid wave + high GA) with automated sub-voxel delay alignment
- [ ] Verification gate: reciprocity error < −40 dB, smooth crossover energy/phase continuity, and modal comparison against a cleaned CCSA vehicle anchor

## Phase 4 — Multi-Device Rendering & Speech ML Benchmarks

**Goal**: Make CabinRIR directly actionable for automotive AEC, beamforming, ICC, and KWS training.

- [ ] Multi-device rendering API: overhead/mirror/A-pillar mic arrays, door/dash/headrest speakers, and arbitrary smartphone placements (mount, handheld, lap)
- [ ] SOFA directivity rendering for human speech mouth patterns and directional microphones
- [ ] Optional AEC augmentation module: loudspeaker nonlinear distortion (memory polynomial / Wiener–Hammerstein), clipping, and multi-speed road/wind/HVAC noise mixing
- [ ] Reproducible sim-to-real benchmark comparing shoebox ISM (`pyroomacoustics`) vs. pure GA vs. CabinRIR hybrid RIRs on real in-car AEC and beamforming evaluation sets
